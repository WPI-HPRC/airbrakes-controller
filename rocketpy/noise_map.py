"""
Disturbance ("noise") map over altitude and vertical velocity for the airbrake rocket.

Implements the identification step of Lew, Lyck & Müller, "Chance-Constrained Optimal
Altitude Control of a Rocket" (EUCASS), Sec. 2.2 / A.4, on top of MC_sim_weather_only.py:

  1. A reduced 2-state model x = [z, v] (altitude AGL, vertical speed) is built from the
     SAME rocket, drag curve, airbrake model and mass used by the RocketPy flights. It is
     the paper's nominal f(x, u): standard atmosphere, no wind, flight-path angle as a
     fixed function of altitude (paper: "pitch is a fixed function of altitude").
  2. The controllable funnel X is bounded by gamma_min(v) / gamma_max(v): back-propagate f
     from the apogee targets h_goal -/+ 5 % with brakes retracted / fully deployed (Eq. 4).
  3. A Monte Carlo of full RocketPy flights (your weather-only sounding sampler) is flown
     while a proportional controller tracks reference trajectories spread uniformly across
     the funnel, so the state space is visited uniformly (paper Sec. 2.2).
  4. Every flight is resampled every DT seconds into transitions (x_k, u_k, x_k+1) and the
     disturbance sample is  w = x_k+1 - f(x_k, u_k)            (paper Eq. 2).
  5. w is binned on the paper's grid (uniform in v, h scaled between gamma_min and
     gamma_max for each v), local mean / covariance are computed (Eq. 3) and 3rd-order
     polynomial surfaces mu_w(v, z), Sigma_w(v, z) are fitted through the nodes.

Public entry point: map_disturbance_noise().  Needs MC_sim_weather_only.py and its
dependencies (weather.py, rocket_data/, soundings CSV) next to this file.
Serial only (the controller shares module-level state with the process that runs it).
Written for RocketPy 1.13+.

Outputs (OUT_DIR/noise_map):
  noise_transitions.csv  one row per transition: x_k, u_k, x_k+1, f(x_k,u_k), w
  noise_nodes.csv        one row per populated grid node: counts, mean, covariance
  noise_fit.json         polynomial coefficients + normalisation + funnel curves
  noise_map.png          maps of sample density, mu_w and sigma_w over (v, z)
  reduced_model.npz      tabulated nominal model f(x, u), read by control_table.py
"""

import json
import os

import numpy as np
import pandas as pd

# import MC_sim_weather_only as sim
import MC_sim_wt2 as sim
from rocketpy import Environment, Flight

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
DT = 0.4                  # s, discretisation time of the paper's dynamics (Sec. 4.1)
N_FLIGHTS = 200           # Monte Carlo flights (paper: M_id; more = smoother map)
N_REF = 10                # reference trajectories tracked across the funnel (paper: 10)
KP = 6.0                  # proportional gain on the normalised funnel position error
H_GOAL_AGL = 7620         # target apogee AGL in m; None = midpoint of retracted / fully-deployed apogee
DH_FRAC = 0.05            # Delta h_goal = 5 % of h_goal (paper Sec. 2.3)
N_V, N_XI = 25, 25        # grid nodes in v and in the normalised height (paper: 201 x 201, needs far more flights)
MIN_NODE_SAMPLES = 5      # nodes with fewer samples are ignored by the fit
V_MIN = 0.5               # m/s, only transitions that start with v above this are used
POLY_DEGREE = 3           # paper: 3rd order polynomial surfaces
MIN_SIN_THETA = 0.10      # floor on the flight-path-angle sine, avoids 1/0 near apogee
OUT_SUBDIR = "noise_map"

_CFG = {}  # controller state; filled by map_disturbance_noise() before the flights run


# ----------------------------------------------------------------------------
# Reduced model f(x, u) used as the paper's nominal dynamics
# ----------------------------------------------------------------------------
class _ReducedModel:
    """x = [z (m AGL), v (m/s vertical)]; u = airbrake deployment level in [0, 1].

    dz/dt = v
    dv/dt = -g - sign(v) * 0.5 rho v^2 (CdA_rocket(M) + CdA_brakes(u, M)) / (m sin(theta(z)))
    The flight-path angle theta(z) turns the air-relative speed V = |v| / sin(theta) into
    the vertical component of the drag force. Everything not in here (wind, density and
    temperature departures from standard, lateral motion, 6-DoF effects, controller
    timing) ends up in w, which is the point of the map.
    """

    def __init__(self, rocket, ref_flight, cda, mach_deploy, z_max=14000.0):
        env = Environment(latitude=sim.LAUNCH_LAT, longitude=sim.LAUNCH_LON,
                          elevation=sim.LAUNCH_ELEV)  # standard atmosphere
        self.z_tab = np.linspace(0.0, z_max, 561)
        asl = self.z_tab + sim.LAUNCH_ELEV
        self.rho = np.array([float(env.density(a)) for a in asl])
        self.sos = np.array([float(env.speed_of_sound(a)) for a in asl])
        self.grav = np.array([float(env.gravity(a)) for a in asl])

        t_b = sim.BURN_TIME
        self.mass = float(rocket.total_mass(t_b + 1.0))  # kg, after burnout
        self.a_ref = np.pi * rocket.radius**2
        m_tab = np.linspace(0.0, 4.0, 161)
        self.m_tab = m_tab
        self.cd_off = np.array([float(rocket.power_off_drag(m)) for m in m_tab])
        self.cda = cda
        self.mach_deploy = mach_deploy
        self.mach_pts = np.asarray(sim._MACH_PTS, float)
        self.fact_pts = np.asarray(sim._FACT_PTS, float)
        self.deploy_exp = float(sim.DEPLOY_EXPONENT)

        # flight-path angle vs altitude from the reference flight (coast phase, ascent)
        t = np.linspace(t_b, float(ref_flight.apogee_time), 600)
        z = np.asarray(ref_flight.z(t)) - sim.LAUNCH_ELEV
        vz, vx, vy = (np.asarray(f(t)) for f in (ref_flight.vz, ref_flight.vx, ref_flight.vy))
        sin_t = np.clip(vz / np.sqrt(vx**2 + vy**2 + vz**2), MIN_SIN_THETA, 1.0)
        order = np.argsort(z)
        self.sin_z, self.sin_tab = z[order], sin_t[order]
        self.z_burnout = float(z[0])
        self.v_burnout = float(vz[0])

    _ARR = ("z_tab", "rho", "sos", "grav", "sin_z", "sin_tab", "m_tab", "cd_off",
            "mach_pts", "fact_pts")
    _SCAL = ("mass", "a_ref", "cda", "mach_deploy", "z_burnout", "v_burnout", "deploy_exp")

    def save(self, path):
        """Store the tabulated model so control_table.py can run without re-running RocketPy."""
        np.savez(path, **{k: getattr(self, k) for k in self._ARR},
                 **{k: np.float64(getattr(self, k)) for k in self._SCAL})

    @classmethod
    def from_npz(cls, path):
        d = np.load(path)
        obj = cls.__new__(cls)
        for k in cls._ARR:
            setattr(obj, k, d[k])
        for k in cls._SCAL:
            setattr(obj, k, float(d[k]))
        return obj

    def accel(self, z, v, u):
        z = np.asarray(z, float)
        v = np.asarray(v, float)
        rho = np.interp(z, self.z_tab, self.rho)
        sos = np.interp(z, self.z_tab, self.sos)
        g = np.interp(z, self.z_tab, self.grav)
        s = np.interp(z, self.sin_z, self.sin_tab)
        mach = (np.abs(v) / s) / sos
        cda = np.interp(mach, self.m_tab, self.cd_off) * self.a_ref
        level = np.clip(u, 0.0, 1.0)
        cda = cda + self.cda * level**self.deploy_exp * np.interp(
            mach, self.mach_pts, self.fact_pts)
        return -g - np.sign(v) * 0.5 * rho * v * v * cda / (self.mass * s)

    def mach(self, z, v):
        sos = np.interp(z, self.z_tab, self.sos)
        s = np.interp(z, self.sin_z, self.sin_tab)
        return (np.abs(v) / s) / sos

    def _rk4(self, z, v, u, h):
        k1z, k1v = v, self.accel(z, v, u)
        k2z, k2v = v + 0.5 * h * k1v, self.accel(z + 0.5 * h * k1z, v + 0.5 * h * k1v, u)
        k3z, k3v = v + 0.5 * h * k2v, self.accel(z + 0.5 * h * k2z, v + 0.5 * h * k2v, u)
        k4z, k4v = v + h * k3v, self.accel(z + h * k3z, v + h * k3v, u)
        return (z + h / 6 * (k1z + 2 * k2z + 2 * k3z + k4z),
                v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v))

    def step(self, z, v, u, dt=DT, n_sub=8):
        """Nominal f(x, u): one discrete step of length dt with u held constant."""
        z, v, u = (np.asarray(a, float) for a in (z, v, u))
        for _ in range(n_sub):
            z, v = self._rk4(z, v, u, dt / n_sub)
        return z, v

    def _gated(self, u, z, v):
        """Brakes only work below mach_deploy (same rule as the sim's controller)."""
        return u if self.mach(z, v) < self.mach_deploy else 0.0

    def apogee(self, z0, v0, u, h=0.05):
        z, v = float(z0), float(v0)
        while v > 0.0:
            z, v = self._rk4(z, v, self._gated(u, z, v), h)
        return float(z)

    def back_propagate(self, z_apo, u, v_max, h=0.05):
        """States that reach (z_apo, 0) with constant u: returns (v[], z[]) with v increasing."""
        z, v = float(z_apo), 0.0
        vs, zs = [v], [z]
        while v < v_max and z > 0.0 and len(vs) < 40000:
            z, v = self._rk4(z, v, self._gated(u, z, v), -h)
            vs.append(float(v))
            zs.append(float(z))
        return np.array(vs), np.array(zs)


# ----------------------------------------------------------------------------
# Proportional reference-tracking controller (replaces the sim's deploy-at-Mach rule)
# ----------------------------------------------------------------------------
def _tracking_controller(time, sampling_rate, state, state_history, observed_variables,
                         air_brakes, sensors, environment):
    z = state[2]
    vx = state[3] - environment.wind_velocity_x(z)
    vy = state[4] - environment.wind_velocity_y(z)
    vz = state[5]
    mach = float(np.sqrt(vx**2 + vy**2 + vz**2) / environment.speed_of_sound(z))

    last = observed_variables[-1]
    if len(last) < 5:  # first call of this flight: pick the reference trajectory to track
        s = float(_CFG["rng"].choice(_CFG["s_levels"]))
        level, tick = 0.0, -1
    else:
        s, level, tick = last[3], last[1], last[4]

    if _CFG.get("force_zero") or time <= sim.BURN_TIME:
        level = 0.0
    else:
        k = int((time - sim.BURN_TIME) / DT + 1e-9)
        if k != tick:  # zero-order hold: the command changes once per DT, like the paper
            tick = k
            if mach < _CFG["mach_deploy"] and vz > 0.0:
                lo = np.interp(vz, _CFG["g_v"], _CFG["g_zmin"])
                hi = np.interp(vz, _CFG["g_v"], _CFG["g_zmax"])
                e = ((z - environment.elevation) - (lo + s * (hi - lo))) / max(hi - lo, 1.0)
                level = float(np.clip(0.5 + KP * e, 0.0, 1.0))  # above the reference -> brake
            else:
                level = 0.0
    air_brakes.deployment_level = level
    return (time, level, mach, s, tick)


# ----------------------------------------------------------------------------
# Per-flight data collector: x_k, u_k on a fixed DT grid from burnout to apogee
# ----------------------------------------------------------------------------
def _collect_trajectory(flight):
    t_b, t_end = sim.BURN_TIME, float(flight.apogee_time)
    t = t_b + DT * np.arange(int((t_end - t_b) / DT + 1e-9) + 1)
    z = np.asarray(flight.z(t)) - sim.LAUNCH_ELEV
    v = np.asarray(flight.vz(t))
    obs = [o for o in flight.get_controller_observed_variables() if len(o) == 5]
    ot = np.array([o[0] for o in obs])
    ol = np.array([o[1] for o in obs])
    # u_k = command in force over the middle of [t_k, t_k+DT]; the command changes right
    # after t_k (next controller call) so this is the held value for the whole step
    idx = np.clip(np.searchsorted(ot, t + 0.5 * DT, side="right") - 1, 0, None)
    return {"s": float(obs[0][3]), "t": t.tolist(), "z": z.tolist(), "v": v.tolist(),
            "u": ol[idx].tolist()}


# ----------------------------------------------------------------------------
# Polynomial surfaces
# ----------------------------------------------------------------------------
def _poly_terms(degree):
    return [(a, d - a) for d in range(degree + 1) for a in range(d, -1, -1)]


def _poly_design(vn, zn, terms):
    return np.stack([vn**a * zn**b for a, b in terms], axis=-1)


def _fit(vn, zn, y, w, terms):
    A = _poly_design(vn, zn, terms) * w[:, None]
    coef, *_ = np.linalg.lstsq(A, y * w, rcond=None)
    pred = _poly_design(vn, zn, terms) @ coef
    ss_res = float(np.sum(w**2 * (y - pred) ** 2))
    ss_tot = float(np.sum(w**2 * (y - np.average(y, weights=w**2)) ** 2))
    return coef, (1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")), float(
        np.sqrt(np.average((y - pred) ** 2, weights=w**2)))


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------
def map_disturbance_noise(cda=None, n_flights=N_FLIGHTS, h_goal_agl=H_GOAL_AGL,
                          out_dir=None, seed=2024, make_plot=True):
    """Run the flights, identify w = x_k+1 - f(x_k, u_k) and fit mu_w(v, z), Sigma_w(v, z).

    Returns a dict with: mu_w(v, z) -> [mu_z, mu_v]; sigma_w(v, z) -> 2x2 covariance
    (arguments are vertical speed in m/s and height AGL in m); the raw transitions and
    node tables as DataFrames; the funnel curves; and the fit-quality numbers.
    """
    cda = sim.AIRBRAKE_CDA_M2[0] if cda is None else cda
    out_dir = out_dir or os.path.join(sim.OUT_DIR, OUT_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)

    # ---- 1. build the sim objects with the tracking controller (brakes forced shut for the
    #         reference flight so the stored flight-path angle is the retracted one) ----
    _CFG.clear()
    _CFG.update(rng=np.random.default_rng(seed), force_zero=True, mach_deploy=sim.MACH_DEPLOY,
                s_levels=np.linspace(0.0, 1.0, N_REF))
    profiles = sim.load_profiles()
    original_controller = sim.controller_function
    sim.controller_function = _tracking_controller  # build_montecarlo looks this name up when called
    try:
        tag = f"noise_cda_{int(round(cda * 1e4)):04d}"
        os.makedirs(sim.OUT_DIR, exist_ok=True)
        mc = sim.build_montecarlo(cda, os.path.join(sim.OUT_DIR, tag), profiles)
    finally:
        sim.controller_function = original_controller
    rocket = mc.rocket.obj

    # no-wind, standard-atmosphere reference flight = the paper's nominal trajectory
    ref_env = Environment(latitude=sim.LAUNCH_LAT, longitude=sim.LAUNCH_LON,
                          elevation=sim.LAUNCH_ELEV)
    ref_flight = Flight(rocket=rocket, environment=ref_env, rail_length=5, inclination=84,
                        heading=133, terminate_on_apogee=True)
    model = _ReducedModel(rocket, ref_flight, cda, sim.MACH_DEPLOY)

    # ---- 2. controllable funnel gamma_min / gamma_max ----
    a_open = model.apogee(model.z_burnout, model.v_burnout, 0.0)
    a_brake = model.apogee(model.z_burnout, model.v_burnout, 1.0)
    h_goal = float(h_goal_agl) if h_goal_agl else 0.5 * (a_open + a_brake)
    dh = DH_FRAC * h_goal
    v_max = 1.1 * model.v_burnout
    v_lo, z_lo = model.back_propagate(h_goal - dh, 0.0, v_max)   # retracted -> gamma_min
    v_hi, z_hi = model.back_propagate(h_goal + dh, 1.0, v_max)   # deployed  -> gamma_max
    v_cap = min(v_lo[-1], v_hi[-1])
    g_v = np.linspace(0.0, v_cap, 400)
    g_zmin, g_zmax = np.interp(g_v, v_lo, z_lo), np.interp(g_v, v_hi, z_hi)
    print(f"reduced model apogee AGL: brakes closed {a_open:.0f} m, open {a_brake:.0f} m "
          f"| h_goal {h_goal:.0f} m (+/-{dh:.0f}) | burnout z={model.z_burnout:.0f} m "
          f"v={model.v_burnout:.0f} m/s | grid v up to {v_cap:.0f} m/s")
    _CFG.update(g_v=g_v, g_zmin=g_zmin, g_zmax=g_zmax, force_zero=False)

    # ---- 3. flights ----
    mc.data_collector = {"noise_traj": _collect_trajectory}
    mc.simulate(number_of_simulations=n_flights, append=False, parallel=False)
    mc.import_results()
    trajs = mc.results["noise_traj"]

    # ---- 4. transitions and disturbance samples (Eq. 2) ----
    rows = []
    for i, tr in enumerate(trajs):
        z, v, u = (np.asarray(tr[k], float) for k in ("z", "v", "u"))
        if len(z) < 2:
            continue
        rows.append(pd.DataFrame({
            "flight": i, "ref_s": tr["s"], "t_k": np.asarray(tr["t"])[:-1],
            "z": z[:-1], "v": v[:-1], "u": u[:-1], "z_next": z[1:], "v_next": v[1:]}))
    tdf = pd.concat(rows, ignore_index=True)
    tdf = tdf[tdf["v"] > V_MIN].reset_index(drop=True)
    fz, fv = model.step(tdf["z"].to_numpy(), tdf["v"].to_numpy(), tdf["u"].to_numpy())
    tdf["f_z"], tdf["f_v"] = fz, fv
    tdf["w_z"], tdf["w_v"] = tdf["z_next"] - fz, tdf["v_next"] - fv
    tdf["mach_nominal"] = model.mach(tdf["z"].to_numpy(), tdf["v"].to_numpy())

    # ---- 5. paper grid: uniform in v, h scaled between the funnel curves for every v ----
    lo = np.interp(tdf["v"], g_v, g_zmin)
    hi = np.interp(tdf["v"], g_v, g_zmax)
    tdf["xi"] = (tdf["z"] - lo) / (hi - lo)
    tdf["in_X"] = (tdf["xi"] >= 0) & (tdf["xi"] <= 1) & (tdf["v"] <= v_cap)
    n_out = int((~tdf["in_X"]).sum())
    print(f"{len(tdf)} transitions from {len(trajs)} flights; {n_out} "
          f"({100 * n_out / len(tdf):.1f} %) start outside the controllable region and are not binned")
    use = tdf[tdf["in_X"]].copy()
    dv = v_cap / (N_V - 1)
    use["i"] = np.rint(use["v"] / dv).astype(int)   # nearest node (paper writes argmax; argmin is meant)
    use["j"] = np.rint(use["xi"] * (N_XI - 1)).astype(int)
    use["wzwv"] = use["w_z"] * use["w_v"]
    g = use.groupby(["i", "j"])
    nodes = g.agg(J=("w_z", "size"), mu_z=("w_z", "mean"), mu_v=("w_v", "mean"),
                  var_z=("w_z", "var"), var_v=("w_v", "var"),
                  sum_zv=("wzwv", "sum")).reset_index()
    nodes["cov_zv"] = (nodes["sum_zv"] - nodes["J"] * nodes["mu_z"] * nodes["mu_v"]) / (
        nodes["J"] - 1).clip(lower=1)
    nodes = nodes.drop(columns="sum_zv")
    nodes["v"] = nodes["i"] * dv
    nodes["xi"] = nodes["j"] / (N_XI - 1)
    nodes["z"] = (np.interp(nodes["v"], g_v, g_zmin)
                  + nodes["xi"] * (np.interp(nodes["v"], g_v, g_zmax)
                                   - np.interp(nodes["v"], g_v, g_zmin)))
    nodes = nodes[nodes["J"] >= MIN_NODE_SAMPLES].reset_index(drop=True)
    if len(nodes) < 12:
        raise RuntimeError(f"Only {len(nodes)} populated nodes; raise n_flights or lower N_V/N_XI.")

    # ---- 6. 3rd-order polynomial surfaces through the node statistics ----
    z_top = float(g_zmax.max())
    vn = 2 * nodes["v"].to_numpy() / v_cap - 1
    zn = 2 * nodes["z"].to_numpy() / z_top - 1
    wts = np.sqrt(nodes["J"].to_numpy(float))
    terms = _poly_terms(POLY_DEGREE)
    targets = ["mu_z", "mu_v", "var_z", "cov_zv", "var_v"]
    coefs, quality = {}, {}
    for name in targets:
        coefs[name], r2, rmse = _fit(vn, zn, nodes[name].to_numpy(), wts, terms)
        quality[name] = {"R2": r2, "rmse": rmse}

    def _norm(v, z):
        return 2 * np.asarray(v, float) / v_cap - 1, 2 * np.asarray(z, float) / z_top - 1

    def mu_w(v, z):
        a, b = _norm(v, z)
        d = _poly_design(a, b, terms)
        return np.stack([d @ coefs["mu_z"], d @ coefs["mu_v"]], axis=-1)

    def sigma_w(v, z):
        """Covariance of w at (v, z); the polynomial output is projected onto the PSD cone."""
        a, b = _norm(v, z)
        d = _poly_design(a, b, terms)
        S = np.empty(np.shape(a) + (2, 2))
        S[..., 0, 0], S[..., 1, 1] = d @ coefs["var_z"], d @ coefs["var_v"]
        S[..., 0, 1] = S[..., 1, 0] = d @ coefs["cov_zv"]
        w, V = np.linalg.eigh(S)
        return (V * np.clip(w, 0.0, None)[..., None, :]) @ np.swapaxes(V, -1, -2)

    node_v = nodes["v"].to_numpy() / v_cap
    node_xi = nodes["xi"].to_numpy()

    def in_support(v, z, cells=1.5):
        """True where (v, z) lies within `cells` grid cells of a populated node. Outside this the
        cubic surfaces are extrapolation and should not be trusted."""
        v = np.asarray(v, float)
        lo_, hi_ = np.interp(v, g_v, g_zmin), np.interp(v, g_v, g_zmax)
        xi = (np.asarray(z, float) - lo_) / (hi_ - lo_)
        d = np.hypot((v[..., None] / v_cap - node_v) * (N_V - 1),
                     (xi[..., None] - node_xi) * (N_XI - 1))
        return d.min(axis=-1) <= cells

    # ---- 7. outputs ----
    tdf.to_csv(os.path.join(out_dir, "noise_transitions.csv"), index=False)
    nodes.to_csv(os.path.join(out_dir, "noise_nodes.csv"), index=False)
    fit = {"cda_m2": cda, "dt_s": DT, "h_goal_agl_m": h_goal, "dh_goal_m": dh,
           "v_cap_ms": v_cap, "z_top_m": z_top, "poly_terms_v_exp_z_exp": terms,
           "normalisation": "vn = 2 v / v_cap - 1,  zn = 2 z / z_top - 1 (z = m AGL)",
           "coefficients": {k: c.tolist() for k, c in coefs.items()}, "fit_quality": quality,
           "gamma_v": g_v[::8].tolist(), "gamma_min": g_zmin[::8].tolist(),
           "gamma_max": g_zmax[::8].tolist(), "n_flights": len(trajs),
           "n_transitions": len(tdf), "n_nodes": len(nodes),
           "grid": {"n_v": N_V, "n_xi": N_XI}, "mach_deploy": float(sim.MACH_DEPLOY),
           "min_node_samples": MIN_NODE_SAMPLES}
    with open(os.path.join(out_dir, "noise_fit.json"), "w", encoding="utf-8") as f:
        json.dump(fit, f, indent=1)
    model.save(os.path.join(out_dir, "reduced_model.npz"))
    if make_plot:
        _plot(os.path.join(out_dir, "noise_map.png"), nodes, g_v, g_zmin, g_zmax, v_cap,
              mu_w, sigma_w, in_support)
    print("fit quality (weighted R2 / rmse):",
          {k: (round(q["R2"], 2), float(f"{q['rmse']:.3g}")) for k, q in quality.items()})
    print(f"results written to {out_dir}")
    return {"mu_w": mu_w, "sigma_w": sigma_w, "in_support": in_support, "transitions": tdf, "nodes": nodes, "fit": fit,
            "model": model, "gamma": (g_v, g_zmin, g_zmax), "h_goal": h_goal}


def _plot(path, nodes, g_v, g_zmin, g_zmax, v_cap, mu_w, sigma_w, in_support):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vv, zz = np.meshgrid(np.linspace(0, v_cap, 120), np.linspace(0, g_zmax.max(), 120))
    inside = ((zz >= np.interp(vv, g_v, g_zmin)) & (zz <= np.interp(vv, g_v, g_zmax))
              & in_support(vv, zz))  # fit shown only near data
    mu = np.where(inside[..., None], mu_w(vv, zz), np.nan)
    sd = np.sqrt(np.where(inside[..., None], np.stack(
        [sigma_w(vv, zz)[..., 0, 0], sigma_w(vv, zz)[..., 1, 1]], axis=-1), np.nan))
    panels = [("samples per node J", nodes["J"], None, "viridis"),
              ("mean mu_z [m] (fit, near data)", nodes["mu_z"], mu[..., 0], "coolwarm"),
              ("mean mu_v [m/s] (fit)", nodes["mu_v"], mu[..., 1], "coolwarm"),
              ("std sigma_z [m] (fit, near data)", np.sqrt(nodes["var_z"]), sd[..., 0], "magma"),
              ("std sigma_v [m/s] (fit)", np.sqrt(nodes["var_v"]), sd[..., 1], "magma")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (title, val, surf, cmap) in zip(axes.flat, panels):
        if surf is not None:
            lim = np.nanmax(np.abs(surf)) if cmap == "coolwarm" else None
            kw = dict(vmin=-lim, vmax=lim) if lim else {}
            cs = ax.contourf(vv, zz, surf, 20, cmap=cmap, **kw)
            fig.colorbar(cs, ax=ax)
            ax.scatter(nodes["v"], nodes["z"], c="k", s=3)
        else:
            sc = ax.scatter(nodes["v"], nodes["z"], c=val, s=18, cmap=cmap)
            fig.colorbar(sc, ax=ax)
        ax.plot(g_v, g_zmin, "g-", lw=1)
        ax.plot(g_v, g_zmax, "r-", lw=1)
        ax.set_title(title)
        ax.set_xlabel("vertical velocity v [m/s]")
        ax.set_ylabel("height AGL z [m]")
    axes.flat[-1].axis("off")
    fig.suptitle("Disturbance map w = x_k+1 - f(x_k, u_k), dt = %.1f s (green/red: gamma_min/max)" % DT)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":  # required on Windows
    res = map_disturbance_noise()
    v0 = 100.0
    z0 = float(np.interp(v0, res["gamma"][0], 0.5 * (res["gamma"][1] + res["gamma"][2])))
    print(f"\nexample at v={v0:.0f} m/s, z={z0:.0f} m: mu_w={res['mu_w'](v0, z0)}, "
          f"Sigma_w=\n{res['sigma_w'](v0, z0)}")