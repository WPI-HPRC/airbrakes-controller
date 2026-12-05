"""
Optimal airbrake actuation map (look-up table) for the rocket, following
Lew, Lyck & Müller, "Chance-Constrained Optimal Altitude Control of a Rocket" (EUCASS).

Pipeline (paper section in brackets), built on the disturbance map from noise_map.py:

  grid        [3.4]  N_V velocities, uniform in [0, v_max]; for every v, N_H heights uniform
                     between gamma_min(v) and gamma_max(v) (controllable region X).
  dynamics    [2.1]  x+ = f(x, u) + w,  w ~ N(mu_w(x), Sigma_w(x)),  x = [z, v], dt = DT.
  costs       [2.5]  0 inside X, alpha_h (z - h_goal)^2 at apogee inside the +/-5 % window,
                     1 in the critical region (everything else).
  input rate  [2.4]  I_u = ((mu(x+) - u) / b_u)^2, b_u = udot_max * dt, and the bound
                     u <= min(udot_max * t_min(x), 1) close to the start of control.
  risks       [3.2]  r_crit, r_u by policy evaluation (Eq. 20), averaged over the start states
                     X0 (Eq. 22); r_crit(x_pad) is the failure probability estimate.
  Algorithm 1 [3.3]  value iteration (Eq. 17) at fixed lambda inside a bisection on lambda
                     until r_u(x_pad) <= Delta_u.
  table       [4.1]  u stored as one byte per node (256 levels), plus a C header with a
                     bilinear lookup for the flight software.

Public entry points:  generate_control_table(),  validate_in_rocketpy().
Reads the files written by noise_map.py (noise_fit.json, noise_nodes.csv,
noise_transitions.csv, reduced_model.npz); run map_disturbance_noise() first.
Written for RocketPy 1.13; NumPy/pandas/matplotlib only for the table itself.
"""

import json
import os

import numpy as np
import pandas as pd

import noise_map as nm
# import MC_sim_weather_only as sim
import MC_sim_wt2 as sim

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
NOISE_DIR = None             # folder written by noise_map.py (None = <sim.OUT_DIR>/noise_map)
N_V, N_H = 60, 60            # grid size (paper: 200 x 200 plus 256 inputs; raise for a finer table)
N_U = 41                     # input levels inside value iteration (paper: 256; table is stored in bytes)
GH_ORDER = 5                 # Gauss-Hermite points per axis for the expectation over w
DELTA_U = 0.10               # input-rate risk budget Delta_u:  E[sum I_u] <= Delta_u
FULL_STROKE_TIME_S = 0.5     # EDIT: time for the airbrakes to travel 0 -> 100 % (paper servo: 0.25 s)
I_MAX = 10                   # bisection iterations on lambda
LAMBDA_START = 1.0           # first upper bound tried for lambda (doubled x4 until feasible)
LAMBDA_CAP = 1.0e6
RELAX = 0.5                  # under-relaxation of the policy fed back through the I_u term
VI_TOL = 1e-6
VI_MAX_ITER = 400
NOISE_STD_SCALE = 1.0        # multiply the identified noise std by this (>1 = more conservative)
NOISE_SUPPORT_CELLS = 1.5    # fit trusted within this many noise-grid cells of a populated node
N_VALIDATION_ROLLOUTS = 4000
OUT_SUBDIR = "control_table"


# ----------------------------------------------------------------------------
# Disturbance field w ~ N(mu_w(x), Sigma_w(x)) from the noise_map.py output
# ----------------------------------------------------------------------------
class _NoiseField:
    """Polynomial surfaces inside the data support, nearest populated node outside it."""

    def __init__(self, fit, nodes, gamma, std_scale=1.0):
        self.v_cap, self.z_top = fit["v_cap_ms"], fit["z_top_m"]
        self.terms = [tuple(t) for t in fit["poly_terms_v_exp_z_exp"]]
        self.coef = {k: np.asarray(c) for k, c in fit["coefficients"].items()}
        self.n_v, self.n_xi = fit["grid"]["n_v"], fit["grid"]["n_xi"]
        self.nodes, self.std_scale = nodes, std_scale
        self.g_v, self.g_lo, self.g_hi = gamma
        self.nv = nodes["v"].to_numpy() / self.v_cap
        self.nxi = nodes["xi"].to_numpy()
        self.cols = nodes[["mu_z", "mu_v", "var_z", "cov_zv", "var_v"]].to_numpy()
        self.lo, self.hi = self.cols.min(0), self.cols.max(0)
        self.lo[2], self.lo[4] = 0.0, 0.0

    def evaluate(self, v, z):
        """Return mu (n, 2) and Sigma (n, 2, 2) at heights z (m AGL) and speeds v."""
        v, z = np.ravel(np.asarray(v, float)), np.ravel(np.asarray(z, float))
        vn, zn = 2 * v / self.v_cap - 1, 2 * z / self.z_top - 1
        D = nm._poly_design(vn, zn, self.terms)
        P = np.stack([D @ self.coef[k] for k in ("mu_z", "mu_v", "var_z", "cov_zv", "var_v")], -1)
        P = np.clip(P, self.lo, self.hi)
        lo = np.interp(v, self.g_v, self.g_lo)
        hi = np.interp(v, self.g_v, self.g_hi)
        xi = (z - lo) / (hi - lo)
        d = np.hypot((v[:, None] / self.v_cap - self.nv[None]) * (self.n_v - 1),
                     (xi[:, None] - self.nxi[None]) * (self.n_xi - 1))
        j = d.argmin(1)
        far = d[np.arange(len(v)), j] > NOISE_SUPPORT_CELLS
        P[far] = self.cols[j[far]]
        S = np.empty((len(v), 2, 2))
        S[:, 0, 0], S[:, 1, 1], S[:, 0, 1], S[:, 1, 0] = P[:, 2], P[:, 4], P[:, 3], P[:, 3]
        w, V = np.linalg.eigh(S)
        S = (V * np.clip(w, 0, None)[:, None, :]) @ np.swapaxes(V, 1, 2)
        return P[:, :2], S * self.std_scale**2


# ----------------------------------------------------------------------------
# The grid, the table and its lookup (same bilinear rule in Python, in the VI and in C)
# ----------------------------------------------------------------------------
class ControlTable:
    """Byte table u[i, j]: i = velocity column, j = height index between gamma_min and gamma_max."""

    def __init__(self, u8, V, LO, HI, h_goal, dh, dt, mach_deploy, extra=None):
        self.u8, self.V, self.LO, self.HI = u8, V, LO, HI
        self.h_goal, self.dh, self.dt, self.mach_deploy = h_goal, dh, dt, mach_deploy
        self.v_cap, self.n_v, self.n_h = float(V[-1]), len(V), u8.shape[1]
        self.extra = extra or {}

    def u(self, z_agl, v):
        """Actuation in [0, 1] for height AGL (m) and vertical speed (m/s); arrays allowed."""
        z, v = np.broadcast_arrays(np.asarray(z_agl, float), np.asarray(v, float))
        dv = self.v_cap / (self.n_v - 1)
        vc = np.clip(v, 0.0, self.v_cap)
        i0 = np.clip(np.floor(vc / dv).astype(int), 0, self.n_v - 2)
        fv = vc / dv - i0
        lo = self.LO[i0] * (1 - fv) + self.LO[i0 + 1] * fv
        hi = self.HI[i0] * (1 - fv) + self.HI[i0 + 1] * fv
        xi = (z - lo) / (hi - lo)
        hj = np.clip(xi, 0.0, 1.0) * (self.n_h - 1)
        j0 = np.clip(np.floor(hj).astype(int), 0, self.n_h - 2)
        fh = hj - j0
        T = self.u8 / 255.0
        out = ((1 - fv) * ((1 - fh) * T[i0, j0] + fh * T[i0, j0 + 1])
               + fv * ((1 - fh) * T[i0 + 1, j0] + fh * T[i0 + 1, j0 + 1]))
        out = np.where(xi <= 0, 0.0, np.where(xi >= 1, 1.0, out))     # critical-region rule
        out = np.where(v <= 0, (z > self.h_goal).astype(float), out)   # apogee rule
        return out

    def save(self, folder):
        np.savez(os.path.join(folder, "control_table.npz"), u8=self.u8, V=self.V, LO=self.LO,
                 HI=self.HI, h_goal=self.h_goal, dh=self.dh, dt=self.dt,
                 mach_deploy=self.mach_deploy, **self.extra)
        self.u8.astype(np.uint8).tofile(os.path.join(folder, "control_table_u8.bin"))
        self.write_c_header(os.path.join(folder, "control_table.h"))

    @classmethod
    def load(cls, folder):
        d = np.load(os.path.join(folder, "control_table.npz"))
        return cls(d["u8"], d["V"], d["LO"], d["HI"], float(d["h_goal"]), float(d["dh"]),
                   float(d["dt"]), float(d["mach_deploy"]))

    def write_c_header(self, path):
        def arr(a, fmt):
            a = np.ravel(a)
            return ",\n".join(", ".join(fmt % x for x in a[i:i + 12]) for i in range(0, len(a), 12))
        txt = f"""/* Airbrake actuation table, generated by control_table.py. {self.n_v * self.n_h} bytes + 2*{self.n_v} floats.
 * Use: every CT_DT_S seconds after burnout, once Mach < CT_MACH_DEPLOY, command
 *      u = ct_lookup(height_above_pad_m, vertical_speed_mps)   (0 = closed, 1 = fully open).
 * Keep the brakes closed above CT_MACH_DEPLOY (the table was built with that rule). */
#ifndef CONTROL_TABLE_H
#define CONTROL_TABLE_H
#include <stdint.h>
#define CT_NV {self.n_v}
#define CT_NH {self.n_h}
#define CT_DT_S {self.dt:.4f}f
#define CT_MACH_DEPLOY {self.mach_deploy:.3f}f
#define CT_V_MAX {self.v_cap:.4f}f
#define CT_H_GOAL {self.h_goal:.3f}f
static const float CT_LO[CT_NV] = {{
{arr(self.LO, "%.3ff")}
}};
static const float CT_HI[CT_NV] = {{
{arr(self.HI, "%.3ff")}
}};
/* row i = speed i*CT_V_MAX/(CT_NV-1), column j = height between CT_LO[i] and CT_HI[i]; 255 = fully open */
static const uint8_t CT_U[CT_NV * CT_NH] = {{
{arr(self.u8.astype(np.uint8), "%d")}
}};
static inline float ct_lookup(float z, float v) {{
    if (v <= 0.0f) return z > CT_H_GOAL ? 1.0f : 0.0f;
    if (v > CT_V_MAX) v = CT_V_MAX;
    float vi = v / (CT_V_MAX / (CT_NV - 1));
    int i0 = (int)vi; if (i0 > CT_NV - 2) i0 = CT_NV - 2;
    float fv = vi - (float)i0;
    float lo = CT_LO[i0] * (1.0f - fv) + CT_LO[i0 + 1] * fv;
    float hi = CT_HI[i0] * (1.0f - fv) + CT_HI[i0 + 1] * fv;
    float xi = (z - lo) / (hi - lo);
    if (xi <= 0.0f) return 0.0f;
    if (xi >= 1.0f) return 1.0f;
    float hj = xi * (CT_NH - 1);
    int j0 = (int)hj; if (j0 > CT_NH - 2) j0 = CT_NH - 2;
    float fh = hj - (float)j0;
    const uint8_t *a = &CT_U[i0 * CT_NH + j0], *b = &CT_U[(i0 + 1) * CT_NH + j0];
    float r = (1.0f - fv) * ((1.0f - fh) * a[0] + fh * a[1]) + fv * ((1.0f - fh) * b[0] + fh * b[1]);
    return r / 255.0f;
}}
#endif
"""
        with open(path, "w", encoding="utf-8") as f:
            f.write(txt)


class _Grid:
    def __init__(self, V, LO, HI, h_goal, dh, n_h):
        self.V, self.LO, self.HI, self.h, self.dh = V, LO, HI, h_goal, dh
        self.n_v, self.n_h, self.v_cap = len(V), n_h, float(V[-1])
        self.dv = self.v_cap / (self.n_v - 1)
        xi = np.linspace(0.0, 1.0, n_h)
        self.Z = LO[:, None] + xi[None] * (HI - LO)[:, None]   # (n_v, n_h) node heights
        self.Vn = np.repeat(V[:, None], n_h, axis=1)

    def locate(self, z, v):
        """Classify points and give bilinear stencils on the mapped grid.
        status: 0 interior of X, 1 apogee window (terminal), 2 critical (terminal)."""
        z, v = np.broadcast_arrays(np.asarray(z, float), np.asarray(v, float))
        status = np.zeros(z.shape, np.int8)
        cost = np.zeros(z.shape)
        mu_t = np.zeros(z.shape)
        neg = v <= 0.0
        win = neg & (z > self.h - self.dh) & (z < self.h + self.dh)
        status[neg] = 2
        status[win] = 1
        cost[neg] = 1.0
        cost[win] = ((z[win] - self.h) / self.dh) ** 2          # alpha_h (z - h)^2, alpha = 1/dh^2
        mu_t[neg] = z[neg] > self.h
        vc = np.clip(v, 0.0, self.v_cap)
        vi = vc / self.dv
        i0 = np.clip(np.floor(vi).astype(int), 0, self.n_v - 2)
        fv = np.clip(vi - i0, 0.0, 1.0)
        lo = self.LO[i0] * (1 - fv) + self.LO[i0 + 1] * fv
        hi = self.HI[i0] * (1 - fv) + self.HI[i0 + 1] * fv
        xi = (z - lo) / (hi - lo)
        out = ~neg & ((xi < 0) | (xi > 1) | (v > self.v_cap))
        status[out] = 2
        cost[out] = 1.0
        mu_t[~neg] = (xi > 1)[~neg]
        hj = np.clip(xi, 0.0, 1.0) * (self.n_h - 1)
        j0 = np.clip(np.floor(hj).astype(int), 0, self.n_h - 2)
        fh = np.clip(hj - j0, 0.0, 1.0)
        base = i0 * self.n_h + j0
        idx = np.stack([base, base + 1, base + self.n_h, base + self.n_h + 1], -1).astype(np.int32)
        w = np.stack([(1 - fv) * (1 - fh), (1 - fv) * fh, fv * (1 - fh), fv * fh], -1)
        return status, cost, mu_t, idx, w


class _Problem:
    """Everything in value iteration that does not depend on lambda, precomputed once."""

    def __init__(self, G, model, noise, uk, bu, allowed_fn, order):
        self.G, self.uk, self.bu = G, uk, bu
        n_h = G.n_h
        zn, vn = G.Z[1:].ravel(), G.Vn[1:].ravel()           # nodes with v > 0
        self.N = len(zn)
        mu, Sig = noise.evaluate(vn, zn)
        fz, fv = (np.asarray(a) for a in model.step(*np.broadcast_arrays(
            zn[:, None], vn[:, None], uk[None, :])))
        mean_z, mean_v = fz + mu[:, 0, None], fv + mu[:, 1, None]
        ev, evec = np.linalg.eigh(Sig)
        A = evec * np.sqrt(np.clip(ev, 0, None))[:, None, :]  # Sigma = A A^T
        x, wq = np.polynomial.hermite_e.hermegauss(order)
        wq = wq / wq.sum()
        gx, gy = np.meshgrid(x, x, indexing="ij")
        xi_q = np.stack([gx.ravel(), gy.ravel()], -1)         # (Q, 2)
        self.WQ = np.outer(wq, wq).ravel()
        off = np.einsum("nab,qb->nqa", A, xi_q)               # (N, Q, 2)
        pz = mean_z[:, :, None] + off[:, None, :, 0]
        pv = mean_v[:, :, None] + off[:, None, :, 1]
        st, self.cost, self.mu_t, self.idx, self.w = G.locate(pz, pv)
        self.status = st
        self.apogee_pt = st != 0          # terminal points (apogee reached / funnel left): no rate cost, failure is already charged in r_crit
        self.interior = st == 0
        self.allowed = allowed_fn(zn, vn)
        self.cost = self.cost.astype(np.float32)
        self.mu_t = self.mu_t.astype(np.float32)
        self.w = self.w.astype(np.float32)
        self.n_h = n_h


def _init_state(P):
    G = P.G
    J = np.zeros(G.n_v * G.n_h)
    J[:G.n_h] = ((G.Z[0] - G.h) / G.dh) ** 2                  # v = 0 column: apogee cost
    mu = np.zeros(G.n_v * G.n_h)
    mu[:G.n_h] = (G.Z[0] > G.h).astype(float)                 # above target at apogee -> brakes open
    return J, mu


def _value_iteration(P, lam, J, mu_c):
    """Fixed lambda: iterate Eq. (17b) with the input-rate term of Eq. (11); returns J, policy index."""
    J, mu_c = J.copy(), mu_c.copy()
    h, rows = P.G.n_h, np.arange(P.N)
    uk = P.uk[None, :, None]
    converged = False
    for it in range(VI_MAX_ITER):
        Jp = np.where(P.interior, np.einsum("nkqc,nkqc->nkq", J[P.idx], P.w), P.cost)
        Mp = np.where(P.interior, np.einsum("nkqc,nkqc->nkq", mu_c[P.idx], P.w), P.mu_t)
        pen = np.where(P.apogee_pt, 0.0, ((Mp - uk) / P.bu) ** 2)
        Q = ((Jp + lam * pen) * P.WQ).sum(-1)
        Q = np.where(P.allowed, Q, np.inf)
        k = Q.argmin(1)
        Jn, mu_new = Q[rows, k], P.uk[k]
        dJ = np.abs(Jn - J[h:]).max()
        J[h:] = Jn
        mc_new = (1 - RELAX) * mu_c[h:] + RELAX * mu_new
        dmu = np.abs(mc_new - mu_c[h:]).max()
        mu_c[h:] = mc_new
        if dJ < VI_TOL and dmu < 1e-4:
            converged = True
            break
    return J, mu_c, k, converged, it + 1


def _policy_risks(P, k):
    """Eq. (20): r_u, r_crit and the expected apogee cost of the policy given by input indices k."""
    h, rows = P.G.n_h, np.arange(P.N)
    mu_full = np.zeros(P.G.n_v * h)
    mu_full[:h] = (P.G.Z[0] > P.G.h)
    mu_full[h:] = P.uk[k]
    idx, w = P.idx[rows, k], P.w[rows, k]
    inter, st = P.interior[rows, k], P.status[rows, k]
    Mp = np.where(inter, np.einsum("nqc,nqc->nq", mu_full[idx], w), P.mu_t[rows, k])
    Iu = (np.where(P.apogee_pt[rows, k], 0.0, ((Mp - P.uk[k][:, None]) / P.bu) ** 2) * P.WQ).sum(-1)
    crit_t = ((st == 2) * P.WQ).sum(-1)
    apg_t = ((np.where(st == 1, P.cost[rows, k], 0.0)) * P.WQ).sum(-1)
    out = {}
    for name, own, init0 in (("r_u", Iu, 0.0), ("r_crit", crit_t, 0.0), ("e_apg", apg_t, None)):
        r = np.zeros(P.G.n_v * h)
        if init0 is None:                                    # v = 0 column holds its apogee cost
            r[:h] = ((P.G.Z[0] - P.G.h) / P.G.dh) ** 2
        for _ in range(2000):
            nxt = own + (np.where(inter, np.einsum("nqc,nqc->nq", r[idx], w), 0.0) * P.WQ).sum(-1)
            if np.abs(nxt - r[h:]).max() < 1e-11:
                r[h:] = nxt
                break
            r[h:] = nxt
        out[name] = r
    return out, mu_full


def _at_points(G, field, z, v, terminal):
    """Interpolate a node field at points; terminal(status) gives the value of terminal points."""
    st, _, _, idx, w = G.locate(z, v)
    val = (field[idx] * w).sum(-1)
    return np.where(st == 0, val, terminal(st))


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------
def generate_control_table(noise_dir=None, out_dir=None, delta_u=None, full_stroke_time_s=None,
                           h_goal_agl=None, validate=True, seed=7, make_plot=True):
    """Solve Problem 3 with Algorithm 1 and write the byte look-up table for the rocket.

    Returns a dict with the ControlTable, the float policy/value/risk maps and the numbers
    needed to judge the result (lambda*, r_u, r_crit and the estimated success probability).
    """
    noise_dir = noise_dir or NOISE_DIR or os.path.join(sim.OUT_DIR, nm.OUT_SUBDIR)
    out_dir = out_dir or os.path.join(sim.OUT_DIR, OUT_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)
    delta_u = DELTA_U if delta_u is None else delta_u
    stroke = FULL_STROKE_TIME_S if full_stroke_time_s is None else full_stroke_time_s
    udot_max = 1.0 / stroke
    dt = nm.DT

    # ---- inputs from the noise map ----
    with open(os.path.join(noise_dir, "noise_fit.json"), encoding="utf-8") as f:
        fit = json.load(f)
    nodes = pd.read_csv(os.path.join(noise_dir, "noise_nodes.csv"))
    trans = pd.read_csv(os.path.join(noise_dir, "noise_transitions.csv"))
    model = nm._ReducedModel.from_npz(os.path.join(noise_dir, "reduced_model.npz"))
    if abs(fit["dt_s"] - dt) > 1e-9:
        raise ValueError(f"noise map used dt={fit['dt_s']}, noise_map.DT is now {dt}")
    h_goal = float(h_goal_agl) if h_goal_agl else fit["h_goal_agl_m"]
    if abs(h_goal - fit["h_goal_agl_m"]) > 1.0:
        print(f"WARNING: h_goal {h_goal:.0f} m differs from the {fit['h_goal_agl_m']:.0f} m the noise "
              "map was identified for; re-run map_disturbance_noise(h_goal_agl=...) to match.")
    dh = nm.DH_FRAC * h_goal
    mach_deploy = fit["mach_deploy"]

    # ---- grid on the funnel (paper Sec. 3.4) ----
    v_lo, z_lo = model.back_propagate(h_goal - dh, 0.0, fit["v_cap_ms"])
    v_hi, z_hi = model.back_propagate(h_goal + dh, 1.0, fit["v_cap_ms"])
    v_cap = min(fit["v_cap_ms"], v_lo[-1], v_hi[-1])
    V = np.linspace(0.0, v_cap, N_V)
    LO, HI = np.interp(V, v_lo, z_lo), np.interp(V, v_hi, z_hi)
    G = _Grid(V, LO, HI, h_goal, dh, N_H)
    gv = np.linspace(0.0, v_cap, 400)
    gamma = (gv, np.interp(gv, v_lo, z_lo), np.interp(gv, v_hi, z_hi))
    noise = _NoiseField(fit, nodes, gamma, NOISE_STD_SCALE)

    # ---- start states X0: first state of each flight where the brakes may act ----
    first = trans[(trans["mach_nominal"] < mach_deploy) & (trans["v"] > nm.V_MIN)]
    first = first.sort_values("t_k").groupby("flight").head(1)
    X0 = first[["z", "v"]].to_numpy()
    if len(X0) == 0:
        raise RuntimeError("No start states with Mach below the deployment limit in the noise map.")

    # ---- t_min(v): earliest time the retracted flow from X0 reaches each speed (Eq. 7) ----
    tmin = np.full(N_V, np.inf)
    for z0, v0 in X0:
        z, v, t, ts, vs = np.array([z0]), np.array([v0]), 0.0, [0.0], [float(v0)]
        while v[0] > 0.5 and t < 120.0:
            z, v = model.step(z, v, np.zeros(1), dt=0.05, n_sub=2)
            t += 0.05
            ts.append(t)
            vs.append(float(v[0]))
        t_at = np.interp(V, vs[::-1], ts[::-1], left=ts[-1], right=0.0)   # v above v0 -> 0 s
        tmin = np.minimum(tmin, t_at)
    ubar_v = np.minimum(udot_max * tmin, 1.0)                              # (N_V,)

    uk = np.linspace(0.0, 1.0, N_U)
    bu = udot_max * dt

    def allowed_fn(zn, vn):
        ub = np.interp(vn, V, ubar_v)
        ok = uk[None, :] <= ub[:, None] + 1e-9
        ok[model.mach(zn, vn) >= mach_deploy, 1:] = False                 # brakes locked above Mach limit
        ok[:, 0] = True
        return ok

    print(f"grid {N_V}x{N_H}, {N_U} input levels, GH order {GH_ORDER}; h_goal {h_goal:.0f} m "
          f"(+/-{dh:.0f}); {len(X0)} start states; b_u={bu:.2f} per step; building transitions...")
    P = _Problem(G, model, noise, uk, bu, allowed_fn, GH_ORDER)

    def x0_metrics(maps):
        z0, v0 = X0[:, 0], X0[:, 1]
        res = {}
        for name, term in (("r_u", lambda s: np.zeros(s.shape)),
                           ("r_crit", lambda s: (s == 2).astype(float)),
                           ("e_apg", lambda s: np.zeros(s.shape))):
            res[name] = float(_at_points(G, maps[name], z0, v0, term).mean())
        return res

    # ---- Algorithm 1 ----
    J0, mu0 = _init_state(P)
    log = []

    def solve(lam, J, mu):
        J, mu_c, k, ok, its = _value_iteration(P, lam, J, mu)
        maps, mu_pol = _policy_risks(P, k)
        met = x0_metrics(maps)
        log.append((lam, met["r_u"], met["r_crit"], met["e_apg"], its, ok))
        print(f"  lambda={lam:10.4g}  r_u(x_pad)={met['r_u']:.4f}  r_crit={met['r_crit']:.4f}  "
              f"apogee cost={met['e_apg']:.4f}  VI iterations={its}{'' if ok else ' (not converged)'}")
        return dict(lam=lam, J=J, mu_c=mu_c, k=k, maps=maps, mu_pol=mu_pol, met=met)

    best = solve(0.0, J0, mu0)
    if best["met"]["r_u"] >= delta_u:
        lam_hi, lam_lo = LAMBDA_START, 0.0
        sol = solve(lam_hi, best["J"], best["mu_c"])
        while sol["met"]["r_u"] >= delta_u and lam_hi < LAMBDA_CAP:
            prev = sol["met"]["r_u"]
            lam_lo, lam_hi = lam_hi, lam_hi * 4.0
            sol = solve(lam_hi, sol["J"], sol["mu_c"])
            if prev - sol["met"]["r_u"] < 1e-3 * max(prev, 1e-9):   # more lambda no longer helps
                break
        if sol["met"]["r_u"] >= delta_u:
            print(f"WARNING: r_u {sol['met']['r_u']:.3f} still above Delta_u={delta_u} at lambda="
                  f"{lam_hi:.3g}; the budget is not reachable with this actuator speed / noise. "
                  "Returning the smoothest policy found.")
            best = sol
        else:
            best = sol
            for _ in range(I_MAX):
                lam = 0.5 * (lam_lo + lam_hi)
                sol = solve(lam, best["J"], best["mu_c"])
                if sol["met"]["r_u"] < delta_u:
                    lam_hi, best = lam, sol
                else:
                    lam_lo = lam
    met = best["met"]
    p_success = 1.0 - met["r_crit"]

    # ---- table ----
    mu_grid = best["mu_pol"].reshape(N_V, N_H)
    u8 = np.rint(np.clip(mu_grid, 0, 1) * 255).astype(np.uint8)
    table = ControlTable(u8, V, LO, HI, h_goal, dh, dt, mach_deploy)
    extra = {"lambda_star": best["lam"], "r_u": met["r_u"], "r_crit": met["r_crit"],
             "J": best["J"].reshape(N_V, N_H), "r_crit_map": best["maps"]["r_crit"].reshape(N_V, N_H),
             "r_u_map": best["maps"]["r_u"].reshape(N_V, N_H)}
    table.extra = extra
    table.save(out_dir)
    summary = {"lambda_star": best["lam"], "delta_u": delta_u, "r_u_xpad": met["r_u"],
               "r_crit_xpad": met["r_crit"], "p_success_estimate": p_success,
               "expected_apogee_cost": met["e_apg"], "h_goal_agl_m": h_goal, "dh_m": dh,
               "n_v": N_V, "n_h": N_H, "n_u": N_U, "b_u": bu, "udot_max_per_s": udot_max,
               "dt_s": dt, "table_bytes": int(u8.size), "noise_std_scale": NOISE_STD_SCALE,
               "bisection_log": [dict(zip(("lambda", "r_u", "r_crit", "apogee_cost", "vi_iters",
                                           "converged"), map(lambda x: x if isinstance(x, (bool, int)) else float(x), r)))
                                 for r in log]}
    if validate:
        summary["rollout_check"] = _rollout_check(table, model, noise, X0, met, seed)
    with open(os.path.join(out_dir, "control_table_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    if make_plot:
        _plot(os.path.join(out_dir, "control_table.png"), table, G, extra, X0, summary)
    print(f"\nlambda* = {best['lam']:.4g} | r_u(x_pad) = {met['r_u']:.4f} (budget {delta_u}) | "
          f"estimated P(success) = {p_success:.3f} | files in {out_dir}")
    return {"table": table, "summary": summary, "grid": G, "noise": noise, "model": model,
            "X0": X0, "maps": best["maps"], "J": best["J"]}


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------
def _rollout_check(table, model, noise, X0, met, seed, m=None):
    """Closed-loop Monte Carlo in the reduced model: byte table + sampled w ~ N(mu_w, Sigma_w).
    Should agree with the DP numbers (r_crit, expected apogee cost) up to sampling error,
    interpolation and the one-byte quantisation."""
    m = m or N_VALIDATION_ROLLOUTS
    rng = np.random.default_rng(seed)
    z, v = X0[rng.integers(len(X0), size=m)].T.copy()
    alive = np.ones(m, bool)
    crit = np.zeros(m, bool)
    apg_cost = np.zeros(m)
    z_apo = np.full(m, np.nan)
    G_lo = lambda vv: np.interp(vv, table.V, table.LO)
    G_hi = lambda vv: np.interp(vv, table.V, table.HI)
    for _ in range(400):
        if not alive.any():
            break
        a = np.flatnonzero(alive)
        u = table.u(z[a], v[a])
        u = np.where(model.mach(z[a], v[a]) >= table.mach_deploy, 0.0, u)
        fz, fv = model.step(z[a], v[a], u, dt=table.dt)
        mu, S = noise.evaluate(v[a], z[a])
        ev, evec = np.linalg.eigh(S)
        A = evec * np.sqrt(np.clip(ev, 0, None))[:, None, :]
        w = mu + np.einsum("nab,nb->na", A, rng.standard_normal((len(a), 2)))
        zn, vn = fz + w[:, 0], fv + w[:, 1]
        z[a], v[a] = zn, vn
        stop = vn <= 0.0
        win = stop & (np.abs(zn - table.h_goal) < table.dh)
        apg_cost[a[win]] = ((zn[win] - table.h_goal) / table.dh) ** 2
        z_apo[a[win]] = zn[win]
        out = stop & ~win
        lo, hi = G_lo(np.minimum(vn, table.v_cap)), G_hi(np.minimum(vn, table.v_cap))
        leave = ~stop & ((zn < lo) | (zn > hi) | (vn > table.v_cap))
        crit[a[out | leave]] = True
        alive[a[stop | leave]] = False
    r = {"rollouts": int(m), "p_crit_rollout": float(crit.mean()),
         "p_crit_dp": met["r_crit"], "apogee_cost_rollout": float(apg_cost.mean()),
         "apogee_cost_dp": met["e_apg"]}
    ok = ~np.isnan(z_apo)
    if ok.any():
        r["apogee_error_rms_m"] = float(np.sqrt(np.mean((z_apo[ok] - table.h_goal) ** 2)))
        r["apogee_error_mean_m"] = float(np.mean(z_apo[ok] - table.h_goal))
    print("rollout check (reduced model, sampled noise):", {k: round(x, 4) for k, x in r.items()})
    return r


def _plot(path, table, G, extra, X0, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(17, 5.6))
    items = [("actuation u (0 closed, 1 open)", table.u8 / 255.0, "gray", (0, 1)),
             ("failure risk r_crit", extra["r_crit_map"], "magma", (0, 1)),
             ("input-rate risk r_u", extra["r_u_map"], "viridis", None)]
    for a, (title, M, cmap, lim) in zip(ax, items):
        pc = a.pcolormesh(G.Vn, G.Z, M, cmap=cmap, shading="gouraud",
                          **({"vmin": lim[0], "vmax": lim[1]} if lim else {}))
        fig.colorbar(pc, ax=a)
        a.plot(G.V, G.LO, "g-", lw=1)
        a.plot(G.V, G.HI, "r-", lw=1)
        # a.scatter(X0[:, 1], X0[:, 0], s=8, c="c", zorder=3)
        a.axhline(table.h_goal, color="w", ls=":", lw=0.8)
        a.set_title(title)
        a.set_xlabel("vertical velocity v [m/s]")
        a.set_ylabel("height AGL z [m]")
    fig.suptitle(f"Optimal actuation map: lambda*={summary['lambda_star']:.3g}, "
                 f"P(success)~{summary['p_success_estimate']:.2f}, h_goal={table.h_goal:.0f} m "
                 "(cyan: start states)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Closed-loop test in the full RocketPy simulation
# ----------------------------------------------------------------------------
_RP = {}


def _table_controller(time, sampling_rate, state, state_history, observed_variables,
                      air_brakes, sensors, environment):
    z = state[2]
    vx = state[3] - environment.wind_velocity_x(z)
    vy = state[4] - environment.wind_velocity_y(z)
    vz = state[5]
    mach = float(np.sqrt(vx**2 + vy**2 + vz**2) / environment.speed_of_sound(z))
    last = observed_variables[-1]
    level, tick = (0.0, -1) if len(last) < 4 else (last[1], last[3])
    tab = _RP["table"]
    if _RP["mode"] == "closed" or time <= sim.BURN_TIME:
        level = 0.0
    else:
        k = int((time - sim.BURN_TIME) / tab.dt + 1e-9)
        if k != tick:  # one command per dt, as in the design model
            tick = k
            level = float(tab.u(z - environment.elevation, vz)) if (mach < tab.mach_deploy and vz > 0) else 0.0
    air_brakes.deployment_level = level
    return (time, level, mach, tick)


def validate_in_rocketpy(table, n_flights=20, out_dir=None, cda=None):
    """Fly the table through your weather-only RocketPy Monte Carlo and compare apogee AGL
    with the brakes kept closed (same soundings, same order: a paired comparison)."""
    cda = sim.AIRBRAKE_CDA_M2[0] if cda is None else cda
    out_dir = out_dir or os.path.join(sim.OUT_DIR, OUT_SUBDIR)
    profiles = sim.load_profiles()
    rows = {}
    original = sim.controller_function
    sim.controller_function = _table_controller
    try:
        for mode in ("closed", "table"):
            _RP.update(table=table, mode=mode)
            mc = sim.build_montecarlo(cda, os.path.join(sim.OUT_DIR, f"ct_check_{mode}"), profiles)
            mc.simulate(number_of_simulations=n_flights, append=False, parallel=False)
            mc.import_results()
            rows[mode] = np.asarray(mc.results["apogee"], float) - sim.LAUNCH_ELEV
    finally:
        sim.controller_function = original
    res = {}
    for mode, a in rows.items():
        res[mode] = {"mean_agl_m": float(a.mean()), "std_m": float(a.std(ddof=1)),
                     "rms_error_m": float(np.sqrt(np.mean((a - table.h_goal) ** 2))),
                     "within_5pct": float(np.mean(np.abs(a - table.h_goal) < table.dh))}
    res["target_agl_m"] = table.h_goal
    res["n_flights"] = n_flights
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "rocketpy_check_apogees.csv"), index=False)
    with open(os.path.join(out_dir, "rocketpy_check.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":  # required on Windows
    out = generate_control_table()
    # validate_in_rocketpy(out["table"], n_flights=30)   # slow: flies 2 x n_flights full simulations