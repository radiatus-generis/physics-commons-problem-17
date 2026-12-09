#!/usr/bin/env python3
"""Focused next experiment for p17:
1. Break angle-pairing & opposite-quadrant constraints in 8-cluster / 7+q split-4
   and k in {8, 9, 10} continuous epigraph searches (analytic Jacobians + SLSQP),
   warm-started from the mu=0.687444 8c state and q~0.65 asymmetric 7+q seeds.
2. Fine N in [3960..4000] integer realization + Newton polish + LAPACK stability
   verification aimed at beating 2740/3987 (0.687234) and 2748/3999 (0.687172).
"""
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from proto_p17 import eval_continuous, verify_with_check_py
from push_p17 import polish_for_sizes_fast, realize_and_polish_newton, round_sizes_hamilton

WORK = Path.home() / "openphysics-submissions" / "p17-work"

# Best 8-cluster continuous state from split4_p17.py (mu_cont = 0.687444)
PHI_8C_BEST = np.array([
    0.0, 0.464005, 1.570796, 2.034801,
    -3.141593, -2.677588, -1.570796, -1.106791,
])
W_8C_BEST = np.full(8, 0.125)


def solve_unrestricted_k(k, starts, time_budget=30.0, lam_min=1e-5):
    """SLSQP with analytic Jacobians for unrestricted k-cluster blowup (phi_0=0)."""
    t_start = time.time()
    pair_idx = [(a, b) for a in range(k) for b in range(a + 1, k)]
    n_pf = len(pair_idx)
    iu = np.array([a for a, _ in pair_idx], dtype=int)
    ju = np.array([b for _, b in pair_idx], dtype=int)

    # x = [mu_epi, phi_1..phi_{k-1}, w_0..w_{k-1}, p_0..p_{n_pf-1}]
    n_ang = k - 1
    n_w = k
    n_x = 1 + n_ang + n_w + n_pf
    bounds = (
        [(0.5, 0.85)]
        + [(-math.pi, math.pi)] * n_ang
        + [(0.02, 0.45)] * n_w
        + [(0.0, 1.0)] * n_pf
    )
    eq_idx = list(range(1, k))

    def unpack(x):
        phi = np.zeros(k)
        phi[1:] = x[1 : 1 + n_ang]
        w = x[1 + n_ang : 1 + n_ang + n_w]
        p_vec = x[1 + n_ang + n_w :]
        P = np.eye(k)
        P[iu, ju] = p_vec
        P[ju, iu] = p_vec
        return float(x[0]), phi, w, P

    cache = {}

    def evaluate(x):
        key = x.tobytes()
        if key in cache:
            return cache[key]
        if len(cache) > 8:
            cache.clear()
        mu_epi, phi, w, P = unpack(x)
        diff = phi[None, :] - phi[:, None]
        S = np.sin(diff)
        C = np.cos(diff)
        PS = P * S
        PC = P * C
        eq_all = PS @ w
        degs = P @ w
        D = PC @ w
        sw = np.sqrt(np.maximum(w, 1e-12))
        H_sym = np.diag(D) - (sw[:, None] * PC * sw[None, :])
        H_proj = H_sym + 10.0 * np.outer(sw, sw)
        evals, evecs = np.linalg.eigh(H_proj)
        lam_inter = float(evals[0])
        v = evecs[:, 0]

        J_eq_phi = PC * w[None, :]
        np.fill_diagonal(J_eq_phi, -(D - w))
        J_eq_w = PS
        J_eq_p = np.zeros((k, n_pf))
        J_eq_p[iu, np.arange(n_pf)] = w[ju] * S[iu, ju]
        J_eq_p[ju, np.arange(n_pf)] = -w[iu] * S[iu, ju]

        J_deg_w = P
        J_deg_p = np.zeros((k, n_pf))
        J_deg_p[iu, np.arange(n_pf)] = w[ju]
        J_deg_p[ju, np.arange(n_pf)] = w[iu]

        J_D_phi = -PS * w[None, :]
        np.fill_diagonal(J_D_phi, eq_all)
        J_D_w = PC
        J_D_p = np.zeros((k, n_pf))
        J_D_p[iu, np.arange(n_pf)] = w[ju] * C[iu, ju]
        J_D_p[ju, np.arange(n_pf)] = w[iu] * C[iu, ju]

        u_vec = v / sw
        Q = (u_vec[:, None] - u_vec[None, :]) ** 2
        J_lam_phi = np.sum((w[:, None] * w[None, :] * PS) * Q, axis=1)
        v_sw = float(np.dot(v, sw))
        PC_off = PC.copy()
        np.fill_diagonal(PC_off, 0.0)
        J_lam_w = (PC_off @ (v ** 2)) - (v / sw) * (PC_off @ (v * sw)) + 10.0 * v_sw * (v / sw)
        J_lam_p = w[iu] * w[ju] * C[iu, ju] * Q[iu, ju]

        out = dict(
            mu_epi=mu_epi, phi=phi, w=w, P=P,
            eq_all=eq_all, degs=degs, D=D, lam_inter=lam_inter,
            J_eq_phi=J_eq_phi[:, 1:], J_eq_w=J_eq_w, J_eq_p=J_eq_p,
            J_deg_w=J_deg_w, J_deg_p=J_deg_p,
            J_D_phi=J_D_phi[:, 1:], J_D_w=J_D_w, J_D_p=J_D_p,
            J_lam_phi=J_lam_phi[1:], J_lam_w=J_lam_w, J_lam_p=J_lam_p,
        )
        cache[key] = out
        return out

    def obj(x):
        return -x[0]

    def obj_jac(x):
        g = np.zeros(n_x)
        g[0] = -1.0
        return g

    def eq_con(x):
        c = evaluate(x)
        return np.concatenate(([np.sum(c["w"]) - 1.0], c["eq_all"][eq_idx]))

    def eq_jac(x):
        c = evaluate(x)
        J = np.zeros((1 + len(eq_idx), n_x))
        J[0, 1 + n_ang : 1 + n_ang + n_w] = 1.0
        J[1:, 1 : 1 + n_ang] = c["J_eq_phi"][eq_idx]
        J[1:, 1 + n_ang : 1 + n_ang + n_w] = c["J_eq_w"][eq_idx]
        J[1:, 1 + n_ang + n_w :] = c["J_eq_p"][eq_idx]
        return J

    def ineq_con(x):
        c = evaluate(x)
        return np.concatenate((
            c["degs"] - c["mu_epi"],
            c["D"] - lam_min,
            np.array([c["lam_inter"] - lam_min]),
        ))

    def ineq_jac(x):
        c = evaluate(x)
        n_c = 2 * k + 1
        J = np.zeros((n_c, n_x))
        J[:k, 0] = -1.0
        J[:k, 1 + n_ang : 1 + n_ang + n_w] = c["J_deg_w"]
        J[:k, 1 + n_ang + n_w :] = c["J_deg_p"]

        J[k : 2 * k, 1 : 1 + n_ang] = c["J_D_phi"]
        J[k : 2 * k, 1 + n_ang : 1 + n_ang + n_w] = c["J_D_w"]
        J[k : 2 * k, 1 + n_ang + n_w :] = c["J_D_p"]

        J[2 * k, 1 : 1 + n_ang] = c["J_lam_phi"]
        J[2 * k, 1 + n_ang : 1 + n_ang + n_w] = c["J_lam_w"]
        J[2 * k, 1 + n_ang + n_w :] = c["J_lam_p"]
        return J

    sols = []
    for phi0, w0, P0, tag in starts:
        if time.time() - t_start > time_budget:
            break
        x0 = np.zeros(n_x)
        x0[0] = 0.685
        phi_shift = (phi0 - phi0[0]) % (2.0 * math.pi)
        phi_shift = np.where(phi_shift > math.pi, phi_shift - 2.0 * math.pi, phi_shift)
        x0[1 : 1 + n_ang] = phi_shift[1:]
        x0[1 + n_ang : 1 + n_ang + n_w] = w0 / np.sum(w0)
        x0[1 + n_ang + n_w :] = np.clip(P0[iu, ju], 0.0, 1.0)

        res = minimize(
            obj, x0, jac=obj_jac, method="SLSQP", bounds=bounds,
            constraints=[
                {"type": "eq", "fun": eq_con, "jac": eq_jac},
                {"type": "ineq", "fun": ineq_con, "jac": ineq_jac},
            ],
            options={"maxiter": 350, "ftol": 1e-11},
        )
        _, phi, w, P = unpack(res.x)
        w = w / np.sum(w)
        phi = (phi - phi[0]) % (2.0 * math.pi)
        phi = np.where(phi > math.pi, phi - 2.0 * math.pi, phi)
        phi[0] = 0.0
        mu, max_eq, d_intra, lam_inter, max_sep = eval_continuous(phi, w, P)
        if max_eq < 1e-7 and d_intra >= lam_min * 0.9 and lam_inter >= lam_min * 0.9 and max_sep >= 0.15:
            sols.append((mu, tag, phi.copy(), w.copy(), P.copy(), max_eq, d_intra, lam_inter, max_sep))

    sols.sort(key=lambda t: -t[0])
    return sols, time.time() - t_start


def build_starts_k8(rng):
    starts = []
    # Base P from cos(dphi) > -0.1
    def p_from_phi(phi, jitter=0.0):
        diff = phi[None, :] - phi[:, None]
        C = np.cos(diff)
        P = np.where(C > 0.2, 1.0, np.where(C > -0.2, 0.5, 0.0))
        if jitter > 0:
            noise = rng.uniform(-jitter, jitter, P.shape)
            noise = 0.5 * (noise + noise.T)
            P = np.clip(P + noise, 0.0, 1.0)
        np.fill_diagonal(P, 1.0)
        return P

    # 1. Warm-started symmetry-broken perturbations around PHI_8C_BEST
    for i in range(15):
        phi = PHI_8C_BEST + rng.normal(0.0, 0.06, 8)
        w = W_8C_BEST + rng.normal(0.0, 0.015, 8)
        w = np.clip(w, 0.03, 0.30)
        starts.append((phi, w, p_from_phi(phi, 0.15), f"k8_warm_{i}"))

    # 2. Asymmetric 7+q* split-4 seeds (q ~ 0.65, free angles)
    for i in range(25):
        q = 0.65057 if i < 5 else rng.uniform(0.45, 0.85)
        w = np.array([1.0, q, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        w = w / np.sum(w)
        # Split quadrant 0 asymmetrically, plus mild shifts in quadrants 1,2,3
        a1 = rng.uniform(0.05, 0.35)
        a2 = rng.uniform(0.15, 0.55)
        b = rng.uniform(0.15, 0.45)
        c = rng.uniform(0.15, 0.45)
        d = rng.uniform(0.15, 0.45)
        phi = np.array([
            0.0, a2,
            math.pi / 2 - b + rng.normal(0, 0.05), math.pi / 2 + b + rng.normal(0, 0.05),
            math.pi - c + rng.normal(0, 0.05), math.pi + c + rng.normal(0, 0.05),
            1.5 * math.pi - d + rng.normal(0, 0.05), 1.5 * math.pi + d + rng.normal(0, 0.05),
        ]) + rng.normal(0.0, 0.03, 8)
        phi[0] = 0.0
        starts.append((phi, w, p_from_phi(phi, 0.2), f"k8_7q_{i}"))
    return starts


def build_starts_k9_10(k, rng):
    starts = []
    for i in range(25):
        phi = np.sort(rng.uniform(0.0, 2.0 * math.pi, k))
        phi -= phi[0]
        # Also include 4-quadrant split with extra clusters
        if i < 12:
            base = np.array([0.0, 0.35, 1.57, 1.95, 3.14, 3.55, 4.71, 5.10])
            extra = rng.uniform(0.0, 2.0 * math.pi, k - 8)
            phi = np.sort(np.concatenate([base + rng.normal(0, 0.08, 8), extra]))
            phi -= phi[0]
        w = rng.uniform(0.04, 0.18, k)
        w /= np.sum(w)
        diff = phi[None, :] - phi[:, None]
        C = np.cos(diff)
        P = np.where(C > 0.15, 1.0, np.where(C > -0.25, 0.5, 0.0))
        P = np.clip(P + 0.5 * (lambda n: n + n.T)(rng.uniform(-0.2, 0.2, P.shape)), 0.0, 1.0)
        np.fill_diagonal(P, 1.0)
        starts.append((phi, w, P, f"k{k}_init_{i}"))
    return starts


def main():
    t_all = time.time()
    rng = np.random.default_rng(20261209)

    print("=== Part 1: Unrestricted Split-4 / Asymmetric Continuous Search (lam_min=1e-5) ===", flush=True)
    candidates = []

    sols_k8, dt8 = solve_unrestricted_k(8, build_starts_k8(rng), time_budget=40.0, lam_min=1e-5)
    print(f"[k=8  | {dt8:.1f}s | feas={len(sols_k8)}/40]", end=" ", flush=True)
    if sols_k8:
        mu, tag, phi, w, P, eq, dmin, linter, sep = sols_k8[0]
        print(f"best={mu:.6f} ({tag}) eq={eq:.2e} D_min={dmin:.5f} lam_inter={linter:.2e} sep={sep:.3f}", flush=True)
        candidates.append((mu, f"unr_{tag}", phi, w, P, linter))
    else:
        print("no feasible solution", flush=True)

    for k in (9, 10):
        sols_k, dtk = solve_unrestricted_k(k, build_starts_k9_10(k, rng), time_budget=30.0, lam_min=1e-5)
        print(f"[k={k:<2d} | {dtk:.1f}s | feas={len(sols_k)}/25]", end=" ", flush=True)
        if sols_k:
            mu, tag, phi, w, P, eq, dmin, linter, sep = sols_k[0]
            print(f"best={mu:.6f} ({tag}) eq={eq:.2e} D_min={dmin:.5f} lam_inter={linter:.2e} sep={sep:.3f}", flush=True)
            candidates.append((mu, f"unr_{tag}", phi, w, P, linter))
        else:
            print("no feasible solution", flush=True)

    # Include the 8c_sym 0.687444 solution as baseline for N~4000 realization if needed
    # Reconstruct its exact P via a 1-start polish on PHI_8C_BEST
    P_8c_init = np.where(np.cos(PHI_8C_BEST[None, :] - PHI_8C_BEST[:, None]) > 0.2, 1.0,
                         np.where(np.cos(PHI_8C_BEST[None, :] - PHI_8C_BEST[:, None]) > -0.2, 0.5, 0.0))
    np.fill_diagonal(P_8c_init, 1.0)
    sols_8c_ref, _ = solve_unrestricted_k(8, [(PHI_8C_BEST, W_8C_BEST, P_8c_init, "ref_8c")], time_budget=10.0, lam_min=1e-5)
    if sols_8c_ref:
        mu, tag, phi, w, P, eq, dmin, linter, sep = sols_8c_ref[0]
        print(f"[ref_8c] mu={mu:.6f} eq={eq:.2e} D_min={dmin:.5f} lam_inter={linter:.2e}", flush=True)
        candidates.append((mu, "ref_8c", phi, w, P, linter))

    candidates.sort(key=lambda t: -t[0])
    print("\n=== Part 2: Fine N in [3960..4000] Realization Sweep (lam_min=1e-5) ===", flush=True)

    best_real = None
    for rank, (mu_c, tag, phi, w, P, linter) in enumerate(candidates[:2], 1):
        # Scan all N in [3960..4000] by estimated integer mu
        est_list = []
        k = len(w)
        for N in range(3960, 4001):
            sizes = round_sizes_hamilton(w, N)
            est_degs = np.zeros(k, dtype=int)
            for a in range(k):
                est_degs[a] += sizes[a] - 1
                for b in range(a + 1, k):
                    e = int(round(float(np.clip(P[a, b], 0.0, 1.0)) * sizes[a] * sizes[b]))
                    est_degs[a] += e // sizes[a]
                    est_degs[b] += e // sizes[b]
            est_list.append((int(est_degs.min()) / (N - 1), N, sizes))
        est_list.sort(key=lambda t: -t[0])

        print(f"\n[Candidate #{rank} {tag}: mu_cont={mu_c:.6f}, top 5 N by est_mu]", flush=True)
        for est_mu, N, sizes in est_list[:5]:
            t_r = time.time()
            phi_N, P_N = polish_for_sizes_fast(phi, sizes, P, lam_min=1e-5, w_orig=w)
            res_N = realize_and_polish_newton(sizes, P_N, phi_N, max_newton=30, tol_inf=1e-12)
            mu_N = res_N["delta"] / (res_N["n"] - 1.0)
            dt_r = time.time() - t_r
            print(
                f"  N={res_N['n']} ({dt_r:.1f}s): delta={res_N['delta']} Delta={res_N['delta_max']} "
                f"mu={mu_N:.6f} ({res_N['delta']}/{res_N['n']-1}) ||grad||_inf={res_N['g_inf']:.2e} "
                f"PD(H-1e-4I)={res_N['pd_1e4']} lam0={res_N['lam0']:.3e} "
                f"16gDelta<lam0^2={res_N['ineq_ok']} sep={res_N['sep']:.3f}",
                flush=True,
            )
            if res_N["pd_1e4"] and res_N["ineq_ok"] and (best_real is None or mu_N > best_real[0]):
                best_real = (mu_N, res_N["n"], res_N["delta"], tag, res_N)

    if best_real is not None:
        mu_N, n_best, d_best, tag_best, _ = best_real
        print(f"\nBest verified N~4000 realization: {tag_best} -> n={n_best}, delta={d_best}, mu={mu_N:.6f} ({d_best}/{n_best-1})", flush=True)
    print(f"Total runtime: {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
