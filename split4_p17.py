#!/usr/bin/env python3
"""Split-4 (non-uniform quadrant) Kuramoto blowup solver with analytic Jacobians."""
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from proto_p17 import (
    circ_dist,
    eval_continuous,
    polish_for_sizes,
    realize_cluster_graph,
    round_sizes,
    verify_with_check_py,
)

WORK = Path.home() / "openphysics-submissions" / "p17-work"


def build_split4_problem(variant):
    """Build linear unpacking matrices (M_phi, M_w, M_p, phi_const, bounds, pair_idx, eq_idx)
    for split-4 variants:
      - '7q_sym': 8 clusters, phi=[-a,a,pi/2-b,pi/2+b,pi-c,pi+c,3pi/2-d,3pi/2+d], w ~ [1,q,1,1,1,q,1,1]
      - '7q_one': 8 clusters, phi=[-a,a,pi/2-b,pi/2+b,pi-c,pi+c,3pi/2-d,3pi/2+d], w ~ [1,q,1,1,1,1,1,1]
      - '6c_7q':  6 clusters (zeroing 3,7 of [1,q,1,0,1,q,1,0]), w ~ [1,q,1,1,q,1]
      - '8c_sym': 8 clusters, phi=[-a,a,pi/2-b,pi/2+b,pi-c,pi+c,3pi/2-d,3pi/2+d], free w_0..w_7
      - '8c_gen': 8 clusters, phi=quadrant + delta_0..7, free w_0..w_7
      - '12c_gen': 12 clusters (3 per quadrant), phi=quadrant + delta_0..11, free w_0..w_11
    In all variants: P_aa = 1, P_{opposite_quadrants} = 0, symmetric P_ab in [0, 1] otherwise.
    """
    if variant in ("7q_sym", "7q_one", "8c_sym", "8c_gen"):
        k = 8
        quads = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        q_centers = np.array([0.0, 0.0, np.pi / 2, np.pi / 2, np.pi, np.pi, 1.5 * np.pi, 1.5 * np.pi])
    elif variant == "6c_7q":
        k = 6
        quads = np.array([0, 0, 1, 2, 2, 3])
        q_centers = np.array([0.0, 0.0, np.pi / 2, np.pi, np.pi, 1.5 * np.pi])
    elif variant == "12c_gen":
        k = 12
        quads = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
        q_centers = (quads * (np.pi / 2)).astype(float)
    else:
        raise ValueError(f"Unknown variant: {variant}")

    pair_idx = [(a, b) for a in range(k) for b in range(a + 1, k)]
    active_pairs = [fi for fi, (a, b) in enumerate(pair_idx) if (quads[a] - quads[b]) % 4 != 2]
    n_p = len(active_pairs)
    n_pf = len(pair_idx)

    if variant in ("7q_sym", "7q_one", "8c_sym"):
        n_ang = 4
        ang_bounds = [(0.05, 0.6)] * 4
    elif variant == "6c_7q":
        n_ang = 4  # a, b_offset, c, d_offset
        ang_bounds = [(0.05, 0.6), (-0.6, 0.6), (0.05, 0.6), (-0.6, 0.6)]
    elif variant == "8c_gen":
        n_ang = 8
        ang_bounds = [(-0.6, 0.6)] * 8
    elif variant == "12c_gen":
        n_ang = 12
        ang_bounds = [(-0.6, 0.6)] * 12

    if variant in ("7q_sym", "7q_one", "6c_7q"):
        n_w = 2  # (u, v) where v = q * u, sum w = 1 enforced by eq_con
        w_bounds = [(0.05, 0.25), (0.02, 0.25)]
    else:
        n_w = k
        w_bounds = [(0.02, 0.35)] * k

    n_x = 1 + n_ang + n_w + n_p
    M_phi = np.zeros((k, n_x))
    M_w = np.zeros((k, n_x))
    M_p = np.zeros((n_pf, n_x))

    if variant in ("7q_sym", "7q_one", "8c_sym"):
        for q in range(4):
            M_phi[2 * q, 1 + q] = -1.0
            M_phi[2 * q + 1, 1 + q] = 1.0
    elif variant == "6c_7q":
        M_phi[0, 1] = -1.0
        M_phi[1, 1] = 1.0
        M_phi[2, 2] = 1.0
        M_phi[3, 3] = -1.0
        M_phi[4, 3] = 1.0
        M_phi[5, 4] = 1.0
    else:
        for i in range(k):
            M_phi[i, 1 + i] = 1.0

    w_off = 1 + n_ang
    if variant == "7q_sym":
        for i in range(8):
            M_w[i, w_off + (1 if i in (1, 5) else 0)] = 1.0
    elif variant == "7q_one":
        for i in range(8):
            M_w[i, w_off + (1 if i == 1 else 0)] = 1.0
    elif variant == "6c_7q":
        for i in range(6):
            M_w[i, w_off + (1 if i in (1, 4) else 0)] = 1.0
    else:
        for i in range(k):
            M_w[i, w_off + i] = 1.0

    p_off = 1 + n_ang + n_w
    for idx_p, fi in enumerate(active_pairs):
        M_p[fi, p_off + idx_p] = 1.0

    bounds = [(0.5, 0.85)] + ang_bounds + w_bounds + [(0.0, 1.0)] * n_p
    eq_idx = list(range(1, k))
    return k, M_phi, M_w, M_p, q_centers, bounds, pair_idx, active_pairs, eq_idx, n_ang, n_w


def solve_split4(variant, n_starts=40, time_budget=10.0, lam_min=2e-5, seed=42):
    t_start = time.time()
    k, M_phi, M_w, M_p, phi_const, bounds, pair_idx, active_pairs, eq_idx, n_ang, n_w = build_split4_problem(variant)
    n_x = len(bounds)
    iu = np.array([a for a, _ in pair_idx], dtype=int)
    ju = np.array([b for _, b in pair_idx], dtype=int)
    n_pf = len(pair_idx)

    def unpack(x):
        phi = M_phi @ x + phi_const
        w = M_w @ x
        p_vec = M_p @ x
        P = np.eye(k)
        P[iu, ju] = p_vec
        P[ju, iu] = p_vec
        return x[0], phi, w, P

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

        res_dict = dict(
            mu_epi=mu_epi, phi=phi, w=w, P=P,
            eq_all=eq_all, degs=degs, D=D, lam_inter=lam_inter,
            J_eq_phi=J_eq_phi, J_eq_w=J_eq_w, J_eq_p=J_eq_p,
            J_deg_w=J_deg_w, J_deg_p=J_deg_p,
            J_D_phi=J_D_phi, J_D_w=J_D_w, J_D_p=J_D_p,
            J_lam_phi=J_lam_phi, J_lam_w=J_lam_w, J_lam_p=J_lam_p,
        )
        cache[key] = res_dict
        return res_dict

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
        J_wsum = np.sum(M_w, axis=0, keepdims=True)
        J_eq = (
            c["J_eq_phi"][eq_idx] @ M_phi
            + c["J_eq_w"][eq_idx] @ M_w
            + c["J_eq_p"][eq_idx] @ M_p
        )
        return np.vstack((J_wsum, J_eq))

    def ineq_con(x):
        c = evaluate(x)
        return np.concatenate((
            c["degs"] - c["mu_epi"],
            c["D"] - lam_min,
            np.array([c["lam_inter"] - lam_min]),
        ))

    def ineq_jac(x):
        c = evaluate(x)
        J_deg = c["J_deg_w"] @ M_w + c["J_deg_p"] @ M_p
        J_deg[:, 0] -= 1.0
        J_D = c["J_D_phi"] @ M_phi + c["J_D_w"] @ M_w + c["J_D_p"] @ M_p
        J_lam = (c["J_lam_phi"] @ M_phi + c["J_lam_w"] @ M_w + c["J_lam_p"] @ M_p)[None, :]
        return np.vstack((J_deg, J_D, J_lam))

    rng = np.random.default_rng(seed)
    solutions = []
    for s_idx in range(n_starts):
        if time.time() - t_start > time_budget:
            break
        x0 = np.zeros(n_x)
        x0[0] = 0.68
        for i in range(1, 1 + n_ang):
            lo, hi = bounds[i]
            if lo < 0 < hi:
                sign = -1.0 if (i % 2 == 1) else 1.0
                x0[i] = sign * rng.uniform(0.05, 0.6)
            else:
                x0[i] = rng.uniform(0.05, min(0.6, hi))

        w_off = 1 + n_ang
        if variant in ("7q_sym", "7q_one", "6c_7q"):
            q_init = 0.64845 if s_idx % 2 == 0 else rng.uniform(0.45, 0.85)
            x0[w_off] = 1.0
            x0[w_off + 1] = q_init
        else:
            x0[w_off : w_off + n_w] = rng.uniform(0.05, 0.25, n_w)
        w_sum = np.sum(M_w @ x0)
        x0[w_off : w_off + n_w] /= w_sum

        phi0 = M_phi @ x0 + phi_const
        p_off = w_off + n_w
        for idx_p, fi in enumerate(active_pairs):
            a, b = pair_idx[fi]
            c = math.cos(phi0[b] - phi0[a])
            if c > 0.2:
                x0[p_off + idx_p] = rng.uniform(0.75, 1.0)
            elif c > -0.1:
                x0[p_off + idx_p] = rng.uniform(0.2, 0.8)
            else:
                x0[p_off + idx_p] = rng.uniform(0.0, 0.3)

        res = minimize(
            obj,
            x0,
            jac=obj_jac,
            method="SLSQP",
            bounds=bounds,
            constraints=[
                {"type": "eq", "fun": eq_con, "jac": eq_jac},
                {"type": "ineq", "fun": ineq_con, "jac": ineq_jac},
            ],
            options={"maxiter": 250, "ftol": 1e-10},
        )
        _, phi, w, P = unpack(res.x)
        w = w / np.sum(w)
        phi = (phi - phi[0]) % (2.0 * np.pi)
        phi = np.where(phi > np.pi, phi - 2.0 * np.pi, phi)
        phi[0] = 0.0
        mu, max_eq, d_intra, lam_inter, max_sep = eval_continuous(phi, w, P)
        if max_eq < 1e-7 and d_intra >= lam_min * 0.9 and lam_inter >= lam_min * 0.9 and max_sep >= 0.15:
            solutions.append((mu, variant, phi.copy(), w.copy(), P.copy(), max_eq, d_intra, lam_inter, max_sep))

    solutions.sort(key=lambda x: -x[0])
    return solutions


def main():
    t0 = time.time()
    print("=== Split-4 Kuramoto Search (lam_inter >= 2e-5) ===", flush=True)
    variants = [
        ("7q_sym", 40, 8.0, 101),
        ("7q_one", 40, 8.0, 202),
        ("6c_7q", 40, 6.0, 303),
        ("8c_sym", 40, 10.0, 404),
        ("8c_gen", 40, 10.0, 505),
        ("12c_gen", 40, 10.0, 606),
    ]

    all_sols = []
    for var, n_st, budget, seed in variants:
        if time.time() - t0 > 50.0:
            break
        tv = time.time()
        sols = solve_split4(var, n_starts=n_st, time_budget=min(budget, 52.0 - (time.time() - t0)), lam_min=2e-5, seed=seed)
        if sols:
            best = sols[0]
            print(
                f"[{var:8s} | {time.time()-tv:4.1f}s | {len(sols):2d} fe] best mu={best[0]:.6f}  "
                f"D_min={best[6]:.6f}  lam_inter={best[7]:.6f}  eq={best[5]:.1e}",
                flush=True,
            )
            all_sols.extend(sols)
        else:
            print(f"[{var:8s} | {time.time()-tv:4.1f}s] no feasible solution", flush=True)

    # Deduplicate by (variant, round(mu, 6)) and sort
    all_sols.sort(key=lambda x: -x[0])
    dedup = []
    seen = set()
    for s in all_sols:
        key = (s[1], round(s[0], 6))
        if key not in seen:
            seen.add(key)
            dedup.append(s)

    print(f"\n=== Top 5 Continuous Split-4 Solutions (search elapsed {time.time()-t0:.1f}s) ===", flush=True)
    for rank, (mu, var, phi, w, P, meq, dint, linter, sep) in enumerate(dedup[:5], 1):
        print(
            f"#{rank} [{var}] mu_cont={mu:.6f}  D_min={dint:.6f}  lam_inter={linter:.6f}  "
            f"eq={meq:.1e}  sep={sep:.3f}\n"
            f"   w={np.round(w, 6)}\n"
            f"   phi={np.round(phi, 6)}",
            flush=True,
        )

    if not dedup:
        print("No feasible solutions found.")
        return

    best_mu, best_var, best_phi, best_w, best_P, _, _, _, _ = dedup[0]
    if best_mu <= 0.6877:
        print(f"\nBest mu_cont={best_mu:.6f} <= 0.6877; skipping N~4000 realization.")
        return

    print(f"\n=== Realizing best ({best_var}, mu_cont={best_mu:.6f}) at N in [3984..4000] ===", flush=True)
    # Score each N in [3984..4000] by estimated integer min_degree / (N - 1)
    n_candidates = []
    for N in range(3984, 4001):
        sizes = round_sizes(best_w, N)
        # Estimate integer delta from P_mat and sizes
        k = len(sizes)
        est_degs = np.zeros(k, dtype=int)
        for a in range(k):
            est_degs[a] += sizes[a] - 1
            for b in range(a + 1, k):
                e = int(round(float(np.clip(best_P[a, b], 0.0, 1.0)) * sizes[a] * sizes[b]))
                est_degs[a] += e // sizes[a]
                est_degs[b] += e // sizes[b]
        est_mu = int(est_degs.min()) / (N - 1)
        n_candidates.append((est_mu, N, sizes))
    n_candidates.sort(key=lambda x: -x[0])

    best_real = None
    for _, N, sizes in n_candidates[:5]:
        phi_N, P_N = polish_for_sizes(best_phi, sizes, best_P, lam_min=2e-5)
        n_act, delta, delta_max, _, _, g_norm, lmin, pd_1e4, sep = realize_cluster_graph(
            sizes, P_N, phi_N, full_newton=False
        )
        mu_act = delta / (n_act - 1)
        print(
            f"[N={n_act}] delta={delta}, Delta={delta_max}, mu={mu_act:.6f} ({delta}/{n_act-1}), "
            f"g={g_norm:.2e}, PD(H_red-1e-4*I)={pd_1e4}, sep={sep:.3f}",
            flush=True,
        )
        if pd_1e4 and g_norm < 1e-8 and (best_real is None or mu_act > best_real[0]):
            best_real = (mu_act, n_act, delta, sizes, phi_N, P_N)

    # Verify a scaled N<=400 version with check.py
    sizes_400 = round_sizes(best_w, 400)
    phi_400, P_400 = polish_for_sizes(best_phi, sizes_400, best_P, lam_min=5e-4)
    n1, d1, dmax1, adj1, th1, g1, lmin1, pd1, sep1 = realize_cluster_graph(
        sizes_400, P_400, phi_400, full_newton=True
    )
    chk = verify_with_check_py(n1, adj1, th1)
    print(
        f"\n[N<=400 check.py] n={n1}, delta={d1}, Delta={dmax1}, mu={d1/(n1-1):.6f}, "
        f"g={g1:.2e}, lmin={lmin1:.5f}, sep={sep1:.3f} | "
        f"valid={chk.get('valid')} mu={chk.get('mu')} score={chk.get('score')} ms={chk.get('milestone')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
