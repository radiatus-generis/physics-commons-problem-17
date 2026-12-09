#!/usr/bin/env python3
"""Focused equilibrium and cluster-regularization polishing pass on unr_k9_init_7
(targeting N=3990 and N=3987):
1. Re-polish continuous unr_k9_init_7 at lam_min in {1e-5, 5e-5, 1e-4}.
2. Polish (phi_N, P_N) for exact integer cluster fractions w_act = sizes / N.
3. Realize simple graph with balanced intra/inter-cluster degrees, then run:
   - Stage A: L-BFGS-B on V(theta) to drive ||grad||_inf from O(1) down to < 1e-6.
   - Stage B: Full Newton + chord-Newton with Cholesky to drive ||grad||_inf < 1e-12.
   - Stage C: LAPACK PD(H_red - 1e-4*I) and 16*g*Delta < lam0^2 verification.
"""
import math
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.optimize import minimize

from exp_split4_push import build_starts_k9_10, solve_unrestricted_k
from proto_p17 import circ_dist, eval_continuous
from push_p17 import polish_for_sizes_fast, round_sizes_hamilton

WORK = Path.home() / "openphysics-submissions" / "p17-work"


def realize_and_lbfgs_newton(sizes, P_mat, phi_c, lbfgs_maxiter=250, max_newton=12, tol_inf=1e-12):
    """Realize balanced simple graph, run L-BFGS-B on V(theta), then Newton polish."""
    t0 = time.time()
    K = len(sizes)
    n = int(sum(sizes))
    offsets = np.cumsum([0] + list(sizes))
    adj = np.zeros((n, n), dtype=np.uint8)
    theta = np.zeros(n, dtype=np.float64)

    for a in range(K):
        na = int(sizes[a])
        theta[offsets[a] : offsets[a + 1]] = phi_c[a]
        deg_a = min(na - 1, int(round(P_mat[a, a] * (na - 1))))
        if deg_a >= na - 1:
            u_idx = np.arange(offsets[a], offsets[a + 1])
            block = np.ones((na, na), dtype=np.uint8)
            np.fill_diagonal(block, 0)
            adj[np.ix_(u_idx, u_idx)] = block
        elif deg_a > 0:
            half = deg_a // 2
            for u in range(na):
                for step in range(1, half + 1):
                    v = (u + step) % na
                    adj[offsets[a] + u, offsets[a] + v] = adj[offsets[a] + v, offsets[a] + u] = 1
                if deg_a % 2 == 1 and na % 2 == 0:
                    v = (u + na // 2) % na
                    adj[offsets[a] + u, offsets[a] + v] = adj[offsets[a] + v, offsets[a] + u] = 1

    cur_deg = adj.sum(axis=1).astype(int)
    for a in range(K):
        na = int(sizes[a])
        for b in range(a + 1, K):
            nb = int(sizes[b])
            p = float(np.clip(P_mat[a, b], 0.0, 1.0))
            total_e = int(round(p * na * nb))
            if total_e <= 0:
                continue
            if total_e >= na * nb:
                adj[offsets[a] : offsets[a + 1], offsets[b] : offsets[b + 1]] = 1
                adj[offsets[b] : offsets[b + 1], offsets[a] : offsets[a + 1]] = 1
                cur_deg[offsets[a] : offsets[a + 1]] += nb
                cur_deg[offsets[b] : offsets[b + 1]] += na
            else:
                order_a = np.argsort(cur_deg[offsets[a] : offsets[a + 1]], kind="mergesort")
                deg_u = np.full(na, total_e // na, dtype=int)
                deg_u[order_a[: total_e % na]] += 1

                order_b = np.argsort(cur_deg[offsets[b] : offsets[b + 1]], kind="mergesort")
                rem_v = np.full(nb, total_e // nb, dtype=int)
                rem_v[order_b[: total_e % nb]] += 1

                for u in np.argsort(-deg_u, kind="mergesort"):
                    k_u = int(deg_u[u])
                    if k_u > 0:
                        chosen = np.argpartition(-rem_v, k_u - 1)[:k_u]
                        adj[offsets[a] + u, offsets[b] + chosen] = 1
                        adj[offsets[b] + chosen, offsets[a] + u] = 1
                        rem_v[chosen] -= 1
                cur_deg[offsets[a] : offsets[a + 1]] += deg_u
                cur_deg[offsets[b] : offsets[b + 1]] += total_e // nb
                cur_deg[offsets[b] + order_b[: total_e % nb]] += 1

    degs = adj.sum(axis=1)
    delta = int(degs.min())
    delta_max = int(degs.max())
    n_edges = int(degs.sum() // 2)

    theta = (theta - theta[0]) % (2.0 * math.pi)
    theta = np.where(theta > math.pi, theta - 2.0 * math.pi, theta)
    theta[0] = 0.0

    A_f = adj.astype(np.float64)

    def grad_fn(th):
        # grad_fn[i] = sum_j A_ij sin(th_j - th_i) = - dV/dth_i
        c_th = np.cos(th)
        s_th = np.sin(th)
        return c_th * (A_f @ s_th) - s_th * (A_f @ c_th)

    def v_and_g(th_red):
        th = np.empty(n, dtype=np.float64)
        th[0] = 0.0
        th[1:] = th_red
        c_th = np.cos(th)
        s_th = np.sin(th)
        Ac = A_f @ c_th
        As = A_f @ s_th
        # V = 0.5 * sum_i deg_i - 0.5 * sum_i (c_i Ac_i + s_i As_i)
        V = float(n_edges) - 0.5 * float(np.dot(c_th, Ac) + np.dot(s_th, As))
        # dV/dth_i = -(c_i As_i - s_i Ac_i)
        g_red = -(c_th[1:] * As[1:] - s_th[1:] * Ac[1:])
        return V, g_red

    g_init = float(np.max(np.abs(grad_fn(theta)[1:])))

    # Stage A: L-BFGS-B on V(theta_red)
    res_lb = minimize(
        v_and_g,
        theta[1:].copy(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": lbfgs_maxiter, "ftol": 1e-15, "gtol": 1e-8},
    )
    theta[1:] = res_lb.x
    g_after_lbfgs = float(np.max(np.abs(grad_fn(theta)[1:])))

    # Stage B: Full Newton + chord-Newton
    def hess_fn(th):
        c_th = np.cos(th)
        s_th = np.sin(th)
        W = A_f * (np.outer(c_th, c_th) + np.outer(s_th, s_th))
        H = -W
        H[np.diag_indices_from(H)] = W.sum(axis=1)
        return H

    c_fac = None
    n_fac = 0
    for it in range(max_newton):
        grad = grad_fn(theta)
        ginf = float(np.max(np.abs(grad[1:])))
        if ginf < tol_inf:
            break
        if c_fac is None or ginf > 1e-7 or n_fac < 4:
            H = hess_fn(theta)
            try:
                c_fac = cho_factor(H[1:, 1:], lower=True, check_finite=False)
                n_fac += 1
            except LinAlgError:
                break
        step = cho_solve(c_fac, grad[1:], check_finite=False)
        alpha = 1.0
        accepted = False
        while alpha >= 1e-4:
            cand = theta.copy()
            cand[1:] += alpha * step
            cand_ginf = float(np.max(np.abs(grad_fn(cand)[1:])))
            if cand_ginf < ginf:
                theta = cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    # Stage C: Final evaluation & LAPACK Cholesky verification
    grad = grad_fn(theta)
    g_inf = float(np.max(np.abs(grad[1:])))
    g_2 = float(np.linalg.norm(grad[1:]))
    H = hess_fn(theta)
    H_red = H[1:, 1:]
    m = n - 1

    lam0 = -1.0
    pd_1e4 = False
    try:
        L_base = cho_factor(H_red, lower=True, check_finite=False)
        rng = np.random.default_rng(12345)
        v = rng.uniform(-1.0, 1.0, m)
        lam_est = None
        for it in range(25):
            v = v / np.linalg.norm(v)
            y = cho_solve(L_base, v, check_finite=False)
            new = 1.0 / float(np.linalg.norm(y))
            v = y
            if it >= 6 and lam_est is not None and abs(new - lam_est) <= 1e-4 * new:
                lam_est = new
                break
            lam_est = new
        lam0 = float(lam_est)
        H_shift = H_red.copy()
        H_shift[np.diag_indices_from(H_shift)] -= 1e-4
        cho_factor(H_shift, lower=True, check_finite=False)
        pd_1e4 = True
    except LinAlgError:
        pass

    ineq_ok = (lam0 > 0.0) and (16.0 * g_2 * delta_max < lam0 * lam0)
    sep = max(circ_dist(float(t), float(theta[0])) for t in theta)
    return {
        "n": n,
        "delta": delta,
        "delta_max": delta_max,
        "mu": delta / (n - 1.0),
        "g_init": g_init,
        "g_lbfgs": g_after_lbfgs,
        "g_inf": g_inf,
        "g_2": g_2,
        "n_fac": n_fac,
        "lam0": lam0,
        "pd_1e4": pd_1e4,
        "ineq_ok": ineq_ok,
        "sep": sep,
        "elapsed": time.time() - t0,
    }


def main():
    t_all = time.time()
    rng = np.random.default_rng(20261209)
    # Advance rng past build_starts_k8 (which consumed 40 starts) so we hit exact k9_init_7
    from exp_split4_push import build_starts_k8
    _ = build_starts_k8(rng)
    starts_k9 = build_starts_k9_10(9, rng)

    print("=== Step 1: Reconstruct & Polish unr_k9_init_7 ===", flush=True)
    init7 = [s for s in starts_k9 if s[3] == "k9_init_7"]
    sols_1e5, dt = solve_unrestricted_k(9, init7, time_budget=15.0, lam_min=1e-5)
    if not sols_1e5:
        print("Failed to reconstruct k9_init_7; exiting.", flush=True)
        return
    mu, tag, phi0, w0, P0, eq, dmin, linter, sep = sols_1e5[0]
    print(f"[base lam_min=1e-5 ({dt:.1f}s)] mu_cont={mu:.6f} eq={eq:.2e} D_min={dmin:.5f} lam_inter={linter:.2e}", flush=True)
    print("  w  =", np.round(w0, 6).tolist(), flush=True)
    print("  phi=", np.round(phi0, 6).tolist(), flush=True)

    # Also test tightening lam_min to 5e-5 and 1e-4 on k9_init_7
    cont_variants = [("lam1e-5", mu, phi0, w0, P0)]
    for lmin in (5e-5, 1e-4):
        sols_l, dtl = solve_unrestricted_k(9, [(phi0, w0, P0, f"k9_l{lmin}")], time_budget=15.0, lam_min=lmin)
        if sols_l:
            mul, _, phil, wl, Pl, eql, dminl, linterl, _ = sols_l[0]
            print(f"[tight lam_min={lmin:.0e} ({dtl:.1f}s)] mu_cont={mul:.6f} eq={eql:.2e} D_min={dminl:.5f} lam_inter={linterl:.2e}", flush=True)
            cont_variants.append((f"lam{lmin:.0e}", mul, phil, wl, Pl))

    print("\n=== Step 2: Equilibrium & Cluster-Regularization Polish at N=3990 and N=3987 ===", flush=True)
    for vtag, muc, phic, wc, Pc in cont_variants:
        for N in (3990, 3987):
            sizes = round_sizes_hamilton(wc, N)
            phi_N, P_N = polish_for_sizes_fast(phic, sizes, Pc, lam_min=1e-5, w_orig=wc)
            w_act = sizes / float(N)
            mu_act_c, eq_act, d_act, lam_act, _ = eval_continuous(phi_N, w_act, P_N)
            res = realize_and_lbfgs_newton(sizes, P_N, phi_N, lbfgs_maxiter=250, max_newton=12, tol_inf=1e-12)
            print(
                f"[{vtag} | N={res['n']} | {res['elapsed']:.1f}s]\n"
                f"  cont_for_sizes: mu={mu_act_c:.6f} eq={eq_act:.2e} D_min={d_act:.5f} lam_inter={lam_act:.2e}\n"
                f"  realized      : delta={res['delta']} Delta={res['delta_max']} mu={res['mu']:.6f} ({res['delta']}/{res['n']-1}) "
                f"above_11/16={res['mu'] > 0.6875}\n"
                f"  polish        : g_init={res['g_init']:.2e} -> g_lbfgs={res['g_lbfgs']:.2e} -> g_inf={res['g_inf']:.2e} "
                f"(g_2={res['g_2']:.2e}, n_fac={res['n_fac']})\n"
                f"  stability     : PD(H-1e-4I)={res['pd_1e4']} lam0={res['lam0']:.3e} 16gDelta<lam0^2={res['ineq_ok']} sep={res['sep']:.3f}",
                flush=True,
            )

    print(f"\nTotal runtime: {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
