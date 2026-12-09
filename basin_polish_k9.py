#!/usr/bin/env python3
"""Targeted basin-preserving polish for unr_k9_init_7 on N=3990 and N=3987.

1. Bypasses the max|w_act - w_orig| < 5e-3 skip in polish_for_sizes_fast
   (by passing w_orig=None) so cluster-level equilibrium is tightened first.
2. Replaces unconstrained L-BFGS-B with trust-region / Levenberg-Marquardt
   step-capped damped Newton (||step||_inf <= 0.02), rejecting/backtracking any
   step that collapses separation (requires sep > 2.5).
3. Logs delta, Delta, mu, sep, ||grad||_inf, PD(H-1e-4I), lam0, and
   16gDelta < lam0^2 before vs. after polishing.
4. Saves any non-synchronous (sep > 2.5) candidate with mu >= 0.6875 to
   k9_basin_candidates/ without touching submission/ or prior backups.
"""
import math
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError

from exp_split4_push import build_starts_k8, build_starts_k9_10, solve_unrestricted_k
from proto_p17 import circ_dist, eval_continuous
from push_p17 import polish_for_sizes_fast, round_sizes_hamilton

WORK = Path.home() / "openphysics-submissions" / "p17-work"
OUT_DIR = WORK / "k9_basin_candidates"


def build_balanced_graph(sizes, P_mat, phi_c):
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

    theta = (theta - theta[0]) % (2.0 * math.pi)
    theta = np.where(theta > math.pi, theta - 2.0 * math.pi, theta)
    theta[0] = 0.0
    return adj, theta


def eval_stability(A_f, theta, delta_max):
    n = A_f.shape[0]
    m = n - 1
    c_th = np.cos(theta)
    s_th = np.sin(theta)
    grad = c_th * (A_f @ s_th) - s_th * (A_f @ c_th)
    g_inf = float(np.max(np.abs(grad[1:])))
    g_2 = float(np.linalg.norm(grad[1:]))
    sep = max(circ_dist(float(t), float(theta[0])) for t in theta)

    W = A_f * (np.outer(c_th, c_th) + np.outer(s_th, s_th))
    H = -W
    H[np.diag_indices_from(H)] = W.sum(axis=1)
    H_red = H[1:, 1:]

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
    return {
        "g_inf": g_inf,
        "g_2": g_2,
        "sep": sep,
        "lam0": lam0,
        "pd_1e4": pd_1e4,
        "ineq_ok": ineq_ok,
    }


def basin_preserving_newton(adj, theta_init, max_iters=40, step_cap=0.02, sep_min=2.5, tol_inf=1e-12):
    """Trust-region / LM step-capped damped Newton preserving sep > sep_min."""
    n = adj.shape[0]
    A_f = adj.astype(np.float64)
    degs = adj.sum(axis=1)
    delta = int(degs.min())
    delta_max = int(degs.max())
    n_edges = int(degs.sum() // 2)

    def grad_fn(th):
        c_th = np.cos(th)
        s_th = np.sin(th)
        return c_th * (A_f @ s_th) - s_th * (A_f @ c_th)

    def energy_fn(th):
        c_th = np.cos(th)
        s_th = np.sin(th)
        return float(n_edges) - 0.5 * float(np.dot(c_th, A_f @ c_th) + np.dot(s_th, A_f @ s_th))

    def hess_red_fn(th):
        c_th = np.cos(th)
        s_th = np.sin(th)
        W = A_f * (np.outer(c_th, c_th) + np.outer(s_th, s_th))
        H = -W
        H[np.diag_indices_from(H)] = W.sum(axis=1)
        return H[1:, 1:]

    theta = theta_init.copy()
    before = eval_stability(A_f, theta, delta_max)

    n_fac = 0
    n_lm = 0
    n_rej_sep = 0
    for it in range(max_iters):
        grad = grad_fn(theta)
        g_inf = float(np.max(np.abs(grad[1:])))
        g_2 = float(np.linalg.norm(grad[1:]))
        if g_inf < tol_inf:
            break

        H_red = hess_red_fn(theta)
        # Try pure Newton first; fall back to LM damping if indefinite or step > step_cap
        step = None
        for reg in (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
            try:
                H_try = H_red if reg == 0.0 else (H_red + reg * np.eye(n - 1))
                L = cho_factor(H_try, lower=True, check_finite=False)
                n_fac += 1
                s_try = cho_solve(L, grad[1:], check_finite=False)
                if reg > 0.0:
                    n_lm += 1
                step = s_try
                break
            except LinAlgError:
                continue

        if step is None:
            break

        # Cap step in L_inf norm to step_cap (0.02 rad)
        s_inf = float(np.max(np.abs(step)))
        if s_inf > step_cap:
            step = step * (step_cap / s_inf)

        v_cur = energy_fn(theta)
        accepted = False
        alpha = 1.0
        while alpha >= 1e-4:
            cand = theta.copy()
            cand[1:] += alpha * step
            sep_cand = max(circ_dist(float(t), float(cand[0])) for t in cand)
            if sep_cand <= sep_min:
                n_rej_sep += 1
                alpha *= 0.5
                continue
            cand_g = grad_fn(cand)
            cand_ginf = float(np.max(np.abs(cand_g[1:])))
            cand_g2 = float(np.linalg.norm(cand_g[1:]))
            cand_v = energy_fn(cand)
            # Accept if gradient norm or energy strictly improves while preserving basin
            if (cand_ginf < g_inf or cand_g2 < g_2 or cand_v < v_cur):
                theta = cand
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            break

    after = eval_stability(A_f, theta, delta_max)
    return {
        "n": n,
        "delta": delta,
        "delta_max": delta_max,
        "mu": delta / (n - 1.0),
        "before": before,
        "after": after,
        "n_fac": n_fac,
        "n_lm": n_lm,
        "n_rej_sep": n_rej_sep,
        "theta": theta,
    }


def save_candidate(adj, theta, tag, res):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n = res["n"]
    delta = res["delta"]
    stem = f"{tag}_N{n}_d{delta}"
    npz_path = OUT_DIR / f"{stem}.npz"
    np.savez_compressed(npz_path, adj=adj, theta=theta, mu=res["mu"], delta=delta, delta_max=res["delta_max"])
    return npz_path


def main():
    t_all = time.time()
    rng = np.random.default_rng(20261209)
    _ = build_starts_k8(rng)
    starts_k9 = build_starts_k9_10(9, rng)
    init7 = [s for s in starts_k9 if s[3] == "k9_init_7"]

    print("=== Step 1: Reconstruct unr_k9_init_7 ===", flush=True)
    sols, dt = solve_unrestricted_k(9, init7, time_budget=15.0, lam_min=1e-5)
    if not sols:
        print("Failed to reconstruct unr_k9_init_7", flush=True)
        return
    mu0, _, phi0, w0, P0, eq0, dmin0, linter0, sep0 = sols[0]
    print(f"[unr_k9_init_7 ({dt:.1f}s)] mu_cont={mu0:.6f} eq={eq0:.2e} D_min={dmin0:.5f} lam_inter={linter0:.2e} sep={sep0:.3f}", flush=True)

    print("\n=== Step 2: Cluster-Level Polish (w_orig=None) + Basin-Preserving Newton (N=3990, N=3987) ===", flush=True)
    for N in (3990, 3987):
        sizes = round_sizes_hamilton(w0, N)
        w_act = sizes / float(N)
        mu_pre, eq_pre, d_pre, lam_pre, _ = eval_continuous(phi0, w_act, P0)

        t_c = time.time()
        # Bypass max|w_act - w_orig| < 5e-3 skip by passing w_orig=None
        phi_N, P_N = polish_for_sizes_fast(phi0, sizes, P0, lam_min=1e-5, w_orig=None)
        dt_c = time.time() - t_c
        mu_post, eq_post, d_post, lam_post, _ = eval_continuous(phi_N, w_act, P_N)

        print(
            f"\n[N={N}] cluster polish ({dt_c:.1f}s):\n"
            f"  before: mu_cont={mu_pre:.6f} eq={eq_pre:.2e} D_min={d_pre:.5f} lam_inter={lam_pre:.2e}\n"
            f"  after : mu_cont={mu_post:.6f} eq={eq_post:.2e} D_min={d_post:.5f} lam_inter={lam_post:.2e}",
            flush=True,
        )

        t_n = time.time()
        adj, theta0 = build_balanced_graph(sizes, P_N, phi_N)
        res = basin_preserving_newton(adj, theta0, max_iters=40, step_cap=0.02, sep_min=2.5, tol_inf=1e-12)
        dt_n = time.time() - t_n
        b, a = res["before"], res["after"]
        print(
            f"  realized N={res['n']} ({dt_n:.1f}s, n_fac={res['n_fac']}, n_lm={res['n_lm']}, sep_rej={res['n_rej_sep']}): "
            f"delta={res['delta']} Delta={res['delta_max']} mu={res['mu']:.6f} ({res['delta']}/{res['n']-1}) above_11/16={res['mu'] >= 0.6875}\n"
            f"  before polish: ||grad||_inf={b['g_inf']:.2e} sep={b['sep']:.3f} PD(H-1e-4I)={b['pd_1e4']} lam0={b['lam0']:.3e} 16gDelta<lam0^2={b['ineq_ok']}\n"
            f"  after  polish: ||grad||_inf={a['g_inf']:.2e} sep={a['sep']:.3f} PD(H-1e-4I)={a['pd_1e4']} lam0={a['lam0']:.3e} 16gDelta<lam0^2={a['ineq_ok']}",
            flush=True,
        )
        if a["sep"] > 2.5 and res["mu"] >= 0.6875:
            saved_path = save_candidate(adj, res["theta"], "unr_k9_init_7", res)
            print(f"  saved candidate -> {saved_path}", flush=True)

    print(f"\nTotal runtime: {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
