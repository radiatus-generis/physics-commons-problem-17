#!/usr/bin/env python3
"""Fast diagnostic around unr_k9_init_7 (N=3990, N=3987) + stage unr_k8_warm_13 (N=3992).

1. Keeps submission/, submission_backup_20261209/, p17.log.bak,
   exp_split4_backup_20261209/, and k9_basin_candidates/ untouched.
2. Tests nearby cluster-size adjustments (sizes[a]+1, sizes[b]-1) and
   (phi, P) perturbations around unr_k9_init_7 for N=3990 and N=3987 with
   strict lam_inter > 0, eq < 1e-6, sep > 2.5, mu >= 0.6875.
   Realizes any passing candidate and checks ||grad||_inf, PD(H-1e-4I), 16gDelta < lam0^2.
3. Exports/stages unr_k8_warm_13 (N=3992, 2743/3991, mu=0.687296, sep=3.142)
   to staged_k8_n3992/{graph.txt,theta.txt} and runs a scaled N<=400 check.py test.
"""
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from basin_polish_k9 import basin_preserving_newton, build_balanced_graph, eval_stability
from exp_split4_push import build_starts_k8, build_starts_k9_10, solve_unrestricted_k
from proto_p17 import eval_continuous, verify_with_check_py
from push_p17 import polish_for_sizes_fast, realize_and_polish_newton, round_sizes_hamilton

WORK = Path.home() / "openphysics-submissions" / "p17-work"
STAGED_DIR = WORK / "staged_k8_n3992"


def write_submission_files(out_dir, n, adj, theta):
    """Write graph.txt (nonedges format for dense graphs) and theta.txt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Use nonedges format since mu ~ 0.687 > 0.5
    iu, ju = np.triu_indices(n, k=1)
    non_mask = adj[iu, ju] == 0
    non_u = iu[non_mask]
    non_v = ju[non_mask]

    graph_path = out_dir / "graph.txt"
    with open(graph_path, "w") as f:
        f.write(f"n {n}\nnonedges\n")
        for u, v in zip(non_u, non_v):
            f.write(f"{int(u)} {int(v)}\n")

    theta_path = out_dir / "theta.txt"
    with open(theta_path, "w") as f:
        for t in theta:
            f.write(f"{float(t):.17g}\n")
    return graph_path, theta_path


def run_k9_diagnostic(rng):
    print("=== Part 1: Fast Diagnostic around unr_k9_init_7 (N=3990, N=3987) ===", flush=True)
    _ = build_starts_k8(rng)
    starts_k9 = build_starts_k9_10(9, rng)
    init7 = [s for s in starts_k9 if s[3] == "k9_init_7"]
    sols, dt = solve_unrestricted_k(9, init7, time_budget=15.0, lam_min=1e-5)
    mu0, _, phi0, w0, P0, eq0, dmin0, linter0, sep0 = sols[0]
    print(f"[base unr_k9_init_7 ({dt:.1f}s)] mu_cont={mu0:.6f} eq={eq0:.2e} lam_inter={linter0:.2e} sep={sep0:.3f}", flush=True)

    best_hits = []
    for N in (3990, 3987):
        t_n = time.time()
        base_sizes = round_sizes_hamilton(w0, N)
        cand_sizes = [("base", base_sizes)]
        # Generate nearby +1/-1 cluster weight adjustments
        for a in range(9):
            for b in range(9):
                if a != b and base_sizes[b] > 20:
                    s_adj = base_sizes.copy()
                    s_adj[a] += 1
                    s_adj[b] -= 1
                    cand_sizes.append((f"+{a}-{b}", s_adj))

        n_tested = 0
        n_pos = 0
        best_for_N = None
        for s_tag, sizes in cand_sizes:
            w_act = sizes / float(N)
            for lmin in (1e-5, 2e-5):
                # Base + 1 small perturbation for non-base sizes
                n_perts = 2 if s_tag == "base" else 1
                for p_i in range(n_perts):
                    phi_in = phi0 if p_i == 0 else phi0 + rng.normal(0.0, 0.005, 9)
                    phi_in[0] = 0.0
                    P_in = P0 if p_i == 0 else np.clip(P0 + 0.5 * (lambda x: x + x.T)(rng.uniform(-0.01, 0.01, (9, 9))), 0.0, 1.0)
                    np.fill_diagonal(P_in, 1.0)
                    n_tested += 1
                    phi_N, P_N = polish_for_sizes_fast(phi_in, sizes, P_in, lam_min=lmin, w_orig=None)
                    mu_c, eq_c, d_c, lam_c, sep_c = eval_continuous(phi_N, w_act, P_N)
                    if lam_c > 0.0 and eq_c < 1e-6 and sep_c > 2.5 and mu_c >= 0.6875:
                        n_pos += 1
                        if best_for_N is None or mu_c > best_for_N[0]:
                            best_for_N = (mu_c, s_tag, lmin, sizes, phi_N, P_N, eq_c, d_c, lam_c, sep_c)

        dt_n = time.time() - t_n
        print(f"[N={N} | {dt_n:.1f}s | tested={n_tested} | lam_inter>0 & eq<1e-6 & mu>=0.6875: {n_pos}]", flush=True)
        if best_for_N is not None:
            mu_c, s_tag, lmin, sizes, phi_N, P_N, eq_c, d_c, lam_c, sep_c = best_for_N
            print(
                f"  best cont ({s_tag}, lmin={lmin:.0e}): mu_cont={mu_c:.6f} eq={eq_c:.2e} "
                f"D_min={d_c:.5f} lam_inter={lam_c:.2e} sep={sep_c:.3f}",
                flush=True,
            )
            adj, theta0 = build_balanced_graph(sizes, P_N, phi_N)
            res = basin_preserving_newton(adj, theta0, max_iters=15, step_cap=0.02, sep_min=2.5, tol_inf=1e-12)
            a = res["after"]
            print(
                f"  realized ({res['n_fac']} fac): delta={res['delta']} Delta={res['delta_max']} "
                f"mu={res['mu']:.6f} ({res['delta']}/{res['n']-1}) ||grad||_inf={a['g_inf']:.2e} "
                f"sep={a['sep']:.3f} PD(H-1e-4I)={a['pd_1e4']} lam0={a['lam0']:.3e} 16gDelta<lam0^2={a['ineq_ok']}",
                flush=True,
            )
            best_hits.append((N, best_for_N, res))
    return best_hits


def stage_k8_n3992():
    print("\n=== Part 2: Stage unr_k8_warm_13 (N=3992, 2743/3991, mu=0.687296) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(20261209)
    starts_k8 = build_starts_k8(rng)
    init13 = [s for s in starts_k8 if s[3] == "k8_warm_13"]
    sols_k8, dt8 = solve_unrestricted_k(8, init13, time_budget=15.0, lam_min=1e-5)
    mu_c, _, phi_c, w_c, P_c, eq_c, d_c, linter_c, sep_c = sols_k8[0]
    print(f"[reconstructed k8_warm_13 ({dt8:.1f}s)] mu_cont={mu_c:.6f} eq={eq_c:.2e} lam_inter={linter_c:.2e} sep={sep_c:.3f}", flush=True)

    # Realize N=3992 and polish with realize_and_polish_newton (exact same path as exp_split4_push.py)
    sizes = round_sizes_hamilton(w_c, 3992)
    phi_N, P_N = polish_for_sizes_fast(phi_c, sizes, P_c, lam_min=1e-5, w_orig=w_c)
    res_3992 = realize_and_polish_newton(sizes, P_N, phi_N, max_newton=30, tol_inf=1e-12)
    mu_int = res_3992["delta"] / (res_3992["n"] - 1.0)
    print(
        f"[N={res_3992['n']}] delta={res_3992['delta']} Delta={res_3992['delta_max']} "
        f"mu={mu_int:.6f} ({res_3992['delta']}/{res_3992['n']-1}) ||grad||_inf={res_3992['g_inf']:.2e} "
        f"PD(H-1e-4I)={res_3992['pd_1e4']} lam0={res_3992['lam0']:.3e} "
        f"16gDelta<lam0^2={res_3992['ineq_ok']} sep={res_3992['sep']:.3f}",
        flush=True,
    )

    g_path, t_path = write_submission_files(STAGED_DIR, res_3992["n"], res_3992["adj"], res_3992["theta"])
    print(f"Staged files -> {g_path} ({g_path.stat().st_size} bytes), {t_path} ({t_path.stat().st_size} bytes)", flush=True)

    # Quick scaled N<=400 sanity check via check.py
    sizes_400 = round_sizes_hamilton(w_c, 400)
    phi_400, P_400 = polish_for_sizes_fast(phi_c, sizes_400, P_c, lam_min=1e-3, w_orig=w_c)
    res_400 = realize_and_polish_newton(sizes_400, P_400, phi_400, max_newton=30, tol_inf=1e-12)
    chk_400 = verify_with_check_py(res_400["n"], res_400["adj"], res_400["theta"])
    print(
        f"[N<=400 check.py sanity] n={res_400['n']} delta={res_400['delta']} "
        f"mu={res_400['delta']/(res_400['n']-1):.6f} | valid={chk_400.get('valid')} "
        f"ms={chk_400.get('milestone')} score={chk_400.get('score')}",
        flush=True,
    )
    print(f"Part 2 elapsed: {time.time() - t0:.1f}s", flush=True)


def main():
    t_all = time.time()
    rng = np.random.default_rng(20261209)
    run_k9_diagnostic(rng)
    stage_k8_n3992()
    print(f"\nTotal runtime: {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
