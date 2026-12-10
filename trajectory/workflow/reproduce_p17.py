#!/usr/bin/env python3
"""Self-contained deterministic reproduction script for Problem 17 (kuramoto-dense-graphs).

Reproduces the submitted n=3999, delta=2752 (mu = 2752/3998 = 0.6883442) Kuramoto graph and
equilibrium phases from the continuum k=8 checkpoint `checkpoints/cont_k8_mu0.689052.json`
with zero external data inputs.

Pipeline:
  1. Hamilton apportionment of cluster sizes sizes = round_sizes_hamilton(w0, N=3999).
  2. Analytic-Jacobian SLSQP polish for exact w_act = sizes / 3999 with lam_min = 6.5e-5, maxiter = 120.
  3. Integer edge-count search on P_act (mu_floor = 0.6876, max_steps = 30, delta in {+-1, +-2, +-5}).
  4. Randomized degree-balanced Havel-Hakimi expander realization (seed = 42).
  5. Step-capped chord-Newton refinement (max_iters = 20, tol_inf = 1e-12) and Cholesky stability check.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.optimize import minimize


def round_sizes_hamilton(w, N):
    raw = w * N
    sizes = np.floor(raw).astype(int)
    rem = int(N - sizes.sum())
    if rem > 0:
        frac = raw - sizes
        idx = np.argsort(-frac)[:rem]
        sizes[idx] += 1
    return sizes


def eval_cont(phi, w, P):
    diff = phi[None, :] - phi[:, None]
    eq = (P * np.sin(diff)) @ w
    W = P * np.cos(diff)
    D = W @ w
    sw = np.sqrt(w)
    H_sym = np.diag(D) - (sw[:, None] * W * sw[None, :])
    H_proj = H_sym + 10.0 * np.outer(sw, sw)
    lam_inter = float(np.linalg.eigvalsh(H_proj)[0])
    mu = float(np.min(P @ w))
    return mu, float(np.max(np.abs(eq))), float(np.min(D)), lam_inter


def newton_phi(phi_init, w, P_act, max_iters=20):
    phi = phi_init.copy()
    for _ in range(max_iters):
        diff = phi[None, :] - phi[:, None]
        S = np.sin(diff)
        C = np.cos(diff)
        eq = (P_act * S) @ w
        if np.max(np.abs(eq[1:])) < 1e-13:
            break
        D = (P_act * C) @ w
        J = P_act * C * w[None, :]
        np.fill_diagonal(J, -(D - np.diag(P_act) * w))
        try:
            step = np.linalg.solve(J[1:, 1:], -eq[1:])
        except np.linalg.LinAlgError:
            break
        sinf = np.max(np.abs(step))
        if sinf > 0.05:
            step *= 0.05 / sinf
        phi[1:] += step
    return phi


def polish_for_w_act(phi_init, w_act, P_init, lam_min=6.5e-5, maxiter=120):
    k = len(w_act)
    pair_idx = [(a, b) for a in range(k) for b in range(a + 1, k)]
    iu = np.array([a for a, _ in pair_idx], dtype=int)
    ju = np.array([b for _, b in pair_idx], dtype=int)
    n_pf = len(pair_idx)
    n_x = 1 + (k - 1) + n_pf

    def unpack(x):
        mu_epi = x[0]
        phi = np.concatenate(([0.0], x[1:k]))
        p_vec = x[k:]
        P = np.eye(k)
        P[iu, ju] = p_vec
        P[ju, iu] = p_vec
        return mu_epi, phi, P

    cache = {}

    def evaluate(x):
        key = x.tobytes()
        if key in cache:
            return cache[key]
        if len(cache) > 8:
            cache.clear()
        mu_epi, phi, P = unpack(x)
        diff = phi[None, :] - phi[:, None]
        S = np.sin(diff)
        C = np.cos(diff)
        PS = P * S
        PC = P * C
        eq_all = PS @ w_act
        degs = P @ w_act
        D = PC @ w_act
        sw = np.sqrt(w_act)
        H_sym = np.diag(D) - (sw[:, None] * PC * sw[None, :])
        H_proj = H_sym + 10.0 * np.outer(sw, sw)
        evals, evecs = np.linalg.eigh(H_proj)
        lam_inter = float(evals[0])
        v = evecs[:, 0]

        J_eq_phi = PC * w_act[None, :]
        np.fill_diagonal(J_eq_phi, -(D - w_act))
        J_eq_p = np.zeros((k, n_pf))
        J_eq_p[iu, np.arange(n_pf)] = w_act[ju] * S[iu, ju]
        J_eq_p[ju, np.arange(n_pf)] = -w_act[iu] * S[iu, ju]

        J_deg_p = np.zeros((k, n_pf))
        J_deg_p[iu, np.arange(n_pf)] = w_act[ju]
        J_deg_p[ju, np.arange(n_pf)] = w_act[iu]

        J_D_phi = -PS * w_act[None, :]
        np.fill_diagonal(J_D_phi, eq_all)
        J_D_p = np.zeros((k, n_pf))
        J_D_p[iu, np.arange(n_pf)] = w_act[ju] * C[iu, ju]
        J_D_p[ju, np.arange(n_pf)] = w_act[iu] * C[iu, ju]

        u_vec = v / sw
        Q = (u_vec[:, None] - u_vec[None, :]) ** 2
        J_lam_phi = np.sum((w_act[:, None] * w_act[None, :] * PS) * Q, axis=1)
        J_lam_p = w_act[iu] * w_act[ju] * C[iu, ju] * Q[iu, ju]

        res_dict = dict(
            mu_epi=mu_epi, phi=phi, P=P, eq_all=eq_all, degs=degs, D=D, lam_inter=lam_inter,
            J_eq_phi=J_eq_phi, J_eq_p=J_eq_p, J_deg_p=J_deg_p,
            J_D_phi=J_D_phi, J_D_p=J_D_p, J_lam_phi=J_lam_phi, J_lam_p=J_lam_p,
        )
        cache[key] = res_dict
        return res_dict

    def obj_jac(x):
        g = np.zeros(n_x)
        g[0] = -1.0
        return g

    def eq_con(x):
        return evaluate(x)["eq_all"][1:]

    def eq_jac(x):
        c = evaluate(x)
        J = np.zeros((k - 1, n_x))
        J[:, 1:k] = c["J_eq_phi"][1:, 1:]
        J[:, k:] = c["J_eq_p"][1:, :]
        return J

    def ineq_con(x):
        c = evaluate(x)
        sep = np.sum(w_act * (1.0 - np.cos(c["phi"]))) - 0.05
        return np.concatenate((c["degs"] - c["mu_epi"], c["D"] - lam_min, [c["lam_inter"] - lam_min, sep]))

    def ineq_jac(x):
        c = evaluate(x)
        J_deg = np.zeros((k, n_x))
        J_deg[:, 0] = -1.0
        J_deg[:, k:] = c["J_deg_p"]
        J_D = np.zeros((k, n_x))
        J_D[:, 1:k] = c["J_D_phi"][:, 1:]
        J_D[:, k:] = c["J_D_p"]
        J_lam = np.zeros((1, n_x))
        J_lam[0, 1:k] = c["J_lam_phi"][1:]
        J_lam[0, k:] = c["J_lam_p"]
        J_sep = np.zeros((1, n_x))
        J_sep[0, 1:k] = np.sin(c["phi"][1:]) * w_act[1:]
        return np.vstack((J_deg, J_D, J_lam, J_sep))

    phi_s = (phi_init - phi_init[0]) % (2.0 * math.pi)
    phi_s = np.where(phi_s > math.pi, phi_s - 2.0 * math.pi, phi_s)
    p0 = np.array([P_init[a, b] for a, b in pair_idx])
    x0 = np.concatenate(([float(np.min(P_init @ w_act))], phi_s[1:], p0))
    bounds = [(0.4, 0.85)] + [(-math.pi, math.pi)] * (k - 1) + [(0.0, 1.0)] * n_pf

    res = minimize(
        lambda x: -x[0], x0, jac=obj_jac, method="SLSQP", bounds=bounds,
        constraints=[{"type": "eq", "fun": eq_con, "jac": eq_jac}, {"type": "ineq", "fun": ineq_con, "jac": ineq_jac}],
        options={"maxiter": maxiter, "ftol": 1e-12},
    )
    _, phi_out, P_out = unpack(res.x)
    return phi_out, P_out


def search_P_act(phi_w, sizes, P_w, mu_floor=0.6876, max_steps=30):
    K = len(sizes)
    N = int(np.sum(sizes))
    w_act = sizes / float(N)
    E = np.zeros((K, K), dtype=int)
    frac_pairs = []
    for a in range(K):
        na = int(sizes[a])
        E[a, a] = min(na - 1, int(round(P_w[a, a] * (na - 1))))
        for b in range(a + 1, K):
            nb = int(sizes[b])
            p = float(np.clip(P_w[a, b], 0.0, 1.0))
            E[a, b] = E[b, a] = int(round(p * na * nb))
            if 0.001 < p < 0.999:
                frac_pairs.append((a, b))

    def eval_E(E_mat):
        P_act = np.eye(K)
        for a in range(K):
            na = int(sizes[a])
            P_act[a, a] = E_mat[a, a] / max(1, na - 1)
            for b in range(a + 1, K):
                nb = int(sizes[b])
                P_act[a, b] = P_act[b, a] = E_mat[a, b] / float(na * nb)
        phi_n = newton_phi(phi_w, w_act, P_act)
        mu_n, eq_n, d_n, lam_n = eval_cont(phi_n, w_act, P_act)
        return mu_n, eq_n, d_n, lam_n, phi_n, P_act

    cur_mu, cur_eq, cur_d, cur_lam, cur_phi, cur_P = eval_E(E)
    for _ in range(max_steps):
        best = None
        for a, b in frac_pairs:
            na, nb = int(sizes[a]), int(sizes[b])
            for delta in (-1, 1, -2, 2, -5, 5):
                if 0 <= E[a, b] + delta <= na * nb:
                    E_try = E.copy()
                    E_try[a, b] = E_try[b, a] = E[a, b] + delta
                    mu_t, eq_t, d_t, lam_t, phi_t, P_t = eval_E(E_try)
                    if eq_t < 1e-10 and mu_t >= mu_floor and lam_t > cur_lam:
                        if best is None or lam_t > best[0]:
                            best = (lam_t, mu_t, eq_t, d_t, phi_t, P_t, E_try)
        if best is None:
            break
        cur_lam, cur_mu, cur_eq, cur_d, cur_phi, cur_P, E = best
        if cur_lam > 4e-5:
            break
    return cur_mu, cur_eq, cur_d, cur_lam, cur_phi, cur_P


def build_expander_balanced_graph(sizes, P_mat, phi_c, rng):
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
                noise_a = rng.random(na) * 0.1
                order_a = np.argsort(cur_deg[offsets[a] : offsets[a + 1]] + noise_a)
                deg_u = np.full(na, total_e // na, dtype=int)
                deg_u[order_a[: total_e % na]] += 1

                noise_b = rng.random(nb) * 0.1
                order_b = np.argsort(cur_deg[offsets[b] : offsets[b + 1]] + noise_b)
                rem_v = np.full(nb, total_e // nb, dtype=int)
                rem_v[order_b[: total_e % nb]] += 1

                B = np.zeros((na, nb), dtype=np.uint8)
                for u in rng.permutation(na):
                    k_u = int(deg_u[u])
                    if k_u > 0:
                        score = rem_v + rng.random(nb) * 0.5
                        chosen = np.argpartition(-score, k_u - 1)[:k_u]
                        B[u, chosen] = 1
                        rem_v[chosen] -= 1
                assert np.all(rem_v == 0)
                adj[offsets[a] : offsets[a + 1], offsets[b] : offsets[b + 1]] = B
                adj[offsets[b] : offsets[b + 1], offsets[a] : offsets[a + 1]] = B.T
                cur_deg[offsets[a] : offsets[a + 1]] += deg_u
                cur_deg[offsets[b] : offsets[b + 1]] += B.sum(axis=0).astype(int)

    theta = (theta - theta[0]) % (2.0 * math.pi)
    theta = np.where(theta > math.pi, theta - 2.0 * math.pi, theta)
    theta[0] = 0.0
    return adj, theta


def chord_newton_and_verify(adj, theta0, max_iters=20, tol_inf=1e-12):
    n = adj.shape[0]
    m = n - 1
    A_f = adj.astype(np.float64)
    degs = adj.sum(axis=1)
    delta = int(degs.min())
    delta_max = int(degs.max())
    theta = theta0.copy()

    def grad_fn(th):
        c, s = np.cos(th), np.sin(th)
        return c * (A_f @ s) - s * (A_f @ c)

    def hess_red_fn(th):
        c, s = np.cos(th), np.sin(th)
        W = A_f * (np.outer(c, c) + np.outer(s, s))
        H = -W
        H[np.diag_indices_from(H)] = W.sum(axis=1)
        return H[1:, 1:]

    c_fac = None
    n_fac = 0
    prev_ginf = float("inf")
    need_fac = True
    for it in range(max_iters):
        g = grad_fn(theta)
        ginf = float(np.max(np.abs(g[1:])))
        g2 = float(np.linalg.norm(g[1:]))
        if ginf < tol_inf:
            break
        if c_fac is None or need_fac or (ginf > 0.25 * prev_ginf and n_fac < 6 and ginf > 1e-11):
            H_red = hess_red_fn(theta)
            c_fac = None
            for reg in (0.0, 1e-3, 1e-2, 1e-1, 1.0):
                try:
                    H_try = H_red if reg == 0.0 else (H_red + reg * np.eye(m))
                    c_fac = cho_factor(H_try, lower=True, check_finite=False)
                    n_fac += 1
                    need_fac = False
                    break
                except LinAlgError:
                    continue
            if c_fac is None:
                return None
        step = cho_solve(c_fac, g[1:], check_finite=False)
        sinf = float(np.max(np.abs(step)))
        if sinf > 0.05:
            step = step * (0.05 / sinf)
        alpha = 1.0
        accepted = False
        while alpha >= 1e-3:
            cand = theta.copy()
            cand[1:] += alpha * step
            cg = grad_fn(cand)[1:]
            if float(np.linalg.norm(cg)) < g2:
                theta = cand
                prev_ginf = ginf
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            if not need_fac and n_fac < 5:
                need_fac = True
                continue
            break

    g = grad_fn(theta)
    g_inf = float(np.max(np.abs(g[1:])))
    g_2 = float(np.linalg.norm(g[1:]))
    H_red = hess_red_fn(theta)
    L_final = cho_factor(H_red, lower=True, check_finite=False)
    rng = np.random.default_rng(12345)
    v = rng.uniform(-1.0, 1.0, m)
    lam_est = None
    for it in range(25):
        v = v / np.linalg.norm(v)
        y = cho_solve(L_final, v, check_finite=False)
        new = 1.0 / float(np.linalg.norm(y))
        v = y
        if it >= 6 and lam_est is not None and abs(new - lam_est) <= 1e-4 * new:
            lam_est = new
            break
        lam_est = new
    return {
        "n": n, "delta": delta, "delta_max": delta_max, "mu": delta / (n - 1.0),
        "g_inf": g_inf, "g_2": g_2, "lam0": lam_est, "theta": theta,
    }


def write_graph_and_theta(out_dir: Path, n: int, adj: np.ndarray, theta: np.ndarray):
    out_dir.mkdir(parents=True, exist_ok=True)
    iu, ju = np.triu_indices(n, k=1)
    non_mask = adj[iu, ju] == 0
    with open(out_dir / "graph.txt", "w") as f:
        f.write(f"n {n}\nnonedges\n")
        for u, v in zip(iu[non_mask], ju[non_mask]):
            f.write(f"{int(u)} {int(v)}\n")
    with open(out_dir / "theta.txt", "w") as f:
        for t in theta:
            f.write(f"{float(t):.17g}\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/cont_k8_mu0.689052.json")
    ap.add_argument("--n", type=int, default=3999)
    ap.add_argument("--lmin", type=float, default=6.5e-5)
    ap.add_argument("--mu-floor", type=float, default=0.6876)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="/tmp/p17_repro")
    ap.add_argument("--compare-submission", default="submission")
    args = ap.parse_args()

    t0 = time.time()
    with open(args.checkpoint) as f:
        d8 = json.load(f)
    phi0, w0, P0 = np.array(d8["phi"]), np.array(d8["w"]), np.array(d8["P"])
    sizes = round_sizes_hamilton(w0, args.n)
    w_act = sizes / float(args.n)
    phi_w, P_w = polish_for_w_act(phi0, w_act, P0, lam_min=args.lmin, maxiter=120)
    mu_n, eq_n, _, lam_n, phi_n, P_act = search_P_act(phi_w, sizes, P_w, mu_floor=args.mu_floor, max_steps=30)
    print(f"Continuum polish + integer P_act search: mu_cont={mu_n:.6f} eq={eq_n:.2e} lam={lam_n:.2e}")

    adj, theta0 = build_expander_balanced_graph(sizes, P_act, phi_n, np.random.default_rng(args.seed))
    res = chord_newton_and_verify(adj, theta0, max_iters=20, tol_inf=1e-12)
    print(f"Realized N={res['n']} delta={res['delta']} Delta={res['delta_max']} mu={res['mu']:.7f} "
          f"g_inf={res['g_inf']:.2e} lam0={res['lam0']:.3e} ({time.time()-t0:.1f}s)")

    out_dir = Path(args.out_dir)
    write_graph_and_theta(out_dir, res["n"], adj, res["theta"])
    print("graph.txt sha256:", sha256_file(out_dir / "graph.txt"))
    print("theta.txt sha256:", sha256_file(out_dir / "theta.txt"))
    if args.compare_submission:
        sub_dir = Path(args.compare_submission)
        print("submission/graph.txt sha256:", sha256_file(sub_dir / "graph.txt"))
        print("submission/theta.txt sha256:", sha256_file(sub_dir / "theta.txt"))


if __name__ == "__main__":
    main()
