#!/usr/bin/env python3
"""Prototype k-cluster Kuramoto blowup solver with analytic Jacobians and N<=400 check.py verifier."""
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.optimize import minimize

WORK = Path.home() / "openphysics-submissions" / "p17-work"
CHECK = WORK / "task_pkg" / "tasks" / "kuramoto-dense-graphs" / "tests" / "check.py"


def circ_dist(a, b):
    d = abs(a - b) % (2.0 * math.pi)
    return min(d, 2.0 * math.pi - d)


def eval_continuous(phi, w, P):
    """Return (mu, max_eq, d_intra_min, lam_inter, max_sep)."""
    diff = phi[None, :] - phi[:, None]
    eq = (P * np.sin(diff)) @ w
    W = P * np.cos(diff)
    D = W @ w
    sw = np.sqrt(np.maximum(w, 1e-15))
    H_sym = np.diag(D) - (sw[:, None] * W * sw[None, :])
    H_proj = H_sym + 10.0 * np.outer(sw, sw)
    lam_inter = float(np.linalg.eigvalsh(H_proj)[0])
    d_intra = float(np.min(D))
    mu = float(np.min(P @ w))
    max_sep = max(circ_dist(float(a), float(phi[0])) for a in phi)
    return mu, float(np.max(np.abs(eq))), d_intra, lam_inter, max_sep


def build_unpack_matrix(k, mode):
    """Build linear map x -> (phi, w, P_upper) for modes:
    'sym_A' (even k, no fixed pts), 'sym_B' (even k, 0 and pi fixed),
    'sym_odd' (odd k, 0 fixed), 'unr' (unrestricted, phi_0=0).
    x = [mu_epi, theta_params..., w_params..., p_params...].
    """
    pair_idx = [(a, b) for a in range(k) for b in range(a + 1, k)]
    n_p_full = len(pair_idx)

    if mode == "unr":
        n_ang = k - 1
        n_w = k
        n_p = n_p_full
        n_x = 1 + n_ang + n_w + n_p
        M_phi = np.zeros((k, n_x))
        M_w = np.zeros((k, n_x))
        M_p = np.zeros((n_p_full, n_x))
        for i in range(n_ang):
            M_phi[i + 1, 1 + i] = 1.0
        for i in range(n_w):
            M_w[i, 1 + n_ang + i] = 1.0
        for i in range(n_p):
            M_p[i, 1 + n_ang + n_w + i] = 1.0
        bounds = [(0.5, 0.85)] + [(-np.pi, np.pi)] * n_ang + [(0.015, 0.5)] * n_w + [(0.0, 1.0)] * n_p
        return M_phi, M_w, M_p, bounds, pair_idx, list(range(k))

    if mode == "sym_A":
        assert k % 2 == 0
        m = k // 2
        refl = lambda a: k - 1 - a
        n_ang = m
        n_w = m
        ang_bounds = [(0.04, np.pi - 0.04)] * m
        uniq_clusters = list(range(m))
    elif mode == "sym_B":
        assert k % 2 == 0
        m = (k - 2) // 2
        refl = lambda a: 0 if a == 0 else (m + 1 if a == m + 1 else k - a)
        n_ang = m
        n_w = m + 2
        ang_bounds = [(0.08, np.pi - 0.08)] * m
        uniq_clusters = list(range(m + 2))
    elif mode == "sym_odd":
        assert k % 2 == 1
        m = (k - 1) // 2
        refl = lambda a: 0 if a == 0 else k - a
        n_ang = m
        n_w = m + 1
        ang_bounds = [(0.08, np.pi - 0.08)] * m
        uniq_clusters = list(range(m + 1))
    else:
        raise ValueError(mode)

    p_map = {}
    p_groups = []
    for full_i, (a, b) in enumerate(pair_idx):
        ra, rb = refl(a), refl(b)
        key = min((min(a, b), max(a, b)), (min(ra, rb), max(ra, rb)))
        if key not in p_map:
            p_map[key] = len(p_groups)
            p_groups.append([])
        p_groups[p_map[key]].append(full_i)
    n_p = len(p_groups)
    n_x = 1 + n_ang + n_w + n_p

    M_phi = np.zeros((k, n_x))
    M_w = np.zeros((k, n_x))
    M_p = np.zeros((n_p_full, n_x))

    if mode == "sym_A":
        for i in range(m):
            M_phi[i, 1 + i] = 1.0
            M_phi[k - 1 - i, 1 + i] = -1.0
            M_w[i, 1 + n_ang + i] = 1.0
            M_w[k - 1 - i, 1 + n_ang + i] = 1.0
    elif mode == "sym_B":
        # phi = [0, a_1..a_m, pi, -a_m..-a_1]; constant pi handled in unpack
        for i in range(m):
            M_phi[1 + i, 1 + i] = 1.0
            M_phi[k - 1 - i, 1 + i] = -1.0
        M_w[0, 1 + n_ang] = 1.0
        M_w[m + 1, 1 + n_ang + m + 1] = 1.0
        for i in range(m):
            M_w[1 + i, 1 + n_ang + 1 + i] = 1.0
            M_w[k - 1 - i, 1 + n_ang + 1 + i] = 1.0
    elif mode == "sym_odd":
        for i in range(m):
            M_phi[1 + i, 1 + i] = 1.0
            M_phi[k - 1 - i, 1 + i] = -1.0
        M_w[0, 1 + n_ang] = 1.0
        for i in range(m):
            M_w[1 + i, 1 + n_ang + 1 + i] = 1.0
            M_w[k - 1 - i, 1 + n_ang + 1 + i] = 1.0

    for g_i, full_list in enumerate(p_groups):
        for fi in full_list:
            M_p[fi, 1 + n_ang + n_w + g_i] = 1.0

    bounds = [(0.5, 0.85)] + ang_bounds + [(0.015, 0.5)] * n_w + [(0.0, 1.0)] * n_p
    return M_phi, M_w, M_p, bounds, pair_idx, uniq_clusters


def solve_mode(k, mode, n_starts=40, time_budget=10.0, warm_list=None, seed_base=1000):
    t_start = time.time()
    M_phi, M_w, M_p, bounds, pair_idx, uniq_clusters = build_unpack_matrix(k, mode)
    n_x = len(bounds)
    phi_const = np.zeros(k)
    if mode == "sym_B":
        phi_const[k // 2] = np.pi

    iu = np.array([a for a, _ in pair_idx], dtype=int)
    ju = np.array([b for _, b in pair_idx], dtype=int)
    n_pf = len(pair_idx)

    # Which equilibrium equations are nontrivial?
    if mode == "sym_A":
        eq_idx = list(range(k // 2))
    elif mode == "sym_B":
        eq_idx = list(range(1, k // 2))
    elif mode == "sym_odd":
        eq_idx = list(range(1, (k + 1) // 2))
    else:
        eq_idx = list(range(1, k))

    def unpack(x):
        phi = M_phi @ x + phi_const
        w = M_w @ x
        p_vec = M_p @ x
        P = np.eye(k)
        P[iu, ju] = p_vec
        P[ju, iu] = p_vec
        return x[0], phi, w, P

    # Cache last evaluation for fast Jacobian reuse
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

        # Build full Jacobians wrt (phi, w, p_vec)
        # 1) eq_all: (k, k) wrt phi, w, (k, n_pf) wrt p_vec
        J_eq_phi = PC * w[None, :]
        np.fill_diagonal(J_eq_phi, -(D - w))
        J_eq_w = PS
        J_eq_p = np.zeros((k, n_pf))
        J_eq_p[iu, np.arange(n_pf)] = w[ju] * S[iu, ju]
        J_eq_p[ju, np.arange(n_pf)] = -w[iu] * S[iu, ju]

        # 2) degs: wrt w is P, wrt p_vec
        J_deg_w = P
        J_deg_p = np.zeros((k, n_pf))
        J_deg_p[iu, np.arange(n_pf)] = w[ju]
        J_deg_p[ju, np.arange(n_pf)] = w[iu]

        # 3) D: wrt phi, w, p_vec
        J_D_phi = -PS * w[None, :]
        np.fill_diagonal(J_D_phi, eq_all)
        J_D_w = PC
        J_D_p = np.zeros((k, n_pf))
        J_D_p[iu, np.arange(n_pf)] = w[ju] * C[iu, ju]
        J_D_p[ju, np.arange(n_pf)] = w[iu] * C[iu, ju]

        # 4) lam_inter: wrt phi, w, p_vec
        u_vec = v / sw
        Q = (u_vec[:, None] - u_vec[None, :]) ** 2
        J_lam_phi = np.sum((w[:, None] * w[None, :] * PS) * Q, axis=1)
        v_sw = float(np.dot(v, sw))
        J_lam_w = (PC @ (v ** 2)) - (v / sw) * (PC @ (v * sw)) - (v ** 2) * (D / w) + (v ** 2) * (D / w)
        # Careful: D_a includes P_aa=1 term w_a; in H_sym, a=b term cancels, so exclude a=b in J_lam_w:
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
        parts = [
            c["degs"][uniq_clusters] - c["mu_epi"],
            c["D"][uniq_clusters] - 3e-4,
            np.array([c["lam_inter"] - 3e-4]),
        ]
        if mode in ("sym_A", "sym_odd", "unr"):
            parts.append(np.array([np.sum(c["w"] * (1.0 - np.cos(c["phi"] - c["phi"][0]))) - 0.05]))
        return np.concatenate(parts)

    def ineq_jac(x):
        c = evaluate(x)
        J_deg = c["J_deg_w"][uniq_clusters] @ M_w + c["J_deg_p"][uniq_clusters] @ M_p
        J_deg[:, 0] -= 1.0
        J_D = (
            c["J_D_phi"][uniq_clusters] @ M_phi
            + c["J_D_w"][uniq_clusters] @ M_w
            + c["J_D_p"][uniq_clusters] @ M_p
        )
        J_lam = (c["J_lam_phi"] @ M_phi + c["J_lam_w"] @ M_w + c["J_lam_p"] @ M_p)[None, :]
        rows = [J_deg, J_D, J_lam]
        if mode in ("sym_A", "sym_odd", "unr"):
            phi0 = c["phi"] - c["phi"][0]
            s_vec = np.sin(phi0) * c["w"]
            # d/dphi_j of sum_a w_a (1 - cos(phi_a - phi_0))
            j_sep_phi = s_vec.copy()
            j_sep_phi[0] -= np.sum(s_vec)
            j_sep = j_sep_phi @ M_phi + (1.0 - np.cos(phi0)) @ M_w
            rows.append(j_sep[None, :])
        return np.vstack(rows)

    rng = np.random.default_rng(seed_base + k)
    inits = []
    if warm_list:
        for phi_w, w_w, P_w in warm_list:
            if mode == "unr":
                phi_s = (phi_w - phi_w[0]) % (2.0 * np.pi)
                phi_s = np.where(phi_s > np.pi, phi_s - 2.0 * np.pi, phi_s)
                p_vec = np.array([P_w[a, b] for a, b in pair_idx])
                x_w = np.concatenate(([float(np.min(P_w @ w_w))], phi_s[1:], w_w, p_vec))
                inits.append(x_w)
                pert = x_w.copy()
                pert[1:k] = np.clip(pert[1:k] + rng.uniform(-0.08, 0.08, k - 1), -np.pi, np.pi)
                pert[k : 2 * k] = np.clip(pert[k : 2 * k] + rng.uniform(-0.02, 0.02, k), 0.015, 0.5)
                pert[k : 2 * k] /= np.sum(pert[k : 2 * k])
                inits.append(pert)

    while len(inits) < n_starts:
        x0 = np.zeros(n_x)
        x0[0] = 0.65
        for i in range(1, n_x):
            lo, hi = bounds[i]
            x0[i] = rng.uniform(lo, hi)
        # Sort angles for symmetric modes
        if mode in ("sym_A", "sym_B", "sym_odd"):
            m_ang = (k // 2) if mode == "sym_A" else ((k - 2) // 2 if mode == "sym_B" else (k - 1) // 2)
            if len(inits) % 3 == 0:
                x0[1 : 1 + m_ang] = np.sort(np.clip(np.pi / 2 + rng.uniform(-0.6, 0.6, m_ang), 0.1, np.pi - 0.1))
            else:
                x0[1 : 1 + m_ang] = np.sort(x0[1 : 1 + m_ang])
        # Normalize w
        w_cur = M_w @ x0
        w_sum = np.sum(w_cur)
        # Scale w_params
        n_ang = (k - 1) if mode == "unr" else ((k // 2) if mode == "sym_A" else ((k - 2) // 2 if mode == "sym_B" else (k - 1) // 2))
        n_w = k if mode == "unr" else (k // 2 if mode == "sym_A" else (k // 2 + 1 if mode == "sym_B" else (k + 1) // 2))
        x0[1 + n_ang : 1 + n_ang + n_w] /= w_sum
        # Smart P init from cos(phi_b - phi_a)
        phi0 = M_phi @ x0 + phi_const
        p_idx_start = 1 + n_ang + n_w
        for idx_p in range(p_idx_start, n_x):
            # find representative pair
            col = M_p[:, idx_p]
            fi = int(np.argmax(col))
            a, b = pair_idx[fi]
            c = math.cos(phi0[b] - phi0[a])
            if c > 0.25:
                x0[idx_p] = rng.uniform(0.85, 1.0)
            elif c > 0.0:
                x0[idx_p] = rng.uniform(0.3, 0.7)
            else:
                x0[idx_p] = 0.0
        inits.append(x0)

    best = None
    for x0 in inits[:n_starts]:
        if time.time() - t_start > time_budget:
            break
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
        if max_eq < 1e-7 and d_intra > 1e-4 and lam_inter > 1e-4 and max_sep >= 0.15:
            if best is None or mu > best[0]:
                best = (mu, phi.copy(), w.copy(), P.copy(), max_eq, d_intra, lam_inter, max_sep)
    return best


def realize_cluster_graph(sizes, P_mat, phi_c, full_newton=True):
    """Realize exact simple graph with balanced vertex degrees and run damped/chord Newton."""
    K = len(sizes)
    n = int(sum(sizes))
    offsets = np.cumsum([0] + list(sizes))
    adj = np.zeros((n, n), dtype=np.uint8)
    theta = np.zeros(n, dtype=np.float64)

    for a in range(K):
        na = int(sizes[a])
        theta[offsets[a] : offsets[a + 1]] = phi_c[a]
        deg_a = int(round(P_mat[a, a] * (na - 1)))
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

    theta = (theta - theta[0]) % (2.0 * np.pi)
    theta = np.where(theta > np.pi, theta - 2.0 * np.pi, theta)
    theta[0] = 0.0

    def grad_fn(th):
        diff = th[None, :] - th[:, None]
        return (adj * np.sin(diff)).sum(axis=1)

    if full_newton:
        # 12 damped Newton steps (N <= 400)
        for _ in range(12):
            diff = theta[None, :] - theta[:, None]
            grad = (adj * np.sin(diff)).sum(axis=1)
            gnorm = float(np.linalg.norm(grad[1:]))
            if gnorm < 1e-13:
                break
            W = adj * np.cos(diff)
            H = np.diag(W.sum(axis=1)) - W
            try:
                step = np.linalg.solve(H[1:, 1:], grad[1:])
            except np.linalg.LinAlgError:
                break
            alpha = 1.0
            while alpha > 1e-4:
                cand = theta.copy()
                cand[1:] += alpha * step
                if float(np.linalg.norm(grad_fn(cand)[1:])) < gnorm:
                    theta = cand
                    break
                alpha *= 0.5
            else:
                theta[1:] += alpha * step
    else:
        # Fast chord Newton (1 Cholesky factorization + up to 6 solves) for N <= 4000
        diff = theta[None, :] - theta[:, None]
        W = adj * np.cos(diff)
        H = np.diag(W.sum(axis=1)) - W
        try:
            c_fac = cho_factor(H[1:, 1:], lower=True, check_finite=False)
            for _ in range(6):
                grad = grad_fn(theta)
                if float(np.linalg.norm(grad[1:])) < 1e-11:
                    break
                step = cho_solve(c_fac, grad[1:], check_finite=False)
                theta[1:] += step
        except LinAlgError:
            pass

    diff = theta[None, :] - theta[:, None]
    grad = (adj * np.sin(diff)).sum(axis=1)
    g_norm = float(np.linalg.norm(grad[1:]))
    W = adj * np.cos(diff)
    H = np.diag(W.sum(axis=1)) - W
    H_red = H[1:, 1:]

    if full_newton:
        lmin = float(np.linalg.eigvalsh(H_red)[0])
        pd_1e4 = lmin > 1e-4
    else:
        H_shift = H_red.copy()
        H_shift[np.diag_indices_from(H_shift)] -= 1e-4
        try:
            cho_factor(H_shift, lower=True, check_finite=False)
            pd_1e4 = True
            lmin = 1e-4
        except LinAlgError:
            pd_1e4 = False
            lmin = -1.0

    degs = adj.sum(axis=1)
    delta = int(degs.min())
    delta_max = int(degs.max())
    sep = max(circ_dist(float(t), 0.0) for t in theta[1:])
    return n, delta, delta_max, adj, theta, g_norm, lmin, pd_1e4, sep


def verify_with_check_py(n, adj, theta):
    with tempfile.TemporaryDirectory(prefix="proto_p17_") as tmpdir:
        tmp = Path(tmpdir)
        iu, ju = np.triu_indices(n, k=1)
        non_mask = adj[iu, ju] == 0
        with open(tmp / "graph.txt", "w") as f:
            f.write(f"n {n}\nnonedges\n")
            for u, v in zip(iu[non_mask], ju[non_mask]):
                f.write(f"{int(u)} {int(v)}\n")
        with open(tmp / "theta.txt", "w") as f:
            for t in theta:
                f.write(f"{float(t):.17g}\n")
        resp = subprocess.run(["python3", str(CHECK), str(tmp)], capture_output=True, text=True)
        last_line = resp.stdout.strip().splitlines()[-1]
        return json.loads(last_line)


def round_sizes(w, N):
    sizes = np.maximum(1, np.round(w * N).astype(int))
    diff = N - int(sizes.sum())
    if diff != 0:
        sizes[int(np.argmax(sizes))] += diff
    return sizes


def polish_for_sizes(phi_init, sizes, P_init, lam_min=0.008):
    """Re-optimize (phi, P) with fixed integer cluster fractions w_act = sizes / N."""
    k = len(sizes)
    w_act = sizes / float(np.sum(sizes))
    pair_idx = [(a, b) for a in range(k) for b in range(a + 1, k)]
    iu = np.array([a for a, _ in pair_idx], dtype=int)
    ju = np.array([b for _, b in pair_idx], dtype=int)
    n_p = len(pair_idx)

    def unpack(x):
        mu_epi = x[0]
        phi = np.concatenate(([0.0], x[1:k]))
        p_vec = x[k:]
        P = np.eye(k)
        P[iu, ju] = p_vec
        P[ju, iu] = p_vec
        return mu_epi, phi, P

    def eq_con(x):
        _, phi, P = unpack(x)
        diff = phi[None, :] - phi[:, None]
        return ((P * np.sin(diff)) @ w_act)[1:]

    def ineq_con(x):
        mu_epi, phi, P = unpack(x)
        degs = P @ w_act
        diff = phi[None, :] - phi[:, None]
        W = P * np.cos(diff)
        D = W @ w_act
        sw = np.sqrt(w_act)
        H_sym = np.diag(D) - (sw[:, None] * W * sw[None, :])
        lam = float(np.linalg.eigvalsh(H_sym + 10.0 * np.outer(sw, sw))[0])
        sep = np.sum(w_act * (1.0 - np.cos(phi))) - 0.05
        return np.concatenate((degs - mu_epi, D - lam_min, [lam - lam_min, sep]))

    phi_s = (phi_init - phi_init[0]) % (2.0 * np.pi)
    phi_s = np.where(phi_s > np.pi, phi_s - 2.0 * np.pi, phi_s)
    p0 = np.array([P_init[a, b] for a, b in pair_idx])
    x0 = np.concatenate(([float(np.min(P_init @ w_act))], phi_s[1:], p0))
    bounds = [(0.4, 0.85)] + [(-np.pi, np.pi)] * (k - 1) + [(0.0, 1.0)] * n_p
    res = minimize(
        lambda x: -x[0],
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": eq_con}, {"type": "ineq", "fun": ineq_con}],
        options={"maxiter": 150, "ftol": 1e-10},
    )
    _, phi_out, P_out = unpack(res.x)
    return phi_out, P_out


def main():
    t0 = time.time()
    print("=== Continuous k-cluster Kuramoto Optimization (Analytic Jacobians) ===", flush=True)
    candidates = []

    configs = [
        (6, ["sym_A", "sym_B", "unr"]),
        (7, ["sym_odd", "unr"]),
        (8, ["sym_A", "sym_B", "unr"]),
        (10, ["sym_A", "sym_B", "unr"]),
    ]

    for k, modes in configs:
        warm_for_k = []
        for mode in modes:
            tm = time.time()
            n_starts = 80 if mode != "unr" else 35
            budget = 7.0 if k <= 8 else 10.0
            res = solve_mode(k, mode, n_starts=n_starts, time_budget=budget,
                             warm_list=(warm_for_k if mode == "unr" else None))
            if res is not None:
                mu, phi, w, P, meq, dint, linter, sep = res
                print(
                    f"[{mode:7s} k={k:2d} | {time.time()-tm:4.1f}s] mu={mu:.6f}  "
                    f"eq={meq:.1e}  D_min={dint:.4f}  lam_inter={linter:.4f}  sep={sep:.3f}",
                    flush=True,
                )
                candidates.append((mu, f"{mode}_k{k}", phi, w, P))
                warm_for_k.append((phi, w, P))
            else:
                print(f"[{mode:7s} k={k:2d} | {time.time()-tm:4.1f}s] no feasible solution", flush=True)

    candidates.sort(key=lambda x: -x[0])
    print("\n=== Top Continuous Candidates ===", flush=True)
    for rank, (mu, tag, phi, w, P) in enumerate(candidates[:6], 1):
        print(f"#{rank} {tag}: mu_cont={mu:.6f}, w={np.round(w, 4)}, phi={np.round(phi, 4)}", flush=True)

    print("\n=== Realizing & Verifying Top Candidates at N <= 400 (with check.py) and Projecting to N <= 4000 ===", flush=True)
    for rank, (mu_cont, tag, phi, w, P) in enumerate(candidates[:4], 1):
        sizes_400 = round_sizes(w, 400)
        phi_400, P_400 = polish_for_sizes(phi, sizes_400, P, lam_min=0.008)
        n1, d1, dmax1, adj1, th1, g1, lmin1, pd1, sep1 = realize_cluster_graph(sizes_400, P_400, phi_400, full_newton=True)
        mu1 = d1 / (n1 - 1)
        chk = verify_with_check_py(n1, adj1, th1)
        print(
            f"[N<=400 #{rank} {tag}] n={n1}, delta={d1}, Delta={dmax1}, mu={mu1:.6f}, "
            f"g={g1:.2e}, lmin={lmin1:.5f}, sep={sep1:.3f} | "
            f"check.py valid={chk.get('valid')} mu={chk.get('mu')} score={chk.get('score')} ms={chk.get('milestone')}",
            flush=True,
        )

        sizes_4000 = round_sizes(w, 4000)
        phi_4000, P_4000 = polish_for_sizes(phi, sizes_4000, P, lam_min=5e-4)
        n2, d2, dmax2, _, _, g2, lmin2, pd2, sep2 = realize_cluster_graph(sizes_4000, P_4000, phi_4000, full_newton=False)
        mu2 = d2 / (n2 - 1)
        print(
            f"[N<=4000 proj #{rank} {tag}] n={n2}, delta={d2}, Delta={dmax2}, mu={mu2:.6f} ({d2}/{n2-1}), "
            f"g={g2:.2e}, PD(H_red-1e-4*I)={pd2}, sep={sep2:.3f}",
            flush=True,
        )

    print(f"\nTotal runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
