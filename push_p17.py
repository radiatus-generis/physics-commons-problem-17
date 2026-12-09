#!/usr/bin/env python3
"""Push p17 past L1 (11/16) and L2 (2760/3987) using twisted-cycle blowups with Z_m / dihedral symmetry."""
import math
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.optimize import minimize

from proto_p17 import circ_dist, eval_continuous, verify_with_check_py

WORK = Path.home() / "openphysics-submissions" / "p17-work"


def build_cyclic_unpack_matrix(k, q, m, dihedral=False):
    """Build linear map x -> (phi, w, P_upper) for Z_m (or D_m dihedral) symmetry on k clusters.
    m divides k, r = k // m.
    phi_{s*r + j} = (2*pi*q/m)*s + delta_j (+ phi_const).
    x = [mu_epi, theta_params..., w_params..., p_params...].
    """
    assert k % m == 0
    r = k // m
    step_ang = 2.0 * math.pi * q / m
    pair_idx = [(a, b) for a in range(k) for b in range(a + 1, k)]
    n_pf = len(pair_idx)

    # 1. Angle parameterization
    phi_const = np.zeros(k)
    ang_map = {}  # j -> (param_idx_or_None, sign, const_offset)
    if not dihedral:
        n_ang = r - 1
        for j in range(r):
            if j == 0:
                ang_map[j] = (None, 0.0, 0.0)
            else:
                ang_map[j] = (j - 1, 1.0, 0.0)
        eq_idx = list(range(1, r))
    else:
        # Reflection sigma(a) = (-a) % k => delta_{r-j} = step_ang - delta_j
        n_ang = (r - 1) // 2
        ang_map[0] = (None, 0.0, 0.0)
        for j in range(1, n_ang + 1):
            ang_map[j] = (j - 1, 1.0, 0.0)
            ang_map[r - j] = (j - 1, -1.0, step_ang)
        if r % 2 == 0:
            ang_map[r // 2] = (None, 0.0, 0.5 * step_ang)
        eq_idx = list(range(1, (r + 1) // 2))

    # 2. Weight parameterization
    if not dihedral:
        n_w = r
        w_map = {j: j for j in range(r)}
    else:
        w_orbits = []
        w_map = {}
        for j in range(r):
            rj = (-j) % r
            key = min(j, rj)
            if key not in w_orbits:
                w_orbits.append(key)
            w_map[j] = w_orbits.index(key)
        n_w = len(w_orbits)

    # 3. P_ab parameterization (symmetric under Z_m shifts and optionally reflection)
    p_map = {}
    p_groups = []
    for full_i, (a, b) in enumerate(pair_idx):
        best_key = None
        for s in range(m):
            a1 = (a + s * r) % k
            b1 = (b + s * r) % k
            cand1 = (min(a1, b1), max(a1, b1))
            if best_key is None or cand1 < best_key:
                best_key = cand1
            if dihedral:
                a2 = (-a1) % k
                b2 = (-b1) % k
                cand2 = (min(a2, b2), max(a2, b2))
                if cand2 < best_key:
                    best_key = cand2
        if best_key not in p_map:
            p_map[best_key] = len(p_groups)
            p_groups.append([])
        p_groups[p_map[best_key]].append(full_i)
    n_p = len(p_groups)

    n_x = 1 + n_ang + n_w + n_p
    M_phi = np.zeros((k, n_x))
    M_w = np.zeros((k, n_x))
    M_p = np.zeros((n_pf, n_x))

    for s in range(m):
        for j in range(r):
            a = s * r + j
            p_idx, sign, off = ang_map[j]
            phi_const[a] = s * step_ang + off
            if p_idx is not None:
                M_phi[a, 1 + p_idx] = sign
            M_w[a, 1 + n_ang + w_map[j]] = 1.0

    for g_i, full_list in enumerate(p_groups):
        for fi in full_list:
            M_p[fi, 1 + n_ang + n_w + g_i] = 1.0

    uniq_clusters = sorted(set(w_map.values()))
    # Map uniq_clusters back to actual cluster indices in 0..r-1
    uniq_idx = []
    seen = set()
    for j in range(r):
        if w_map[j] not in seen:
            seen.add(w_map[j])
            uniq_idx.append(j)

    bounds = (
        [(0.5, 0.85)]
        + [(-math.pi, math.pi)] * n_ang
        + [(0.002, 0.5)] * n_w
        + [(0.0, 1.0)] * n_p
    )
    return M_phi, M_w, M_p, phi_const, bounds, pair_idx, uniq_idx, eq_idx, n_ang, n_w, n_p


def pack_from_full(phi_full, w_full, P_full, M_phi, M_w, M_p, phi_const, pair_idx, n_ang, n_w, n_p):
    """Project a full (phi, w, P) onto the symmetric subspace x."""
    n_x = M_phi.shape[1]
    x = np.zeros(n_x)
    x[0] = float(np.min(P_full @ w_full))
    # Least squares / direct read for phi, w, p
    if n_ang > 0:
        dphi = ((phi_full - phi_const + math.pi) % (2.0 * math.pi)) - math.pi
        A_phi = M_phi[:, 1 : 1 + n_ang]
        x[1 : 1 + n_ang], _, _, _ = np.linalg.lstsq(A_phi, dphi, rcond=None)
    A_w = M_w[:, 1 + n_ang : 1 + n_ang + n_w]
    x[1 + n_ang : 1 + n_ang + n_w], _, _, _ = np.linalg.lstsq(A_w, w_full, rcond=None)
    p_full = np.array([P_full[a, b] for a, b in pair_idx])
    A_p = M_p[:, 1 + n_ang + n_w :]
    x[1 + n_ang + n_w :], _, _, _ = np.linalg.lstsq(A_p, p_full, rcond=None)
    return x


def solve_cyclic(
    k, q, m, dihedral, inits_full, n_jitter=15, time_budget=15.0,
    lam_min=3e-5, seed_base=42, tag="", unlocked_p_mask=None
):
    """Optimize epigraph objective over Z_m/D_m symmetric subspace with analytic Jacobians."""
    t_start = time.time()
    (
        M_phi, M_w, M_p, phi_const, bounds, pair_idx, uniq_idx, eq_idx,
        n_ang, n_w, n_p
    ) = build_cyclic_unpack_matrix(k, q, m, dihedral=dihedral)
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
        if eq_idx:
            return np.concatenate(([np.sum(c["w"]) - 1.0], c["eq_all"][eq_idx]))
        return np.array([np.sum(c["w"]) - 1.0])

    def eq_jac(x):
        c = evaluate(x)
        J_wsum = np.sum(M_w, axis=0, keepdims=True)
        if eq_idx:
            J_eq = (
                c["J_eq_phi"][eq_idx] @ M_phi
                + c["J_eq_w"][eq_idx] @ M_w
                + c["J_eq_p"][eq_idx] @ M_p
            )
            return np.vstack((J_wsum, J_eq))
        return J_wsum

    def ineq_con(x):
        c = evaluate(x)
        sep = np.sum(c["w"] * (1.0 - np.cos(c["phi"] - c["phi"][0]))) - 0.05
        return np.concatenate((
            c["degs"][uniq_idx] - c["mu_epi"],
            c["D"][uniq_idx] - lam_min,
            np.array([c["lam_inter"] - lam_min, sep]),
        ))

    def ineq_jac(x):
        c = evaluate(x)
        J_deg = c["J_deg_w"][uniq_idx] @ M_w + c["J_deg_p"][uniq_idx] @ M_p
        J_deg[:, 0] -= 1.0
        J_D = (
            c["J_D_phi"][uniq_idx] @ M_phi
            + c["J_D_w"][uniq_idx] @ M_w
            + c["J_D_p"][uniq_idx] @ M_p
        )
        J_lam = (c["J_lam_phi"] @ M_phi + c["J_lam_w"] @ M_w + c["J_lam_p"] @ M_p)[None, :]
        phi0 = c["phi"] - c["phi"][0]
        s_vec = np.sin(phi0) * c["w"]
        j_sep_phi = s_vec.copy()
        j_sep_phi[0] -= np.sum(s_vec)
        j_sep = j_sep_phi @ M_phi + (1.0 - np.cos(phi0)) @ M_w
        return np.vstack((J_deg, J_D, J_lam, j_sep[None, :]))

    rng = np.random.default_rng(seed_base)
    x_inits = []
    for phi_i, w_i, P_i in inits_full:
        x0 = pack_from_full(phi_i, w_i, P_i, M_phi, M_w, M_p, phi_const, pair_idx, n_ang, n_w, n_p)
        x_inits.append(x0)

    # Jittered restarts
    base_count = len(x_inits)
    for r_i in range(n_jitter):
        xb = x_inits[r_i % base_count].copy()
        if n_ang > 0:
            xb[1 : 1 + n_ang] = np.clip(xb[1 : 1 + n_ang] + rng.uniform(-0.15, 0.15, n_ang), -math.pi, math.pi)
        xb[1 + n_ang : 1 + n_ang + n_w] = np.clip(
            xb[1 + n_ang : 1 + n_ang + n_w] * rng.uniform(0.7, 1.3, n_w), 0.002, 0.5
        )
        w_sum = np.sum(M_w @ xb)
        xb[1 + n_ang : 1 + n_ang + n_w] /= w_sum
        p_start = 1 + n_ang + n_w
        if r_i % 3 == 0:
            # Perturb existing P
            xb[p_start:] = np.clip(xb[p_start:] + rng.uniform(-0.25, 0.25, n_p), 0.0, 1.0)
        elif r_i % 3 == 1:
            # Smart cos-based P init
            phi0 = M_phi @ xb + phi_const
            for idx_p in range(n_p):
                fi = int(np.argmax(M_p[:, p_start + idx_p]))
                a, b = pair_idx[fi]
                c = math.cos(phi0[b] - phi0[a])
                if c > 0.2:
                    xb[p_start + idx_p] = rng.uniform(0.8, 1.0)
                elif c > -0.2:
                    xb[p_start + idx_p] = rng.uniform(0.2, 0.8)
                else:
                    xb[p_start + idx_p] = rng.uniform(0.0, 0.15)
        else:
            # Random P near boundary
            xb[p_start:] = np.clip(xb[p_start:] + rng.normal(0.0, 0.3, n_p), 0.0, 1.0)
        x_inits.append(xb)

    best = None
    n_feas = 0
    for idx_run, x0 in enumerate(x_inits):
        if time.time() - t_start > time_budget:
            break
        # Optional locked P bounds
        run_bounds = list(bounds)
        if unlocked_p_mask is not None and idx_run == 0:
            p_start = 1 + n_ang + n_w
            for g_i in range(n_p):
                fi = int(np.argmax(M_p[:, p_start + g_i]))
                a, b = pair_idx[fi]
                if not unlocked_p_mask(a, b):
                    val = float(np.clip(x0[p_start + g_i], 0.0, 1.0))
                    run_bounds[p_start + g_i] = (val, val)

        res = minimize(
            obj,
            x0,
            jac=obj_jac,
            method="SLSQP",
            bounds=run_bounds,
            constraints=[
                {"type": "eq", "fun": eq_con, "jac": eq_jac},
                {"type": "ineq", "fun": ineq_con, "jac": ineq_jac},
            ],
            options={"maxiter": 120, "ftol": 1e-11},
        )
        _, phi, w, P = unpack(res.x)
        w = w / np.sum(w)
        phi = (phi - phi[0]) % (2.0 * math.pi)
        phi = np.where(phi > math.pi, phi - 2.0 * math.pi, phi)
        phi[0] = 0.0
        mu, max_eq, d_intra, lam_inter, max_sep = eval_continuous(phi, w, P)
        if max_eq < 1e-7 and d_intra >= lam_min * 0.8 and lam_inter >= lam_min * 0.8 and max_sep >= 0.15:
            n_feas += 1
            if best is None or mu > best[0]:
                best = (mu, phi.copy(), w.copy(), P.copy(), max_eq, d_intra, lam_inter, max_sep, m, dihedral)

    elapsed = time.time() - t_start
    if best is not None:
        mu, phi, w, P, meq, dint, linter, sep, _, _ = best
        print(
            f"[{tag:24s} | {elapsed:4.1f}s | feas={n_feas:2d}/{len(x_inits)}] "
            f"mu={mu:.6f}  eq={meq:.1e}  D_min={dint:.5f}  lam_inter={linter:.5f}  sep={sep:.3f}",
            flush=True,
        )
    else:
        print(f"[{tag:24s} | {elapsed:4.1f}s | feas=0/{len(x_inits)}] no feasible solution", flush=True)
    return best


def round_sizes_hamilton(w, N):
    """Largest-remainder rounding of w * N to positive integers summing to N."""
    raw = w * N
    sizes = np.maximum(1, np.floor(raw).astype(int))
    diff = N - int(sizes.sum())
    if diff > 0:
        rem = raw - sizes
        order = np.argsort(-rem)
        for i in order[:diff]:
            sizes[i] += 1
    elif diff < 0:
        rem = sizes - raw
        order = np.argsort(-rem)
        for i in order:
            if diff == 0:
                break
            if sizes[i] > 1:
                sizes[i] -= 1
                diff += 1
    return sizes


def polish_for_sizes_fast(phi_init, sizes, P_init, lam_min=3e-5, w_orig=None):
    """Fast SLSQP polish of (phi, P) with fixed integer cluster fractions w_act = sizes/N using analytic Jacobians."""
    k = len(sizes)
    w_act = sizes / float(np.sum(sizes))
    if k >= 20 or (w_orig is not None and float(np.max(np.abs(w_act - w_orig))) < 5e-3):
        return phi_init.copy(), P_init.copy()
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
        lambda x: -x[0],
        x0,
        jac=obj_jac,
        method="SLSQP",
        bounds=bounds,
        constraints=[
            {"type": "eq", "fun": eq_con, "jac": eq_jac},
            {"type": "ineq", "fun": ineq_con, "jac": ineq_jac},
        ],
        options={"maxiter": 15, "ftol": 1e-11},
    )
    _, phi_out, P_out = unpack(res.x)
    return phi_out, P_out


def realize_and_polish_newton(sizes, P_mat, phi_c, max_newton=30, tol_inf=1e-12):
    """Realize exact simple graph with balanced vertex degrees and run up to 30 Newton steps."""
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

    A_f = adj.astype(np.float64)

    def grad_fn(th):
        c_th = np.cos(th)
        s_th = np.sin(th)
        return c_th * (A_f @ s_th) - s_th * (A_f @ c_th)

    def hess_fn(th):
        c_th = np.cos(th)
        s_th = np.sin(th)
        W = A_f * (np.outer(c_th, c_th) + np.outer(s_th, s_th))
        H = -W
        H[np.diag_indices_from(H)] = W.sum(axis=1)
        return H

    # Smart Newton polish: 1 Cholesky + chord steps (at most 1 re-factorization if needed)
    c_fac = None
    n_fac = 0
    prev_ginf = float("inf")
    for it in range(max_newton):
        grad = grad_fn(theta)
        ginf = float(np.max(np.abs(grad[1:])))
        if ginf < tol_inf:
            break
        if c_fac is None or (ginf > 0.25 * prev_ginf and n_fac < 2 and ginf > 1e-11):
            H = hess_fn(theta)
            try:
                c_fac = cho_factor(H[1:, 1:], lower=True, check_finite=False)
                n_fac += 1
            except LinAlgError:
                break
        step = cho_solve(c_fac, grad[1:], check_finite=False)
        alpha = 1.0
        accepted = False
        while alpha >= 0.1:
            cand = theta.copy()
            cand[1:] += alpha * step
            cand_ginf = float(np.max(np.abs(grad_fn(cand)[1:])))
            if cand_ginf < ginf:
                theta = cand
                prev_ginf = ginf
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    # Final evaluation & LAPACK Cholesky verification (mirroring check.py)
    grad = grad_fn(theta)
    g_inf = float(np.max(np.abs(grad[1:])))
    g_2 = float(np.linalg.norm(grad[1:]))
    H = hess_fn(theta)
    H_red = H[1:, 1:]
    m = n - 1

    # Estimate lambda_min via inverse iteration reusing c_fac (or fresh cho_factor if None)
    lam0 = -1.0
    pd_1e4 = False
    try:
        L_base = c_fac if c_fac is not None else cho_factor(H_red, lower=True, check_finite=False)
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
        u = 2.0 ** -53
        gamma_m1 = (m + 1) * u / (1.0 - (m + 1) * u)
        shift = max(1e-4, 0.5 * lam_est) if lam_est > 2e-4 else 0.5 * lam_est
        B = H_red.copy()
        B[np.diag_indices_from(B)] -= shift
        try:
            cho_factor(B, lower=True, check_finite=False)
            if shift >= 1e-4:
                pd_1e4 = True
            r_frob2 = float(np.trace(B))
            err_entry = float(np.max(np.abs(adj.sum(axis=1)))) * 1e-15
            lam0_cand = shift - gamma_m1 * r_frob2 - err_entry
            if lam0_cand > 0:
                lam0 = lam0_cand
        except LinAlgError:
            pass
    except LinAlgError:
        lam0 = -1.0

    degs = adj.sum(axis=1)
    delta = int(degs.min())
    delta_max = int(degs.max())
    ineq_ok = (lam0 > 0) and (16.0 * g_2 * delta_max * (1.0 + 1e-9) < lam0 * lam0 * (1.0 - 1e-9))
    sep = max(circ_dist(float(t), 0.0) for t in theta[1:])

    return dict(
        n=n, delta=delta, delta_max=delta_max, adj=adj, theta=theta,
        g_inf=g_inf, g_2=g_2, lam0=lam0, pd_1e4=pd_1e4, ineq_ok=ineq_ok, sep=sep,
    )


def scan_N_4000(phi, w, P, lam_min=3e-5):
    """Scan N in [3968..4000] to find integer sizes n_a and P_ab maximizing delta/(N-1)."""
    k = len(w)
    best_N = None
    best_score = -1.0
    best_sizes = None

    for N in range(3968, 4001):
        sizes = round_sizes_hamilton(w, N)
        w_act = sizes / float(N)
        # Predict exact balanced cluster degrees
        degs_est = np.zeros(k, dtype=int)
        for a in range(k):
            na = int(sizes[a])
            d_intra = min(na - 1, int(round(P[a, a] * (na - 1))))
            total_deg = d_intra * na
            for b in range(k):
                if b == a:
                    continue
                nb = int(sizes[b])
                total_deg += int(round(float(np.clip(P[a, b], 0.0, 1.0)) * na * nb))
            degs_est[a] = total_deg // na
        delta_est = int(degs_est.min())
        mu_est = delta_est / (N - 1.0)
        if mu_est > best_score:
            best_score = mu_est
            best_N = N
            best_sizes = sizes

    # Polish (phi, P) for the winning N
    phi_pol, P_pol = polish_for_sizes_fast(phi, best_sizes, P, lam_min=lam_min, w_orig=w)
    return best_N, best_sizes, phi_pol, P_pol, best_score


def main():
    t0 = time.time()
    print("=== Step 1: Seed A Exact Evaluation (k=16, q=2, d<=5) ===", flush=True)
    kA = 16
    wA = np.full(kA, 1.0 / kA)
    phiA = 2.0 * math.pi * 2.0 * np.arange(kA) / kA
    PA = np.zeros((kA, kA))
    for a in range(kA):
        for b in range(kA):
            if min(abs(a - b), kA - abs(a - b)) <= 5:
                PA[a, b] = 1.0
    muA, eqA, dA, lamA, sepA = eval_continuous(phiA, wA, PA)
    print(
        f"[Seed A exact] mu={muA:.6f} (11/16={11/16:.6f}), max_eq={eqA:.3e}, "
        f"D_min={dA:.6f}, lam_inter={lamA:.6f}, sep={sepA:.3f}",
        flush=True,
    )

    # Also build smart q=2 P_init (connecting clusters with cos(phi_b - phi_a) > 0)
    def smart_P(phi_in):
        diff = phi_in[None, :] - phi_in[:, None]
        C = np.cos(diff)
        P_out = np.where(C > 0.15, 1.0, np.where(C > -0.15, 0.5, 0.0))
        np.fill_diagonal(P_out, 1.0)
        return P_out

    candidates = []
    print("\n=== Step 2: Optimizing Seeds B, C, D (SLSQP + Analytic Jacobians, lam_inter >= 3e-5) ===", flush=True)

    # Seed B: k=16, winding q=2, Z_8 and Z_4 dihedral symmetry
    PA_smart = smart_P(phiA)
    inits_B = [(phiA, wA, PA), (phiA, wA, PA_smart)]
    for m_sym, dih, tag in [(8, False, "SeedB_k16_Z8"), (4, True, "SeedB_k16_Z4_D4"), (4, False, "SeedB_k16_Z4")]:
        res = solve_cyclic(16, 2, m_sym, dih, inits_B, n_jitter=15, time_budget=4.0, lam_min=3e-5, seed_base=100 + m_sym, tag=tag)
        if res is not None:
            candidates.append((res[0], tag, res[1], res[2], res[3], res[6]))

    # Also test k=16, q=1 (1-twisted ring blowup with Z_8 and Z_4)
    phiA_q1 = 2.0 * math.pi * 1.0 * np.arange(16) / 16.0
    inits_Bq1 = [(phiA_q1, wA, PA), (phiA_q1, wA, smart_P(phiA_q1))]
    for m_sym, dih, tag in [(8, False, "SeedB_k16_q1_Z8"), (4, True, "SeedB_k16_q1_Z4_D4")]:
        res = solve_cyclic(16, 1, m_sym, dih, inits_Bq1, n_jitter=15, time_budget=12.0, lam_min=3e-5, seed_base=200 + m_sym, tag=tag)
        if res is not None:
            candidates.append((res[0], tag, res[1], res[2], res[3], res[6]))

    # Seed C: k=32, winding q=4, Z_8 and Z_16 dihedral symmetry (split-cluster blowup)
    kC = 32
    j_idx = np.arange(kC) // 2
    phiC = math.pi * j_idx / 4.0 + np.where(np.arange(kC) % 2 == 0, -0.05, 0.05)
    wC = np.where(np.arange(kC) % 2 == 0, 0.7 / kC, 1.3 / kC)
    wC /= np.sum(wC)
    PC_ring = np.zeros((kC, kC))
    for a in range(kC):
        for b in range(kC):
            if min(abs(a - b), kC - abs(a - b)) <= 11:
                PC_ring[a, b] = 1.0
    inits_C = [(phiC, wC, smart_P(phiC)), (phiC, wC, PC_ring)]
    for m_sym, dih, tag in [(16, False, "SeedC_k32_Z16"), (8, True, "SeedC_k32_Z8_D8"), (8, False, "SeedC_k32_Z8")]:
        res = solve_cyclic(32, 4, m_sym, dih, inits_C, n_jitter=20, time_budget=6.0, lam_min=3e-5, seed_base=300 + m_sym, tag=tag)
        if res is not None:
            candidates.append((res[0], tag, res[1], res[2], res[3], res[6]))

    # Seed D: k=24, winding q=3, Z_12 and Z_6 symmetry
    kD = 24
    wD = np.full(kD, 1.0 / kD)
    phiD = 2.0 * math.pi * 3.0 * np.arange(kD) / kD
    PD = np.zeros((kD, kD))
    for a in range(kD):
        for b in range(kD):
            d = min(abs(a - b), kD - abs(a - b))
            if d <= 7:
                PD[a, b] = 1.0
            elif d in (8, 9):
                PD[a, b] = 0.5
    inits_D = [(phiD, wD, PD), (phiD, wD, smart_P(phiD))]
    for m_sym, dih, tag in [(12, False, "SeedD_k24_Z12"), (6, True, "SeedD_k24_Z6_D6"), (6, False, "SeedD_k24_Z6")]:
        res = solve_cyclic(24, 3, m_sym, dih, inits_D, n_jitter=15, time_budget=4.0, lam_min=3e-5, seed_base=400 + m_sym, tag=tag)
        if res is not None:
            candidates.append((res[0], tag, res[1], res[2], res[3], res[6]))

    candidates.sort(key=lambda x: -x[0])
    print("\n=== Top Continuous Candidates ===", flush=True)
    for rank, (mu_c, tag, phi, w, P, linter) in enumerate(candidates[:6], 1):
        print(f"#{rank} {tag:22s}: mu_cont={mu_c:.6f}  lam_inter={linter:.5f}  k={len(w)}", flush=True)

    print("\n=== Step 3: N in [3968..4000] Scan, Newton Polish, LAPACK Check, & N<=400 check.py ===", flush=True)
    results_table = []
    for rank, (mu_c, tag, phi, w, P, linter) in enumerate(candidates[:3], 1):
        # 3a. Scaled-down N <= 400 check.py verification
        n_400 = (400 // len(w)) * len(w)
        sizes_400 = round_sizes_hamilton(w, n_400)
        phi_400, P_400 = polish_for_sizes_fast(phi, sizes_400, P, lam_min=1e-3, w_orig=w)
        res_400 = realize_and_polish_newton(sizes_400, P_400, phi_400, max_newton=30, tol_inf=1e-12)
        chk_400 = verify_with_check_py(res_400["n"], res_400["adj"], res_400["theta"])

        # 3b. Scan N in [3968..4000]
        best_N, sizes_N, phi_N, P_N, _ = scan_N_4000(phi, w, P, lam_min=3e-5)
        res_N = realize_and_polish_newton(sizes_N, P_N, phi_N, max_newton=30, tol_inf=1e-12)
        mu_N = res_N["delta"] / (res_N["n"] - 1.0)
        results_table.append((rank, tag, mu_c, res_N, mu_N, chk_400))

        print(
            f"[#{rank} {tag}]\n"
            f"  N<=400 : n={res_400['n']} delta={res_400['delta']} mu={res_400['delta']/(res_400['n']-1):.6f} "
            f"| check.py valid={chk_400.get('valid')} ms={chk_400.get('milestone')} score={chk_400.get('score')}\n"
            f"  N~4000 : n={res_N['n']} delta={res_N['delta']} Delta={res_N['delta_max']} "
            f"mu={mu_N:.6f} ({res_N['delta']}/{res_N['n']-1}) "
            f"||grad||_inf={res_N['g_inf']:.2e} PD(H-1e-4I)={res_N['pd_1e4']} "
            f"lam0={res_N['lam0']:.3e} 16gDelta<lam0^2={res_N['ineq_ok']} sep={res_N['sep']:.3f}",
            flush=True,
        )

    print("\n=== Summary Table ===", flush=True)
    print(f"{'Rank':>4} {'Tag':22s} {'mu_cont':>9} {'n':>5} {'delta':>5} {'mu_int':>9} {'PD_1e4':>6} {'16gD<l0^2':>9} {'N400_valid':>10}", flush=True)
    for rank, tag, mu_c, res_N, mu_N, chk_400 in results_table:
        print(
            f"{rank:4d} {tag:22s} {mu_c:9.6f} {res_N['n']:5d} {res_N['delta']:5d} "
            f"{mu_N:9.6f} {str(res_N['pd_1e4']):>6} {str(res_N['ineq_ok']):>9} {str(chk_400.get('valid')):>10}",
            flush=True,
        )
    print(f"\nTotal runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
