#!/usr/bin/env python3
"""Search asymmetric / unequal-weight k-cluster Kuramoto blowups beyond 0.687444.

Reuses fast evaluators from proto_p17.py, enforces min(w_a) >= 0.02, and runs
60 diverse restarts per k in {4, 5, 6, 7, 9} using SLSQP with L-BFGS-B/Powell
smooth-epigraph penalty fallback.
"""
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from proto_p17 import build_unpack_matrix, circ_dist, eval_continuous

K_LIST = [4, 5, 6, 7, 9]
N_RESTARTS = 60
MIN_W = 0.02
MU_REPORT_THRESH = 0.68745
D_REQ = 3e-4
LAM_REQ = 3e-4
SEP_REQ = 0.05


def build_unr_evaluator(k, min_w=MIN_W):
    """Build unrestricted k-cluster evaluator with analytic Jacobians and min_w."""
    M_phi, M_w, M_p, bounds, pair_idx, uniq_clusters = build_unpack_matrix(k, "unr")
    w_max = 1.0 - min_w * (k - 1)
    # Override weight bounds to enforce min_w <= w_a <= w_max
    n_ang = k - 1
    for i in range(k):
        bounds[1 + n_ang + i] = (min_w, w_max)

    n_x = len(bounds)
    iu = np.array([a for a, _ in pair_idx], dtype=int)
    ju = np.array([b for _, b in pair_idx], dtype=int)
    n_pf = len(pair_idx)
    eq_idx = list(range(1, k))

    def unpack(x):
        phi = M_phi @ x
        w = M_w @ x
        p_vec = M_p @ x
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
        return -float(x[0])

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
        sep = np.sum(c["w"] * (1.0 - np.cos(c["phi"] - c["phi"][0])))
        return np.concatenate((
            c["degs"] - c["mu_epi"],
            c["D"] - D_REQ,
            np.array([c["lam_inter"] - LAM_REQ, sep - SEP_REQ]),
        ))

    def ineq_jac(x):
        c = evaluate(x)
        J_deg = c["J_deg_w"] @ M_w + c["J_deg_p"] @ M_p
        J_deg[:, 0] -= 1.0
        J_D = c["J_D_phi"] @ M_phi + c["J_D_w"] @ M_w + c["J_D_p"] @ M_p
        J_lam = (c["J_lam_phi"] @ M_phi + c["J_lam_w"] @ M_w + c["J_lam_p"] @ M_p)[None, :]
        phi0 = c["phi"] - c["phi"][0]
        s_vec = np.sin(phi0) * c["w"]
        j_sep_phi = s_vec.copy()
        j_sep_phi[0] -= np.sum(s_vec)
        j_sep = (j_sep_phi @ M_phi + (1.0 - np.cos(phi0)) @ M_w)[None, :]
        return np.vstack((J_deg, J_D, J_lam, j_sep))

    def penalty_val_and_grad(x, rho_eq=200.0, rho_ineq=200.0):
        """Smooth C^1 quadratic-hinge epigraph penalty for L-BFGS-B / Powell."""
        eq_v = eq_con(x)
        ineq_v = ineq_con(x)
        viol = np.maximum(0.0, -ineq_v)
        val = -float(x[0]) + 0.5 * rho_eq * float(np.dot(eq_v, eq_v)) + 0.5 * rho_ineq * float(np.dot(viol, viol))

        J_eq = eq_jac(x)
        J_ineq = ineq_jac(x)
        grad = np.zeros(n_x)
        grad[0] = -1.0
        grad += rho_eq * (J_eq.T @ eq_v)
        grad -= rho_ineq * (J_ineq.T @ viol)
        return val, grad

    return dict(
        n_x=n_x,
        bounds=bounds,
        pair_idx=pair_idx,
        M_phi=M_phi,
        M_w=M_w,
        M_p=M_p,
        unpack=unpack,
        obj=obj,
        obj_jac=obj_jac,
        eq_con=eq_con,
        eq_jac=eq_jac,
        ineq_con=ineq_con,
        ineq_jac=ineq_jac,
        penalty_val_and_grad=penalty_val_and_grad,
    )


def sample_unequal_weights(k, rng, style_idx, min_w=MIN_W):
    """Generate diverse strictly unequal weights with min(w) >= min_w and sum(w) = 1."""
    rem = 1.0 - min_w * k
    style = style_idx % 5
    if style == 0:
        alpha = np.full(k, 0.4)
        w = min_w + rem * rng.dirichlet(alpha)
    elif style == 1:
        alpha = np.full(k, 1.0)
        w = min_w + rem * rng.dirichlet(alpha)
    elif style == 2:
        # Skewed geometric decay + permutation
        r = rng.uniform(0.55, 0.85)
        raw = r ** np.arange(k)
        raw = rng.permutation(raw)
        w = min_w + rem * (raw / np.sum(raw))
    elif style == 3:
        # Heavy/light bimodal split (e.g. 1-2 dominant clusters + smaller ones)
        raw = rng.uniform(0.1, 0.3, size=k)
        n_heavy = rng.integers(1, max(2, k // 2 + 1))
        heavy_idx = rng.choice(k, size=n_heavy, replace=False)
        raw[heavy_idx] = rng.uniform(0.8, 2.5, size=n_heavy)
        w = min_w + rem * (raw / np.sum(raw))
    else:
        # Linearly spaced unequal weights, shuffled
        raw = np.linspace(1.0, float(k), k)
        raw = rng.permutation(raw)
        w = min_w + rem * (raw / np.sum(raw))
    # Force non-uniformity if too close
    if np.max(w) - np.min(w) < 0.02:
        w[0] += 0.015
        w[-1] -= 0.015
    return w


def sample_initial_points(k, prob, n_starts=N_RESTARTS, seed=20261208):
    rng = np.random.default_rng(seed + 100 * k)
    pair_idx = prob["pair_idx"]
    n_x = prob["n_x"]
    n_ang = k - 1
    n_w = k
    p_start = 1 + n_ang + n_w
    inits = []

    for s in range(n_starts):
        x0 = np.zeros(n_x)
        x0[0] = rng.uniform(0.64, 0.70)

        # Phase initialization strategies
        strat = s % 4
        if strat == 0:
            # Uniform random phases in [-pi, pi]
            phis = rng.uniform(-np.pi, np.pi, size=k)
        elif strat == 1:
            # Sorted ring-like / twisted phases with jitter
            base = np.linspace(0.0, 2.0 * np.pi, k, endpoint=False)
            phis = base + rng.uniform(-0.35, 0.35, size=k)
        elif strat == 2:
            # Split-4 / quadrant-clustered phases (known high-mu regime)
            quads = rng.integers(0, 4, size=k)
            if k >= 4:
                quads[:4] = np.arange(4)
            phis = quads * (0.5 * np.pi) + rng.uniform(-0.45, 0.45, size=k)
        else:
            # Asymmetric 4-cluster / arctan(0.5)-perturbed phases
            a0 = math.atan(0.5)
            anchors = np.array([a0, np.pi - a0, np.pi + a0, -a0])
            phis = np.array([anchors[i % 4] for i in range(k)]) + rng.uniform(-0.4, 0.4, size=k)

        phis = (phis - phis[0]) % (2.0 * np.pi)
        phis = np.where(phis > np.pi, phis - 2.0 * np.pi, phis)
        x0[1 : 1 + n_ang] = phis[1:]

        # Forced unequal weights
        w = sample_unequal_weights(k, rng, s)
        x0[1 + n_ang : p_start] = w

        # Coupling initialization P_{ab}
        full_phi = np.concatenate(([0.0], x0[1 : 1 + n_ang]))
        rand_p = (s % 5 == 4)
        for idx_p, (a, b) in enumerate(pair_idx):
            if rand_p:
                x0[p_start + idx_p] = rng.uniform(0.0, 1.0)
            else:
                c = math.cos(full_phi[b] - full_phi[a])
                if c > 0.25:
                    x0[p_start + idx_p] = rng.uniform(0.85, 1.0)
                elif c > -0.05:
                    x0[p_start + idx_p] = rng.uniform(0.25, 0.85)
                else:
                    x0[p_start + idx_p] = rng.uniform(0.0, 0.15)
        inits.append(x0)

    return inits


def eval_x(x, prob):
    _, phi, w, P = prob["unpack"](x)
    w = w / np.sum(w)
    phi = (phi - phi[0]) % (2.0 * np.pi)
    phi = np.where(phi > np.pi, phi - 2.0 * np.pi, phi)
    phi[0] = 0.0
    mu, max_eq, d_min, lam_inter, max_sep = eval_continuous(phi, w, P)
    return dict(
        mu=mu,
        max_eq=max_eq,
        d_min=d_min,
        lam_inter=lam_inter,
        max_sep=max_sep,
        phi=phi,
        w=w,
        P=P,
    )


def is_valid_sol(ev):
    return (
        ev["max_eq"] < 1e-6
        and ev["d_min"] > 1e-4
        and ev["lam_inter"] > 1e-4
        and ev["max_sep"] >= 0.15
        and float(np.min(ev["w"])) >= MIN_W - 1e-6
    )


def run_single_restart(x0, prob):
    bounds = prob["bounds"]
    eq_c = {"type": "eq", "fun": prob["eq_con"], "jac": prob["eq_jac"]}
    ineq_c = {"type": "ineq", "fun": prob["ineq_con"], "jac": prob["ineq_jac"]}

    # 1) Primary SLSQP
    res1 = minimize(
        prob["obj"],
        x0,
        jac=prob["obj_jac"],
        method="SLSQP",
        bounds=bounds,
        constraints=[eq_c, ineq_c],
        options={"maxiter": 300, "ftol": 1e-11},
    )
    ev1 = eval_x(res1.x, prob)
    if is_valid_sol(ev1) and ev1["mu"] > 0.685:
        return ev1, "SLSQP"

    # 2) Fallback: L-BFGS-B on smooth epigraph penalty (with analytic gradient)
    best_x = res1.x.copy()
    best_ev = ev1
    method_tag = "SLSQP"

    def pen_fg(x):
        return prob["penalty_val_and_grad"](x, rho_eq=300.0, rho_ineq=300.0)

    res_lbfgs = minimize(
        pen_fg,
        x0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 250, "ftol": 1e-12, "gtol": 1e-8},
    )
    res_pol = minimize(
        prob["obj"],
        res_lbfgs.x,
        jac=prob["obj_jac"],
        method="SLSQP",
        bounds=bounds,
        constraints=[eq_c, ineq_c],
        options={"maxiter": 300, "ftol": 1e-11},
    )
    ev_pol = eval_x(res_pol.x, prob)
    if is_valid_sol(ev_pol) and (not is_valid_sol(best_ev) or ev_pol["mu"] > best_ev["mu"]):
        best_ev = ev_pol
        best_x = res_pol.x.copy()
        method_tag = "L-BFGS-B+SLSQP"

    # 3) If still invalid or low mu, try Powell fallback + SLSQP polish
    if not is_valid_sol(best_ev) or best_ev["mu"] <= 0.685:
        lo_b = np.array([b[0] for b in bounds])
        hi_b = np.array([b[1] for b in bounds])

        def pen_powell(x):
            xc = np.clip(x, lo_b, hi_b)
            v, _ = prob["penalty_val_and_grad"](xc, rho_eq=300.0, rho_ineq=300.0)
            return v + 1e3 * float(np.sum((x - xc) ** 2))

        res_pow = minimize(
            pen_powell,
            np.clip(res_lbfgs.x, lo_b, hi_b),
            method="Powell",
            bounds=bounds,
            options={"maxiter": 60, "ftol": 1e-7, "xtol": 1e-7},
        )
        res_pol2 = minimize(
            prob["obj"],
            np.clip(res_pow.x, lo_b, hi_b),
            jac=prob["obj_jac"],
            method="SLSQP",
            bounds=bounds,
            constraints=[eq_c, ineq_c],
            options={"maxiter": 300, "ftol": 1e-11},
        )
        ev_pol2 = eval_x(res_pol2.x, prob)
        if is_valid_sol(ev_pol2) and (not is_valid_sol(best_ev) or ev_pol2["mu"] > best_ev["mu"]):
            best_ev = ev_pol2
            method_tag = "Powell+SLSQP"

    return best_ev, method_tag


def main():
    t_all = time.time()
    print(f"Running asym_p17.py: K={K_LIST}, {N_RESTARTS} restarts/k, min_w>={MIN_W}, threshold mu>{MU_REPORT_THRESH}")
    all_hits = []

    for k in K_LIST:
        t0 = time.time()
        prob = build_unr_evaluator(k, min_w=MIN_W)
        inits = sample_initial_points(k, prob, n_starts=N_RESTARTS)

        valid_count = 0
        best_ev = None
        best_method = ""
        k_hits = []

        for idx, x0 in enumerate(inits):
            ev, mtag = run_single_restart(x0, prob)
            if is_valid_sol(ev):
                valid_count += 1
                if best_ev is None or ev["mu"] > best_ev["mu"]:
                    best_ev = ev
                    best_method = mtag
                if ev["mu"] > MU_REPORT_THRESH:
                    k_hits.append((ev, mtag, idx))

        elapsed = time.time() - t0
        if best_ev is not None:
            w_span = float(np.max(best_ev["w"]) - np.min(best_ev["w"]))
            print(
                f"[k={k}] {elapsed:.1f}s | valid={valid_count}/{N_RESTARTS} | hits>{MU_REPORT_THRESH}: {len(k_hits)} | "
                f"best mu={best_ev['mu']:.8f} ({best_method}) | D_min={best_ev['d_min']:.6e} | "
                f"lam_inter={best_ev['lam_inter']:.6e} | max_eq={best_ev['max_eq']:.2e} | "
                f"min_w={np.min(best_ev['w']):.4f} span_w={w_span:.4f}"
            )
        else:
            print(f"[k={k}] {elapsed:.1f}s | valid=0/{N_RESTARTS}")

        # Deduplicate hits for reporting
        unique_hits = []
        for ev, mtag, r_idx in sorted(k_hits, key=lambda t: -t[0]["mu"]):
            is_dup = False
            for u_ev, _, _, cnt in unique_hits:
                if abs(ev["mu"] - u_ev["mu"]) < 1e-6 and np.max(np.abs(np.sort(ev["w"]) - np.sort(u_ev["w"]))) < 1e-4:
                    cnt[0] += 1
                    is_dup = True
                    break
            if not is_dup:
                unique_hits.append((ev, mtag, r_idx, [1]))

        for u_ev, mtag, r_idx, cnt in unique_hits:
            all_hits.append((k, u_ev, mtag, r_idx, cnt[0]))

    print("\n=== Solutions with mu_cont > 0.68745 ===")
    if not all_hits:
        print("None found.")
    else:
        for k, ev, mtag, r_idx, hits_cnt in sorted(all_hits, key=lambda t: -t[1]["mu"]):
            w_str = ", ".join(f"{val:.5f}" for val in ev["w"])
            phi_str = ", ".join(f"{val:.5f}" for val in ev["phi"])
            print(
                f"k={k} (restart #{r_idx}, hits={hits_cnt}, {mtag}): "
                f"mu_cont={ev['mu']:.8f}, D_min={ev['d_min']:.6e}, "
                f"lam_inter={ev['lam_inter']:.6e}, max_eq={ev['max_eq']:.3e}, "
                f"max_sep={ev['max_sep']:.4f}"
            )
            print(f"  w   = [{w_str}]")
            print(f"  phi = [{phi_str}]")
    print(f"\nTotal runtime: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
