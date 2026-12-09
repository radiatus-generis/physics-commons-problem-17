#!/usr/bin/env python3
import math, subprocess, time
import numpy as np
from pathlib import Path
from scipy.optimize import minimize

WORK = Path.home() / "openphysics-submissions" / "p17-work"
SUB = WORK / "submission"
CHECK = WORK / "task_pkg" / "tasks" / "kuramoto-dense-graphs" / "tests" / "check.py"

def best_circulant(n=3999):
    m = np.arange(1, n // 2 + 1)[:, None]
    d = np.arange(1, n // 2 + 1)[None, :]
    ang_d = 2.0 * np.pi * d[0] / n
    cos_d = np.cos(ang_d)
    # H eigenvalue contribution of distance d for mode m: 2 * cos(2pi d/n) * (1 - cos(2pi m d/n))
    M = 2.0 * cos_d[None, :] * (1.0 - np.cos(2.0 * np.pi * m * d / n))
    S = set()
    eigs = np.zeros(n // 2)
    # Greedy + exchange search maximizing |S| subject to min(eigs) > 2e-3
    order = np.argsort(-cos_d)
    for idx in order:
        if cos_d[idx] <= 0:
            break
        S.add(int(idx + 1))
        eigs += M[:, idx]
    # Add negative-cosine chords near d ~ n/2 while keeping min(eigs) > 2e-3
    neg_order = [i for i in np.argsort(-cos_d) if cos_d[i] <= 0]
    for idx in neg_order:
        cand = eigs + M[:, idx]
        if np.min(cand) > 2e-3:
            S.add(int(idx + 1))
            eigs = cand
    # Swap-in 2 negative chords for 1 positive chord to raise |S|
    improved = True
    while improved:
        improved = False
        in_list = sorted(S)
        out_list = [d_i for d_i in range(1, n // 2 + 1) if d_i not in S]
        for rem in reversed(in_list):
            base = eigs - M[:, rem - 1]
            added = []
            cur = base
            for cand_d in out_list:
                nxt = cur + M[:, cand_d - 1]
                if np.min(nxt) > 2e-3:
                    cur = nxt
                    added.append(cand_d)
                    if len(added) == 2:
                        break
            if len(added) >= 2:
                S.remove(rem)
                for a in added:
                    S.add(a)
                eigs = cur
                improved = True
                break
    theta = (2.0 * np.pi * np.arange(n)) / n
    nonedges = []
    for i in range(n):
        for j in range(i + 1, n):
            dist = min(j - i, n - (j - i))
            if dist not in S:
                nonedges.append((i, j))
    delta = 2 * len(S)
    return n, delta, nonedges, theta, float(np.min(eigs))
def realize_cluster_graph(sizes, P_mat, phi_c):
    K = len(sizes)
    n = int(sum(sizes))
    offsets = np.cumsum([0] + list(sizes))
    adj = np.zeros((n, n), dtype=np.uint8)
    theta = np.zeros(n, dtype=np.float64)
    for a in range(K):
        na = sizes[a]
        theta[offsets[a]:offsets[a+1]] = phi_c[a]
        deg_a = int(round(P_mat[a, a] * (na - 1)))
        if deg_a >= na - 1:
            for u in range(na):
                for v in range(u + 1, na):
                    adj[offsets[a]+u, offsets[a]+v] = adj[offsets[a]+v, offsets[a]+u] = 1
        elif deg_a > 0:
            half = deg_a // 2
            for u in range(na):
                for step in range(1, half + 1):
                    v = (u + step) % na
                    adj[offsets[a]+u, offsets[a]+v] = adj[offsets[a]+v, offsets[a]+u] = 1
                if deg_a % 2 == 1 and na % 2 == 0:
                    v = (u + na // 2) % na
                    adj[offsets[a]+u, offsets[a]+v] = adj[offsets[a]+v, offsets[a]+u] = 1
        for b in range(a + 1, K):
            nb = sizes[b]
            p = float(np.clip(P_mat[a, b], 0.0, 1.0))
            total_e = int(round(p * na * nb))
            if total_e <= 0:
                continue
            if total_e >= na * nb:
                adj[offsets[a]:offsets[a+1], offsets[b]:offsets[b+1]] = 1
                adj[offsets[b]:offsets[b+1], offsets[a]:offsets[a+1]] = 1
            else:
                # Quasi-regular bipartite realization minimizing degree spread
                deg_u = np.full(na, total_e // na, dtype=int)
                deg_u[:total_e % na] += 1
                rem_v = np.full(nb, total_e // nb, dtype=int)
                rem_v[:total_e % nb] += 1
                for u in np.argsort(-deg_u):
                    k_u = deg_u[u]
                    if k_u > 0:
                        chosen = np.argpartition(-rem_v, k_u - 1)[:k_u]
                        for v in chosen:
                            adj[offsets[a]+u, offsets[b]+v] = 1
                            adj[offsets[b]+v, offsets[a]+u] = 1
                            rem_v[v] -= 1
    # Newton refinement on theta[1:] holding theta[0] = 0
    theta = (theta - theta[0]) % (2.0 * np.pi)
    theta = np.where(theta > np.pi, theta - 2.0 * np.pi, theta)
    for _ in range(12):
        diff = theta[None, :] - theta[:, None]
        S_mat = adj * np.sin(diff)
        grad = S_mat.sum(axis=1)
        if np.max(np.abs(grad[1:])) < 1e-14:
            break
        W = adj * np.cos(diff)
        H = np.diag(W.sum(axis=1)) - W
        try:
            step = np.linalg.solve(H[1:, 1:], grad[1:])
        except np.linalg.LinAlgError:
            break
        if np.max(np.abs(step)) > 5e-5:
            break
        theta[1:] += step
    diff = theta[None, :] - theta[:, None]
    W = adj * np.cos(diff)
    H = np.diag(W.sum(axis=1)) - W
    lmin = float(np.linalg.eigvalsh(H[1:, 1:])[0])
    delta = int(adj.sum(axis=1).min())
    nonedges = [(int(i), int(j)) for i in range(n) for j in range(i + 1, n) if adj[i, j] == 0]
    return n, delta, nonedges, theta, lmin
def search_split4(n_target=3988):
    # Split 4-cluster template: clusters 0..5 with symmetric pairing
    # phi = [0, a, b, pi, -b, -a]
    best = None
    for seed in range(25):
        rng = np.random.default_rng(100 + seed)
        # x = [a, b, w0, w1, w2, p01, p02, p11, p12, p14, p15, p22, p23, p24]
        x0 = np.array([
            1.42 + rng.uniform(-0.08, 0.08),
            1.72 + rng.uniform(-0.08, 0.08),
            0.14 + rng.uniform(-0.02, 0.02),
            0.18 + rng.uniform(-0.02, 0.02),
            0.18 + rng.uniform(-0.02, 0.02),
            0.95, 0.45, 0.98, 0.95, 0.15, 0.05, 0.98, 0.45, 0.15
        ])
        bounds = [(0.5, 1.56), (1.58, 2.6)] + [(0.05, 0.35)]*3 + [(0.0, 1.0)]*9
        def unpack(x):
            a, b, w0, w1, w2 = x[:5]
            w = np.array([w0, w1, w2, w0, w1, w2])
            w /= w.sum()
            phi = np.array([0.0, a, b, np.pi, -b, -a])
            p01, p02, p11, p12, p14, p15, p22, p23, p24 = x[5:]
            P = np.array([
                [1.0, p01, p02, 0.0, p02, p01],
                [p01, p11, p12, p23, p14, p15],
                [p02, p12, p22, p23, p24, p14],
                [0.0, p23, p23, 1.0, p23, p23],
                [p02, p14, p24, p23, p22, p12],
                [p01, p15, p14, p23, p12, p11],
            ])
            return phi, w, P

        def obj(x):
            _, w, P = unpack(x)
            degs = P @ w
            return -float(np.min(degs))

        def eq_con(x):
            phi, w, P = unpack(x)
            diff = phi[None, :] - phi[:, None]
            return (P * np.sin(diff)) @ w

        def ineq_con(x):
            phi, w, P = unpack(x)
            diff = phi[None, :] - phi[:, None]
            W = P * np.cos(diff)
            # Intra-cluster stability + reduced cluster Hessian stability
            intra = (W @ w) - 0.02
            H_c = np.diag(W @ w) - W * w[None, :]
            # Symmetrize via sqrt(w)
            sw = np.sqrt(w)
            H_sym = np.diag(W @ w) - (sw[:, None] * W * sw[None, :])
            ev = np.linalg.eigvalsh(H_sym)[1] - 0.005
            return np.append(intra, ev)

        res = minimize(obj, x0, method="SLSQP", bounds=bounds,
                       constraints=[{"type": "eq", "fun": eq_con}, {"type": "ineq", "fun": ineq_con}],
                       options={"maxiter": 400, "ftol": 1e-11})
        if res.success and np.min(ineq_con(res.x)) > 0 and np.max(np.abs(eq_con(res.x))) < 1e-7:
            mu_cont = -res.fun
            if best is None or mu_cont > best[0]:
                best = (mu_cont, unpack(res.x))
    return best

def write_and_check(n, delta, nonedges, theta):
    SUB.mkdir(parents=True, exist_ok=True)
    with open(SUB / "graph.txt", "w") as f:
        f.write(f"n {n}\nnonedges\n")
        for u, v in nonedges:
            f.write(f"{u} {v}\n")
    with open(SUB / "theta.txt", "w") as f:
        for t in theta:
            f.write(f"{t:.17g}\n")
    resp = subprocess.run(["python3", str(CHECK), str(SUB)], capture_output=True, text=True)
    print(f"[CHECK] {resp.stdout.strip()}", flush=True)

def main():
    t0 = time.time()
    n, delta, nonedges, theta, lmin = best_circulant(3999)
    print(f"[Circulant {time.time()-t0:.1f}s] n={n}, delta={delta}, mu={delta/(n-1):.6f}, lmin={lmin:.4f}", flush=True)
    write_and_check(n, delta, nonedges, theta)

    best_s4 = search_split4(3988)
    if best_s4:
        mu_c, (phi, w, P) = best_s4
        sizes = np.maximum(1, np.round(w * 3988).astype(int))
        sizes[0] += 3988 - int(sizes.sum())
        n2, d2, ne2, th2, lm2 = realize_cluster_graph(sizes, P, phi)
        print(f"[Split4 {time.time()-t0:.1f}s] n={n2}, delta={d2}, mu={d2/(n2-1):.6f}, lmin={lm2:.5f}", flush=True)
        if lm2 > 1e-4 and d2 / (n2 - 1) > delta / (n - 1):
            write_and_check(n2, d2, ne2, th2)

if __name__ == "__main__":
    main()
