# p17 (`kuramoto-dense-graphs`) Submission

Verified submission package for **Dense Kuramoto networks that do not synchronize** (`kuramoto-dense-graphs`), constructing a simple graph $G$ ($n \le 4000$) and non-synchronous equilibrium phases $\theta$ that maximize the minimum-degree connectivity $\mu(G) = \delta(G) / (n - 1)$ subject to strict stability ($H_{\text{red}} \succ 0$).

## 1. Results Summary

- **Promoted Submission (`submission/graph.txt`, `submission/theta.txt`)**:
  - **Source Candidate**: `unr_k8_warm_13` ($k=8$ unrestricted cluster blowup, `mu_cont = 0.687472`, `lam_inter = 1.00e-05`)
  - **Graph (`submission/graph.txt`)**: $n = 3992$, `nonedges` format (`2` header lines + `2,490,232` non-edge pair lines = `2,490,234` total lines; `23,517,556` bytes)
  - **Phases (`submission/theta.txt`)**: `3,992` phase lines (`79,940` bytes)
  - **Connectivity**: $\delta = 2743$, $\Delta = 2744$, **$\mu = 2743/3991 = 0.687296$**
  - **Equilibrium & Stability**:
    - $\|\nabla V(\theta)\|_\infty = 8.53 \times 10^{-12}$ (`||grad||_2 = 2.390e-10`)
    - $\text{sep} = \max_i d_{S^1}(\theta_i, \theta_0) = 3.1416$
    - `PD(H_red - 1e-4*I) = True`, $\lambda_0 = 6.466 \times 10^{-3}$, $16 \|\nabla V\|_2 \Delta < \lambda_0^2 = \text{True}$
- **Scaled $N \le 400$ `check.py` Sanity Check**:
  - $n = 400$, $\delta = 273$, $\mu = 0.684211$ → `valid: true`, `milestone: L0`, `score: 10.3116`

## 2. Solver Pipeline

- [optimize_p17.py](optimize_p17.py): Circulant greedy/exchange and initial `Split4` search (baseline `n=3999`, `delta=2722`, `mu=2722/3998=0.680840`, `score=2.0582`).
- [proto_p17.py](proto_p17.py): Prototype $k$-cluster blowup solver with analytic Jacobians, balanced cluster graph realization, and `N<=400` `check.py` verifier.
- [push_p17.py](push_p17.py): Twisted-cycle $Z_m / D_m$ symmetry blowup solver with SLSQP + analytic Jacobians, $N \in [3968..4000]$ scan, Newton polish, and LAPACK stability check (`2740/3987 = 0.687234`, `2748/3999 = 0.687172`).
- [split4_p17.py](split4_p17.py) & [asym_p17.py](asym_p17.py): Split-4 quadrant and asymmetric epigraph searches (`mu_cont = 0.687444`).
- [exp_split4_push.py](exp_split4_push.py) & [diag_k9_and_stage_k8.py](diag_k9_and_stage_k8.py): Unrestricted $k \in \{8, 9, 10\}$ SLSQP epigraph searches breaking angle-pairing and opposite-quadrant constraints, producing the promoted `unr_k8_warm_13` ($N=3992$, $2743/3991$) realization and staging/verifying it before promotion.

## 3. Tools Used

- **Agentic Workflow**: Google Antigravity (`agy`) CLI with Gemini models for solver iteration, packaging, and audit workflows.
- **Numerical Stack**: Python 3 with NumPy and SciPy (`scipy.optimize`, `scipy.linalg`) for analytic-Jacobian SLSQP epigraph optimization, balanced graph realization, and Cholesky/Newton polishing.
- **Execution & Verification**: Linux compute engine VM execution, structural/stability verification and `task_pkg/tasks/kuramoto-dense-graphs/tests/check.py` validation, and repository management via GitHub CLI (`gh`).

## 4. Contributor

Contributor: Demetrio Belenky | Independent researcher | radiatus-generis | solver
