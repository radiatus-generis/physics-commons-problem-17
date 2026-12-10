# p17 (`kuramoto-dense-graphs`) Submission

Verified submission package for **Dense Kuramoto networks that do not synchronize** (`kuramoto-dense-graphs`), constructing a simple graph $G$ ($n \le 4000$) and non-synchronous equilibrium phases $\theta$ that maximize the minimum-degree connectivity $\mu(G) = \delta(G) / (n - 1)$ subject to strict stability ($H_{\text{red}} \succ 0$).

## 1. Results Summary

- **Promoted Submission (`submission/graph.txt`, `submission/theta.txt`)**:
  - **Source Candidate**: `k8_n3999_d2752` (asymmetric unequal-weight $k=8$ split-4 continuum blowup `cont_k8_mu0.690386.json` with randomized degree-balanced expander realization, exact `w_act` SLSQP polish, integer edge-count search, and chord-Newton refinement)
  - **Graph (`submission/graph.txt`)**: $n = 3999$, `nonedges` format (`2` header lines + `2,414,345` non-edge pair lines = `2,414,347` total lines; `22,852,347` bytes; SHA-256 `1871ad58...`)
  - **Phases (`submission/theta.txt`)**: `3,999` phase lines (`80,890` bytes; SHA-256 `7106069a...`)
  - **Connectivity**: $\delta = 2752$, $\Delta = 2848$, **$\mu = 2752/3998 = 0.6883442$** (surpasses the $11/16 = 0.6875$ L1 milestone)
  - **Official `tests/check.py` Certificate (`valid: true`, `level: A`, `milestone: L1`, `score: 20.435`)**:
    - Refined centre: $\|\nabla V(\theta^*)\|_2 \le 4.10 \times 10^{-48}$, Newton move $= 9.0 \times 10^{-13} \le 10^{-4}$ (input $\|\nabla V(\theta_0)\|_2 = 1.32 \times 10^{-11}$, order parameter $|r| = 0.0319$)
    - Stability: $\lambda_{\min}(H_{\text{red}}) \ge \lambda_0 = 3.3440 \times 10^{-2}$ ($\lambda_{\min}$ estimate $6.6883 \times 10^{-2}$, shift $3.3442 \times 10^{-2}$, Higham rounding bound $1.80 \times 10^{-6}$, entry bound $4.00 \times 10^{-10}$)
    - Existence & Non-synchrony: unique strictly stable equilibrium within $r = 2.45 \times 10^{-46}$, $\text{sep} = \max_i d_{S^1}(\theta_i, \theta_0) = 3.047 \ge 0.1 + 2r$
    - Runtime: `2142s` (`RSI_CHECK_WORKERS=8`, records version `925e36fd4b7b`)
- **Prior Baseline Checkpoint (`scratch/best_checkpoints/submission_backup_k8_n3992_d2743/`)**:
  - $n = 3992$, $\delta = 2743$, $\Delta = 2744$, $\mu = 2743/3991 = 0.6872964$ (`L0`, `check.py` score `17.8690`)

## 2. Solver Pipeline

- [optimize_p17.py](optimize_p17.py): Circulant greedy/exchange and initial `Split4` search (baseline `n=3999`, `delta=2722`, `mu=2722/3998=0.680840`, `score=2.0582`).
- [proto_p17.py](proto_p17.py): Prototype $k$-cluster blowup solver with analytic Jacobians, balanced cluster graph realization, and `N<=400` `check.py` verifier.
- [push_p17.py](push_p17.py): Twisted-cycle $Z_m / D_m$ symmetry blowup solver with SLSQP + analytic Jacobians, $N \in [3968..4000]$ scan, Newton polish, and LAPACK stability check (`2740/3987 = 0.687234`, `2748/3999 = 0.687172`).
- [split4_p17.py](split4_p17.py) & [asym_p17.py](asym_p17.py): Split-4 quadrant and asymmetric epigraph searches (`mu_cont = 0.687444`).
- [exp_split4_push.py](exp_split4_push.py) & [diag_k9_and_stage_k8.py](diag_k9_and_stage_k8.py): Unrestricted $k \in \{8, 9, 10\}$ SLSQP epigraph searches breaking angle-pairing and opposite-quadrant constraints, producing the promoted `unr_k8_warm_13` ($N=3992$, $2743/3991$) realization and staging/verifying it before promotion.

## 3. Tools Used

- **Agentic Workflow**: Google Antigravity (`agy`) CLI with Gemini models for solver iteration, packaging, and audit workflows.
- **Numerical Stack**: Python 3 with NumPy and SciPy (`scipy.optimize`, `scipy.linalg`) for analytic-Jacobian SLSQP epigraph optimization, balanced graph realization, and Cholesky/Newton polishing.
- **Execution & Verification**: Linux compute engine VM execution, structural/stability verification and the official `kuramoto-dense-graphs` `tests/check.py` validation, and repository management via GitHub CLI (`gh`).

## 4. Contributor

Contributor: Demetrio Belenky | Independent researcher | | radiatus-generis | solver
