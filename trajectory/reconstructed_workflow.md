# Problem 17 (`kuramoto-dense-graphs`) — Reconstructed Workflow

**⚠️ RECONSTRUCTED, NOT AN ORIGINAL TRANSCRIPT.** The raw agent session transcripts (`transcript*.jsonl`) from the p17 runs were not retained across sessions. This document was reconstructed after the fact from the search scripts, the surviving run logs, and the repository history. It is not a verbatim record of the agent's reasoning or tool calls. Hostnames, user paths, and credentials were stripped (paths shown relative to the repo).**

Tools: Antigravity (`agy`) CLI with Gemini models driving Python/NumPy/SciPy search scripts; verification with the task's `tests/check.py`.

## Progression

| # | Stage (script) | Result (from logs) |
|---|---|---|
| 1 | `optimize_p17.py` — circulant greedy/exchange baseline, n=3999 | delta=2722, **mu=0.680840** (2722/3998), lmin=0.0089; `check.py`: valid, L0, score 2.0582 |
| 2 | `proto_p17.py` — k-cluster blowup prototype, analytic Jacobians, balanced cluster-graph realization, N<=400 `check.py` sanity | Prototype for later solvers (no standalone log survives) |
| 3 | `push_p17.py` — twisted-cycle Z_m/D_m blowup, SLSQP, N in [3968..4000] scan, Newton polish, LAPACK stability check | mu_cont=0.687416; best integer: 2748/3999 = 0.687172 (n=4000), 2740/3987 = 0.687234 (n=3988); N<=400 checks valid (L0) |
| 4 | `split4_p17.py` — split-4 quadrant search (lam_inter >= 2e-5) | mu_cont=0.687444 (8-cluster symmetric, equal weights 0.125) |
| 5 | `asym_p17.py` — asymmetric/unequal-weight epigraph search (K=[4,5,6,7,9], 60 restarts/k, target mu>0.68745) | Surviving log only covers k=4 (0/60 valid); log appears incomplete/interrupted |
| 6 | `exp_split4_push.py`, `diag_k9_and_stage_k8.py` — unrestricted k in {8,9,10} SLSQP | Staged k=8: n=3992, 2743/3991 = 0.687296 (L0, score 17.869). k=9 candidates (mu_cont~0.6888) realized at N=3990/3987 but failed basin-preserving Newton / stability (`basin_polish_k9.py`, `diag...`: 0 viable) |
| 7 | Continuum k=8 re-optimization (`scratch/progress.log`) | mu_cont=0.690386 (lam_inter=2e-5), then 0.689052 checkpoint |
| 8 | Discrete realization, n=3999 | delta=2751 (0.6880940, fast-verify PASS, score 19.8224); then **delta=2752, mu=2752/3998=0.6883442** |
| 9 | Verification of `k8_n3999_d2752` | Official `tests/check.py`: `valid: true, level A, milestone L1, score 20.435` (2588 s, 8 workers, records_version 925e36fd4b7b) |

## Final certificate (sanitized log excerpt)

```
[verifier-p17] Fast-verify PASS: k8_n3999_d2752 (349.8s)
  n=3999, delta=2752, Delta=2848, mu=2752/3998=0.6883442 (L1, check.py_score=20.4350)
  |r|=0.03191, |grad0|_2=1.315e-11, move=2.267e-12, lam_est=6.688e-2, lam0=3.344e-2 (dB=1.80e-6), exist_ok=True, sep=3.0467
[verifier-p17] Official tests/check.py PASS (2588s, RSI_CHECK_WORKERS=8)
  {"valid": true, "level": "A", "milestone": "L1", "score": 20.435, "mu": "2752/3998", "n": 3999, "delta": 2752, "records_version": "925e36fd4b7b"}
  lam_min(H_red) >= 3.3440e-02, |grad| <= 4.10e-48, move 9.0e-13, r=2.45e-46, sep=3.047
Promoted artifacts (submission/): graph.txt sha256 1871ad582fd72fc081bcf19192eb00763d82cf98b1c18d7739ba7a08131ecd34
                                   theta.txt sha256 7106069af87b83bf56fbedd1becc4c6253a3387e037a6bf09b9a3a35b98ade76
```

## Caveats
- Some intermediate logs (`*.log`) are gitignored and some scripts have no surviving log; table entries without logs are inferred from script purpose and README.
- Stage 7's checkpoints are in `scratch/` (not published). Exact ordering of stages 6–8 is inferred from file timestamps and `progress.log`.
