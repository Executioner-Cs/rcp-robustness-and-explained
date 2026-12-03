# Methods

This document is the final account of what this project ran, how it ran, and what it did not run. The rules come from [PROTOCOL.md](PROTOCOL.md), which was frozen (tag `protocol-freeze`, 2026-12-02 14:02Z; see deviation 10 on the release record) before any validation or held-out analysis. The rubric answers had been downloaded about 7 hours earlier for an unrelated coverage check and were read only for column names and id coverage (PROTOCOL deviation 6). [references/research_design.md](references/research_design.md) is kept byte-identical as the dated record of the provisional design and of the thresholds it fixed in advance.

## Inputs

- **Method.** Schmidt, Crisostomi, Lassance and Reimers, *Rubric-Calibrated Preferences* (arXiv:2609.35739, v1). Cohere's code is used at commit `7ca1241` (`upstream-commit.txt`).
- **Data.**
  - The RCP NanoBEIR release at revision `cb6c981c80a70b6a46f8b7ba3a60206a9fab5d8e`.
  - Reranker runs and tournament scores come from `provenance/runs`. Rubric answers come from `provenance/judge_criteria`. Item parameters come from `provenance/item_params.qwen35.json`.
  - `load_task` checks the SHA-256 of every file it reads (`DATA_SHA256` in `src/pipeline.py`).
- **BRIGHT gold ids** for TheoremQA Theorems come from `xlangai/BRIGHT` at `a75a0eb4` (hub) and `2f6b290f` (later).
- **Software.** Python 3.13.2, NumPy 2.5.5, SciPy 1.18.1 and pandas 3.1.1 on CPU. Every pinned package is in `requirements-lock.txt`.

## What was run

| Part | Question | Code | Seeds | Size |
|---|---|---|---|---|
| Release checks | Do the released tables reproduce? | upstream `experiments/run_all.py` | none | 1,171 values |
| TheoremQA | Does the documented deviation come from later gold ids? | `experiments/theoremqa_gold_ids.py` | none | 28 values |
| Conditional refit | Is the released per-query calibration at its optimum? | `experiments/released_calibration_discrepancy.py` | none | 150 queries |
| Development thinning | How do results move when judgments are removed? | `experiments/development_thinning.py` | 20261128 | 200 replicates × 2 designs × 2 tasks |
| Development bootstrap | Fixed against refitted calibration variance | `experiments/pooled_joint_bootstrap.py` | 20261129 | 30 replicates |
| Variance approximation | Does the proposed shortcut predict thinning variance? | `experiments/phase_validation.py` | 20261128 | 200 replicates, 500 Monte Carlo batches |
| A3 coverage | Do 95% query-bootstrap intervals cover the truth? | `experiments/synthetic_coverage_formal.py` | 20261205 | 200 datasets × 100 replicates |
| B4 RQ1 | Window-resampling share λ, SD_E, P_flip, budget scaling | `experiments/protocol_evidence.py` | PROTOCOL B3 | 200 per estimator and budget |
| B5 RQ2 | Removal mechanisms at matched budget | `experiments/protocol_removal.py` | PROTOCOL B3 | 200 per design and mechanism |
| B6 RQ3 | Variance ratio κ under joint refits | `experiments/protocol_kappa.py` | PROTOCOL B3 | 1,000 replicates; nested 50 × 50 |

Decision endpoints (paired-t separation, Holm, |t| bands, tie changes, Kendall τ-b) are in `src/endpoints.py`. `scripts/protocol_report.py` applies the frozen verdict rules to the saved results.

## Checks on the code

- **Equivalence.** With the development settings, the protocol modules reproduce the archived development results exactly: 36 of 36 arrays (`scripts/verify_protocol_equivalence.py`).
- **Synthetic coverage script.** With the pilot's seed and sizes it reproduces the archived 10 × 20 pilot exactly.
- **Removal mechanisms.** Tests show matched window budgets, whole windows, determinism, and correct selection direction (`tests/test_missingness.py`).
- **Full development rerun.** Every development experiment was rerun from the committed code (`scripts/compare_results.py`). The outcome is reported under Results.

## Pre-specification

The threshold used to judge the variance approximation was committed before the result it judges:

- The ratio band [0.8, 1.25] (RD §11) first appears in private commit `cd0ccea` (2026-11-27 06:13 −0700).
- The phase-validation result it judges was committed in `d514d50` (13:54 the same day).
- Lines 1–368 of the design are unchanged since `cd0ccea`.

The private history is not public, so these timestamps rest on the author's record. The protocol freeze for the validation and held-out runs was published as a GitHub release at 2026-12-02T14:02:35Z. That server timestamp was lost when the repository was recreated on 2026-12-03 (deviation 10). What remains is the tag's own date and the PROTOCOL.md SHA-256 recorded in the release notes. The download timing of their rubric answers rests on local records and session logs (deviation 6).

## Corrections to the provisional design

`references/research_design.md` is preserved unchanged. Read it with these corrections:

- **l.5:** the working title says "Biased Judgment Evidence". No bias in the judgments was found or claimed. The removal mechanisms are designed stress tests.
- **l.21:** "the paper's CAL-B replicate … was not found". Upstream states that the CAL-B and CAL-C gains are not in the public datasets (`experiments/README.md`, line 78).
- **l.12, 13, 180, 239, 574:** "approved by the user", "user decision" and "user's REPL" refer to the project author's decisions and local runs.
- **§8, §13, §14:** some hypotheses, thresholds and stop rules are superseded by PROTOCOL.md section B, which fixed the final versions. Items not run are listed below.

## Not run, with reasons

See PROTOCOL.md B9:

- V2′ design regeneration
- regime T
- new judging
- TREC-DL and ViDoRe
- the optional correction
- candidate subsampling
- human-agreement validity
- BRIGHT transfer
- κ at reduced budgets

## Deviations

PROTOCOL.md lists every deviation with its reason. In brief:

1. The archived pilot outputs predate the tightened calibration, and differ by at most 10⁻⁷ points.
2. The freeze was tagged before the full development rerun finished.
3. NanoArguAna rubric answers outside the evaluation pool are dropped.
4. The rubric schedule uses the judged pool size.
5. κ is computed in parallel parts with identical results. The serial run it replaced was stopped before writing output, so its 96 replicates could not be compared directly.
6. The rubric answers were downloaded before the freeze, for an unrelated coverage check. They were read only for column names and id coverage.
7. The realized H1a budgets are about 0.240, 0.499 and 0.760, not the nominal 0.25, 0.5 and 0.75. Python rounds halves to even.
8. The removal mechanism is described more precisely. Windows are drawn by weighted successive sampling, so inclusion is not exactly proportional to exp(s·z). The code is unchanged.
9. Hardening after the audit, with no change to any output.
10. The repository was recreated on 2026-12-03 to remove commit-message trailers. The original freeze release timestamp was lost in the process.

## Results

Headline numbers below are ledger entries in [CLAIMS.md](CLAIMS.md), each traced to its source file and SHA-256. The remaining numbers come from the same result files, through `reports/*_report.json` and `reports/audit_sensitivity.json`.

- **Full development rerun.**
  - 22 result files were compared and 17 are identical.
  - Four pilot files differ by at most 10⁻⁷ points (deviation 1).
  - In one file, the only differing values are wall-clock seconds stored inside a diagnostics array.
  - Every scientific value reproduces.
- **A3, synthetic coverage.**
  - Mean coverage of nominal 95% intervals is 93.9% for fixed gains and 93.8% for joint refits. The Monte Carlo 95% intervals are [92.9%, 94.9%] and [92.8%, 94.9%]. Both means are inside [92.5%, 97.5%], which is pre-specified outcome 1.
  - Both branches cover slightly below nominal, so the shortfall is a property of a 50-query bootstrap rather than of fixed gains.
  - In each branch, 18 of 91 pairs fall individually below 92.5%.
  - All 20,200 fits converged, with no boundary solutions.
- **Validation and held-out runs.** Full tables are in [reports/VALIDATION.md](reports/VALIDATION.md) and [reports/HELD-OUT.md](reports/HELD-OUT.md).
  - **RQ1.**
    - λ is negligible on all 10 tasks (maximum 1.5%), estimated from window-resampling replicates (V1). No new judging was done.
    - Holm-adjusted separation status changed for up to 8 near-threshold pairs per task, with a maximum flip probability of 0.45.
    - H1b is supported on all 10. No pair with |t| ≥ 3 changed sign in any window-resampling replicate. On NanoArguAna and NanoTouche2020 no pair changed sign at all, so H1b holds there trivially. Given λ ≤ 1.5%, H1b adds little independent evidence.
    - Under the frozen rule, H1a is falsified on 1 of 4 validation tasks and 5 of 6 held-out tasks, with median slopes between −0.91 and −1.05.
    - These counts are not robust. With the realized budgets and Monte Carlo error both included, they become 1 of 4 and 3 of 6, and the remaining departures are almost all flatter than −1 (reports/SENSITIVITY.md, post-hoc).
  - **RQ2.**
    - H2c is supported for every task, design and strength.
    - H2a is not supported for any. M1 shifts have a per-task median of 0.02–0.14 points (0.03–0.14 at s=2) and reach at most 0.40 for one pair. M2 shifts reach a per-task median of 0.55 and at most 1.75 for one pair.
    - RD §16.4 (l.471–473, l.484–485) notes that bias under covariate-dependent removal can reflect finite-sample MAP and prior effects as well as misspecification. This study does not separate the two.
    - No Holm-separated pair reversed under any mechanism. This endpoint had little room to fail: Holm-separated pairs led by at least 3.29 points, and no replicate moved any pair by more than 1.96 points.
    - Strict reversals among all pairs, mostly near-ties, were pre-specified for reporting (RD l.167). They reach up to 6.9 per replicate (reports/SENSITIVITY.md).
  - **RQ3.**
    - Validation: all 91 pairs negligible in 6 of 7 tasks and in the suite mean. NanoTouche2020 has 22 inconclusive and none different.
    - Held-out: all 91 pairs negligible in 12 of 13 tasks and in the suite mean. With about 5,000 rubric answers per query, fixed and refitted bootstrap draws correlate almost perfectly (the median per scope is at least 0.999), so this null was expected at full budget. NanoTouche2020 has 82 negligible, 9 inconclusive and none different. Monte Carlo SE met the quarter-half-width rule for every task-level pair and for 90 of 91 suite-mean pairs.

## Limitations

- **Judge and Stage A.** One judge model throughout. Stage A tournament scores are held fixed everywhere. λ is a share of window-resampling variance in the released Stage B evidence. It does not measure judge error, judge bias or Stage A noise, and nothing here establishes agreement with human judgment.
- **H1a interval.** It reflects query uncertainty but not the Monte Carlo error of the 200 replicates per budget, so small departures from −1 can be flagged.
- **Score-dependent removal.** The M1 result shows sensitivity to how judgments go missing. It does not show that real judging is biased.
- **κ.**
  - It is estimated at the full judging budget only.
  - The fixed branch is this project's pooled joint fit. On 13 tasks it matches the released item parameters to within 0.002. Those parameters were fit on all 13 tasks, so they are in-sample for the held-out tasks.
  - Item parameters depend on which tasks are pooled. The 7-task and 13-task fits shift NanoTouche2020 contrasts by up to 0.50 points, and the query bootstrap does not capture this.
  - The nested interval uses 50 outer samples of 50 inner replicates. The Monte Carlo rule checks the main estimate, not the interval endpoints.
- **Pre-specification records.** The development pre-specification rests on private commit timestamps. The freeze for the confirmatory runs rests on the tag date, because the original release timestamp was lost when the repository was recreated (deviation 10). Its rubric answers were downloaded before the freeze (deviation 6).
- **Descriptive outputs.** Some descriptive outputs named in the provisional design are not reported: Kendall τ-b, unadjusted separation, |t| bands, and the per-pair A3 coverage distribution. They are computed by `src/endpoints.py` but were not part of the frozen verdicts.
- **Prior art.** The κ question is the classic two-step estimation problem (Murphy and Topel 1985). Missing-judgment evaluation has its own literature (infAP; Sakai 2007). The paper's App. C.4 already reports no separated reversal under budget replays.
