# Protocol

This protocol finalises the provisional decisions in [references/research_design.md](references/research_design.md) (RD). Each section is committed before the run it governs, and the Git history records the order. Once a section is committed, its rules are not changed after results are seen. Any departure is logged under Deviations with its reason.

## A3. Synthetic coverage of query-bootstrap intervals

Committed 2026-12-02, before the formal run. Implements RD §11 step 2 (l.215), which was previously run only as a 10 × 20 pilot (`experiments/synthetic_coverage.py`, seed 20261130).

**Question.** In a synthetic population with known truth, do 95% intervals for a reranker-pair contrast cover the true contrast at the nominal rate when the bootstrap (a) holds the calibration fixed (the paper's fixed-gain bootstrap, App. B.3) or (b) refits the joint calibration in every replicate?

**Design**, unchanged from the pilot except for size and seed:

- **Population:** the 50 NanoFiQA2018Retrieval queries. The generating parameters are the full-evidence joint fit saved in `results/fiqa/joint_bootstrap_pilot.npz`. The true contrast is the population mean of the oracle contrasts.
- **Datasets:** each synthetic dataset draws 50 queries with replacement and generates fresh rubric answers from the generating parameters. It is then fitted from a neutral start.
- **Intervals:** centred on the dataset estimate, half-width 1.959964 × bootstrap SD (ddof = 1). The query bootstrap resamples the realised dataset's queries and draws no fresh answers.
- **Seed** 20261205. **Outer datasets** 200. **Bootstrap replicates** per dataset 100. **Nominal level** 0.95.
- **Script:** `experiments/synthetic_coverage_formal.py`, run in parts over outer indices and merged. Each outer dataset's draws are generated up front, so the split into parts does not change any result.

**Primary metric.** For each branch, the mean coverage over 200 datasets × 91 model pairs. The per-pair coverage distribution and the count of pairs below 0.925 are also reported.

**Acceptance rule.** A branch is called calibrated when its mean coverage lies in [0.925, 0.975] (Bradley's liberal criterion: Bradley, J. V. (1978). Robustness? *British Journal of Mathematical and Statistical Psychology*, 31, 144–152).

**Interpretation**, fixed before the run:

1. Both branches within the band: no evidence that holding the calibration fixed undercovers in this setting. This is consistent with the paper's fixed-gain bootstrap.
2. Fixed branch below 0.925 and refit branch within the band: holding the calibration fixed undercovers in this setting.
3. Refit branch outside the band: the refit bootstrap is not a valid reference here, and no comparison is drawn.
4. Any other pattern is reported as observed, without a directional conclusion.

**Scope.** One synthetic population built from one task, with independent answers within windows and a correctly specified model. The result is evidence about the method under these conditions, not about real judge behaviour.

## B. Frozen protocol for the validation and held-out runs

Committed and tagged `protocol-freeze` before any validation or held-out rubric answers (`judge_criteria`) were downloaded. *[Added 2026-12-03: this sentence is incorrect. The files were downloaded earlier and read only for column names and id coverage. See deviation 6.]* Everything below is fixed. Later commits may add only (a) data hashes for newly downloaded files, (b) result exports and reports, and (c) logged deviations.

### B1. Tasks and data access

- **Split** (RD §10, l.187–196, reproduced from seed 20261127 with numpy 2.5.5):
  - Validation: NanoDBPediaRetrieval, NanoArguAnaRetrieval, NanoMSMARCORetrieval, NanoTouche2020Retrieval.
  - Held-out: NanoClimateFeverRetrieval, NanoQuoraRetrieval, NanoNQRetrieval, NanoSCIDOCSRetrieval, NanoSciFactRetrieval, NanoHotpotQARetrieval.
  - Task position below means the order in these lists.
- **Validation answers** are downloaded only after this section is tagged.
- **Held-out answers** are downloaded only after the validation run and its report are committed.
- Each downloaded file's SHA-256 is added to `DATA_SHA256` in `src/pipeline.py` in the commit that first uses it.
- Reranker runs and tournament scores for all 13 tasks were already public and were used in the release-2 reproduction (RD l.198). Only the rubric answers are new to these runs.
- **Task sizes differ.** NanoTouche2020Retrieval has 49 queries, and ArguAna pools exclude self-documents. Every module handles per-task query counts.

### B2. Code

The analyses run the protocol modules at the tagged commit:

- `experiments/protocol_evidence.py` (RQ1)
- `experiments/protocol_removal.py` (RQ2)
- `experiments/protocol_kappa.py` (RQ3)
- `src/endpoints.py` (§9 endpoints)

Run with the development settings, each module reproduces the archived development results exactly (`scripts/verify_protocol_equivalence.py`). Any change to analysis code after the tag is a deviation, logged with its diff and reason.

### B3. Seeds

- Validation base seed **20261203**; held-out base seed **20261204**.
- Per task: evidence seed = base + task position; removal seed = base + 100 + task position.
- RQ3: main bootstrap seed = base + 200; nested interval seed = base + 300.

### B4. RQ1: evidence variance (RD E-A, E-B, H1a, H1b; §6.1)

- **Estimator.** V1, the phase-stratified window bootstrap, is primary, with B = 200 per task. It was selected on synthetic data: V1 kept its variance under within-window dependence, where V2 and V3 recovered only 27–28% of the reference variance (development synthetic validation, seed 20261127; `results/synthetic/dependent.npz`). V2 (B = 200) is reported as a cross-check.
- **Reported per pair:**
  - SD_E = √(Σ_j v_j / n²) and SD_E / |Δ̂|
  - λ = mean_j v_j / σ²_D, with a 95% query-bootstrap interval (1,000 draws)
  - P_flip: the sign change, the change of Holm-adjusted separation status, and either one
- **λ verdict per task.**
  - *Negligible* if the 95% upper bound of λ is below 0.09 for at least 90% of pairs (RD l.331).
  - *Allocator reconsideration* if any pair has a point estimate λ ≥ 0.33 (RD l.332).
  - Otherwise *not negligible*.
- **H1a (budget scaling).**
  - V1 at 25%, 50% and 75% of each phase's windows (B = 200 each) and at 100%.
  - Per pair: the slope of log evidence variance on log budget, with a 95% query-bootstrap interval.
  - H1a is *falsified for a task* if more than 10% of pairs have an interval that excludes −1. About 5% is expected by chance.
- **H1b.**
  - *Supported* if the largest sign-flip probability among pairs with full-evidence |t| ≥ 3 is at most 0.01, and at least 90% of all sign flips occur in pairs with |t| < 2.
  - Otherwise *not supported*.

### B5. RQ2: removal mechanisms at matched budget (RD §7, E-D, H2a–H2c)

- **Designs:** D-P1thin (50% of phase 1, no phase 2) and D-P2thin (all of phase 1, 50% of phase 2). Each is compared with its same-design full-evidence reference (RD §5.3).
- **Mechanisms** (`src/sampling.sample_phase_calls_weighted`). Windows are kept with probability proportional to exp(s · z), drawn as Gumbel top-k within query and phase, with exactly the M0 window counts.
  - **M0:** s = 0.
  - **M1:** z = the window's mean tournament score, standardised within query and phase.
  - **M2 (stress test):** z = the window's share of passed rubric answers.
  - Strengths for M1 and M2: **s ∈ {1, 2}** (odds ratios of about 2.7 and 7.4 per standard deviation of z). They were chosen from the development trial (`experiments/missingness_trial.py`, seed 20261202, 20 replicates on FEVER and NFCorpus) before this freeze.
    - Both strengths gave graded, finite effects.
    - The share of documents left without a retained placement stayed within 2.3 points of M0 (largest difference 2.24 points).
    - The trial only checks the code and these settings. Its numbers are not reported as results.
- **Replication.** R = 200 replicates. All mechanisms share replicate seeds, so differences from M0 are paired.
- **Reported:**
  - bias against the reference, SD, RMSE and bias Monte Carlo SE
  - paired difference from M0 and its z-score
  - §9 endpoints
  - share of pool documents without a retained placement
  - change in log-determinant of the per-query Fisher information
- **Verdicts per task, design and strength:**
  - H2a is *supported* if at most 10% of pairs have |z| > 2 for M1 − M0.
  - H2c is *supported* if more than 10% of pairs have |z| > 2 for M2 − M0, and the median |M2 − M0| difference is larger at the higher strength.
  - H2b (Var_M1 vs Var_M0) is reported descriptively.

### B6. RQ3: item-dependence variance ratio κ (RD E-C, H3a; §6.2–6.3)

- **Matched query-cluster bootstrap** stratified by task, with a joint refit of every per-query and item parameter in each replicate (`protocol_kappa.run`, B = 1000).
  - Validation run: pooled over the 3 development and 4 validation tasks (7 tasks).
  - Held-out run: pooled over all 13 tasks.
  - This settles the open boundary question in RD l.563. Items are fitted on the suite that is visible at each stage.
- **Scopes:** each task, and the equal-weight suite mean.
- **Statistical interval for √κ:** nested bootstrap with 50 outer query samples × 50 inner matched replicates (`protocol_kappa.nested_interval`), using the 2.5th and 97.5th percentiles.
- **Monte Carlo SE** of √κ: from 10 batches of 100 main replicates. It must be ≤ ¼ of the interval half-width (RD l.326); otherwise it is reported as a limitation.
- **Verdict per pair and scope** (RD l.330):
  - *negligible* if the interval lies within [0.95, 1.05]
  - *inconclusive at this precision* if it contains 1 but is wider than [0.95, 1.05]
  - *different* if it excludes 1, with the direction stated
- **Interpretation limits.**
  - κ ≠ 1 is described as a variance difference.
  - Whether fixed-gain intervals undercover is answered only by section A3 (RD l.80, l.143).

### B7. Endpoints and multiplicity (RD §9)

- Separation uses a paired t-test at 5% (B.2), reported unadjusted and Holm-adjusted within each task over 91 pairs.
- Rates are descriptive summaries of dependent pairs.
- Kendall τ-b is descriptive.
- |t| bands are [0,1), [1,2), [2,3) and ≥3.

### B8. Stop rules, applied after the validation run (RD l.336–339)

1. If every validation-scope κ verdict is *negligible*, RQ3 is reported as a careful null. The held-out κ run still goes ahead as confirmation.
2. If only M2 shows effects in RQ2, the report narrows RQ2 to that finding.
3. If any joint refit fails to converge, regime R is dropped and the failure is reported.
4. An analysis that errors on a task is reported as failed for that task, never silently skipped.

### B9. Out of scope, with reasons

- **V2′ design regeneration:** the paper-era phase-2 scheduler was not released, so regenerated designs could not be checked against the original.
- **Regime T:** the paper reports out-of-task item fits (App. E.1); it adds little here.
- **New judging:** no free judge of the same model family is available.
- **TREC-DL and ViDoRe:** they use a different judge or modality, and ViDoRe is 8.6 GB.
- **Optional correction:** it was conditional on a failure that the development results did not show.
- **Candidate subsampling:** it changes the evaluation universe rather than the calibration evidence.
- **Human-agreement validity:** the study's contests were selected using full-evidence RCP outputs.
- **BRIGHT transfer:** its schema compatibility is unverified.
- **κ at reduced budgets:** this would need a joint refit at each budget, beyond the compute available here. κ is estimated at full budget only.

## Deviations

1. **Pilot outputs predate the tightened calibration (found in the A2 full rerun, 2026-12-02).**
   - `results/pilot/*` was generated at private commit `d3daeb5`, before `c0dce66` added Newton refinement to the per-query fit.
   - A rerun with current code differs by at most 1.0 × 10⁻⁷ RCP-nDCG points. Ranks, reversal counts and Kendall τ-b are identical.
   - This passes the regression rule in RD l.285.
   - The final results archive ships the rerun outputs, so every published file reproduces from the current code.
2. **Freeze before the full development rerun finished.**
   - RD's checklist placed the full deterministic rerun before the freeze.
   - The freeze was tagged while the rerun was still running. At that point 5 of 12 development experiments had rerun identically, apart from deviation 1.
   - `scripts/verify_protocol_equivalence.py` had already shown that the frozen modules reproduce the development results exactly (36 of 36 arrays).
   - The rerun's final outcome is reported in METHODS.md.
3. **Rubric answers outside the evaluation pool (found when loading NanoArguAnaRetrieval, after the freeze).**
   - NanoArguAnaRetrieval's `judge_criteria` has 142 rows (21 pairs) with no tournament score.
     - 20 pairs are the query's own argument, which upstream's protocol excludes (`rcp_core/protocol.py`, l.10–11).
     - The 21st is a duplicate argument under another topic id.
   - None of the 21 is in any reranker's pool, so none can enter a metric.
   - `load_task` now keeps only rubric answers for pool pairs before its integrity checks.
   - On the development tasks it removes nothing: row counts are unchanged and the tests pass. Earlier results are therefore unaffected.
4. **Rubric schedule uses the pool size at judging time (found when the NanoArguAnaRetrieval validation run first errored).**
   - The window schedule (`RubricSchedule.windows_for`) depends on the pool that was judged.
   - Every task was judged with 150 documents per query. NanoArguAna's evaluation pool is 149 for some queries because the own argument leaves it, so the evidence and removal modules rejected valid window indices.
   - Both modules now take schedule sizes from `pipeline.judged_pool_sizes`. For the other 12 tasks these sizes equal the evaluation pool, so nothing else changes.
   - The failed ArguAna run wrote no output and was rerun with the same seed.
5. **κ computations run in parallel parts (execution only).**
   - The main bootstrap and the nested interval run in parts over replicate or outer-sample ranges, then merge (`protocol_kappa.run_part`, `merge_run`, `nested_part`, `merge_nested`).
   - Every part generates the full draws from the frozen seed, so the merged result equals a single run. On the development settings the merged parts reproduced the pilot and a single nested run exactly (12 of 12 and 1 of 1 arrays identical).
   - Reason: one serial run took about 30 s per replicate on shared cores. The serial validation run was stopped at replicate 96 and replaced by parts with the same seed.
6. **The rubric answers were downloaded before the freeze, not after it (found by the 2026-12-03 independent audit).**
   - Section B says it was "committed and tagged before any validation or held-out rubric answers were downloaded". That sentence is false.
   - On 2026-12-02 at 06:57Z, about 7 hours before the freeze release (14:02Z), all 13 NanoBEIR `judge_criteria` files were downloaded into a temporary folder. They were fetched together with BRIGHT and ViDoRe files for a check of human-study coverage. The files are byte-identical to the hashes later recorded in `DATA_SHA256`.
   - The audit reviewed every tool call made before the freeze in the project's Claude Code session logs. Validation and held-out files were read only twice:
     - once for their shape and column names (NanoArguAnaRetrieval);
     - once to count which human-graded (query, document) ids appear in them.
   - No rubric values from those tasks were aggregated, fitted or scored before the freeze. Work done outside those session logs cannot be verified.
   - The rules in section B, the seeds and the code were fixed at the tag and have not changed since, apart from deviations 3–5. The later downloads into `data/raw` (validation 14:02:47Z, held-out 20:53:47Z) follow the order section B describes.
7. **The H1a budgets as realized differ from the nominal values (found by the 2026-12-03 audit).**
   - `bootstrap_phase_calls` keeps `max(1, round(n × f))` windows per phase. Python rounds halves to even, so a 50-window phase at f = 0.25 keeps 12 windows, not 12.5, and at f = 0.75 keeps 38.
   - The realized task-mean budgets are therefore about 0.240, 0.499 and 0.760, while `budget_slope` uses 0.25, 0.5 and 0.75.
   - The frozen H1a verdicts are kept as computed. `reports/SENSITIVITY.md` reports H1a with the realized budgets and with Monte Carlo error added. It is a post-hoc analysis and is labelled as one.
8. **Wording of the removal mechanism (found by the 2026-12-03 audit).** Section B5 says windows "are kept with probability proportional to exp(s · z)". The sampler actually draws windows by successive sampling without replacement with weights exp(s·z) (Gumbel top-k). Inclusion probabilities increase with z but are not exactly proportional to the weights. The code is unchanged. This deviation corrects only the description.
9. **Hardening after the audit (2026-12-03). None of these changes alters any output.**
   - `src/endpoints.holm` no longer counts a NaN p-value as rejected. No NaN reaches it in any run.
   - `src/sampling.sample_phase_calls_weighted` gained the two input checks that `sample_phase_calls` already had: empty input, and a missing Phase 2. Neither condition occurs in the data.
   - Older development scripts now refuse to overwrite archived results.
   - The verifier scripts use explicit checks instead of `assert`, and `scripts/compare_results.py` fails when nothing was compared or files differ.
   - New post-hoc material: `scripts/audit_sensitivity.py` and `reports/SENSITIVITY.md`.
   - `scripts/protocol_report.py` now fails when a κ result file is missing, instead of recording "not available". The verdict functions are unchanged, and both stage reports regenerate byte-identically.
10. **The repository was recreated on 2026-12-03.**
   - Every commit message was rewritten to remove an automated co-author trailer. File contents are byte-identical.
   - To purge the old commits from GitHub, the repository was deleted and recreated. This deleted the original `protocol-freeze` GitHub release, which had been published at 2026-12-02T14:02:35Z.
   - The release was recreated with its original notes. The annotated tag keeps its original tagger date (2026-12-02 14:02:24Z), and the SHA-256 of the tagged `PROTOCOL.md` is still f5a86585…a131. That date is self-reported, so the freeze time no longer rests on a GitHub server record.
