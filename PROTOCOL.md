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

## Deviations

None so far.
