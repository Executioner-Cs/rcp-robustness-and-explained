# Research design — Stage B calibration uncertainty in RCP-nDCG

**Status: PROVISIONAL.** Drafted 2026-11-27, after the exploratory NanoFiQA pilot (commit `d3daeb5`). It is **not** a preregistration and must not be described as one. It becomes a frozen protocol only after (i) the development-only numerical and statistical validation in §11 passes and (ii) explicit approval. All later deviations will be logged.

**Working title:** *Quantifying Calibration Uncertainty in Rubric-Calibrated Retrieval Evaluation Under Incomplete and Biased Judgment Evidence.*

## 0. Provenance of decisions

| Item | Source |
|---|---|
| Audit the measurement instrument; perturb calibration evidence; criterion dropout (0/10/25/50%); leave-one-criterion-out; random vs score-dependent candidate subsampling; held-out-domain transfer; one optional correction; query bootstrap with refit; Kendall τ-b and sign-change endpoints | **Original specification** (`references/01_RCP_nDCG_Robustness.md`, preserved unchanged) |
| Narrowed RQ (Stage B calibration uncertainty, Stage A fixed); RQ1–RQ3 with RQ3 primary; allocator deferred; criterion ablation, candidate-pool perturbation, transfer and human validation secondary; methodological corrections 1–11 | **Approved by the user, 2026-11-27** |
| Split sizes and seed procedure (§10); G4 deferred | **Approved by the user, 2026-11-27** |
| Exact estimators, designs, thresholds, B/R values, acceptance criteria | **Proposed, provisional** (§13, §15) |

## 1. Fixed scope statements

- Stage A tournament scores are held fixed; raw Stage A windows were not found in the public releases. All results are **conditional on Stage A**.
- No new judging, no paid inference. One judge family per suite.
- The full-evidence fit is a **reference estimator, not ground truth**.
- No released independent repeated Stage B run exists (the paper's CAL-B replicate, App. C.7 p. 23, was not found). Re-judging variance is therefore **estimated, never observed**.
- Candidate pools and exclusion conventions differ across tasks (App. C.5, p. 22; build reports) and must be encoded per task.
- Stability is not validity. Human/NIST endpoints are secondary and selection-biased (§9).

## 2. What the paper's inference does and does not cover

With item parameters fixed and per-query calibrations independent, the observed per-query contrast already contains its own evidence noise. The ordinary query-level variance s²_D/n then estimates the total variance for inference to the query population ("ultimate cluster" logic). **Query bootstrapping does not miss all Stage B uncertainty.**

The distinct issues studied here:
1. **Shared item-parameter dependence.** γ, β are estimated jointly over the suite, inducing cross-query covariance that a fixed-gain query bootstrap (App. B.3, p. 19) cannot represent.
2. **Conditional re-judging variability** for the same queries (benchmark reproducibility).
3. **Systematic missingness bias** from nonrandom evidence removal.
4. **Consequences for pairwise decisions** (separation and reversals).

## 3. Setup and notation

- Task t with queries j = 1…n (n = 50 on NanoBEIR); the suite has 649 queries over 13 tasks.
- Per query: pool, frozen BT scores x_ij, reranker outputs fixed.
- Stage B evidence E_j = windows k = 1…K_j (K_j ≈ 100).
  - Phase 1 (P1) = `call_index` 0–49: balanced random windows, independent of responses (`upstream-rcp/packages/rcp/src/rcp/judging/schedule.py:276-293`).
  - Phase 2 (P2) = 50–99: built from one Rasch fit on all P1 responses (`judging.py:1169-1210`).
  - Evidence: on FiQA, P1 placements are balanced to max−min = 1 per query; P1 windows have wider BT spread (mean range 0.83 vs 0.48 in rank percentile).
  - Assumption: the paper-era code matched the release code (paper-era code not shipped).
  - The P1 `call_index` order is **not** generation order (prefixes are unbalanced), so P1 prefixes are not prospective designs.
- Judge temperature 1.0 (Table 2, p. 19): re-judging would give different responses.
- Estimator: MAP of Eq. 7 (App. C.3, p. 21).
- For reranker pair (a, b): D_j = nDCG_a,j − nDCG_b,j, and Δ̂ = (1/n) Σ_j D_j. Reranker orderings are fixed, so D_j is smooth in the gains, and the gains are smooth in (τ, α, γ, β). Prop. I.2 (p. 44) makes gains invariant to the identification constraints, so gains are comparable across item regimes.

## 4. Item-parameter regimes

| Regime | Items | Role | Caveat |
|---|---|---|---|
| **F** fixed | Published `item_params.qwen35.json` | Conditional control; per-query fits independent | Items were estimated from the full suite, including any evidence we remove (leakage); not an independent calibration |
| **R** joint refit | γ, β and all (τ_j, α_j) refit jointly on the retained evidence of all 13 tasks | Primary for RQ3 | Requires a validated joint optimizer (§12) |
| **T** leave-task-out | Items fit on the other 12 tasks; only (τ_j, α_j) for task t | Out-of-sample item control (App. E.1 design) | Not novel by itself (E.1 already did it, measured by BCE) |

## 5. Estimands

### 5.1 Variance components (population and what is held fixed)
Law of total variance, conditioning on the query sample J:

Var(Δ̂) = Var_J(E[Δ̂ | J]) + E_J[Var(Δ̂ | J)].

- **Var(Δ̂ | J): evidence variance.**
  - Population: hypothetical independent re-judgings of the same queries under the same schedule rule and budget.
  - Held fixed: J, pools, Stage A, reranker outputs.
  - Random: judge responses, P2 composition (via P1), and the items under R.
- **Var_J(E[Δ̂ | J]): query variance.** Population: new query samples from the task's query population (i.i.d. assumption, approximate for NanoBEIR).

Under F: Var(Δ̂ | J) = (1/n²) Σ_j v_j, with v_j = Var(D_j | j).
Under R: Var(Δ̂ | J) = (1/n²)[Σ_j v_j + Σ_{j≠k} c_jk], with c_jk = Cov(D_j, D_k | J) from shared items.

### 5.2 Named estimands
- **E-A, reproducibility (conditional on the benchmark).** SD_E(Δ̂) = √Var(Δ̂ | J), and P_flip = probability that re-judging Stage B changes the sign or the separated/not-separated status of a pair.
- **E-B, evidence share (F, per task).** λ = E[v_j] / σ²_D. Interpretation: Stage B noise costs a factor 1/(1−λ) in queries.
- **E-C, item-dependence variance ratio (R) — primary (RQ3).**
  - κ = Var_full(Δ̂) / Var_naive(Δ̂).
  - Var_full: query-cluster bootstrap with a joint refit per replicate.
  - Var_naive: query bootstrap with gains fixed, as in B.3.
  - **κ is a ratio of two variance estimates.** By itself it neither establishes interval miscalibration nor identifies a cause. The expression 2Φ(1.96/√κ) − 1 is only what naive-interval coverage *would* be if Var_full were the true sampling variance and the sampling distribution were normal. Claims about miscalibration require the synthetic coverage experiments in §11 (known generating parameters, where true coverage is observable).
  - Algebra: κ − 1 ≈ n·c̄ / σ²_D for average cross-query covariance c̄ of contrasts. Shared items can induce **positive or negative** covariance, depending on how a common shift in (γ, β) moves the gains of the two systems' top-ranked documents. Whether κ is above, near or below 1 is an empirical question.
- **E-D, removal mechanism M at budget b** (relative to the full-evidence reference, not truth):
  - bias_M(b) = E_M[Δ̂_M] − Δ̂_full;
  - Var_M(b) over removal replicates;
  - MSE_M = bias² + Var_M.
  These are distinct quantities and are always reported separately.

### 5.3 Finite-population correction and the three kinds of variability
- **Retrospective thinning** (drawing m of K realised windows without replacement) varies only through which windows are kept. For a mean-like statistic, Var_thin(m) ≈ (σ²/m)(K−m)/(K−1) ≈ σ²/m − σ²/K. It is therefore zero at m = K. This is a finite-population correction relative to the *realised* evidence, not re-judging variance.
- **Bootstrap with replacement** (m windows from K) approximates re-judging variance at size m (σ²/m), under exchangeability.
- **Parametric simulation** draws new responses from the fitted model, so it has no finite-population limit.
- Link used as a check, **not an identity**. For a phase-specific design, thin only phase φ while the other phase is held exactly as the design keeps it. The prediction then is Var_thin(m_φ) ≈ V_φ(m_φ) − V_φ(K_φ), where V_φ(m) is the bootstrap variance from resampling m windows of phase φ with replacement, with the other phase held at its realised windows (D-P2thin) or excluded (D-P1thin).
  - The reference for the comparison is the fit on all K_φ windows **of the same design**: all of P1 + all of P2 for D-P2thin; all of P1 and no P2 for D-P1thin. It is not the full-evidence fit in general.
  - Assumptions: windows within a phase are exchangeable; the estimator is smooth enough that its variance scales like 1/m (first-order linearisation); the P2 windows' dependence on P1 answers is ignored.
  - The relation is approximate. §11 step 5 tests whether it holds; a failure is a finding about these assumptions.
- For the population estimand, queries are treated as a draw from an effectively infinite population (no FPC). For the conditional estimand, J is fixed, so no query FPC applies.

## 6. Inference procedures

### 6.1 Estimating evidence variance at full budget
Subsampling without replacement at 100% has no variability, so:

| Estimator | Procedure | Assumptions | Expected error direction |
|---|---|---|---|
| V1 phase-stratified window bootstrap | Per query, draw 50 P1 windows from P1 and 50 P2 windows from P2 with replacement; refit | Windows exchangeable within phase; keeps within-window dependence and overdispersion; ignores P1 balancing and P2's dependence on P1 | Likely overstates |
| V2 parametric, fixed design | Simulate Y* ~ Bernoulli(σ(γ_c(θ̂_ij − β_c))) at the realised placements; refit | 2PL and local independence (mildly violated: mean \|Q3\| 0.123, p. 27); conditional on design | Likely understates under overdispersion |
| V2′ parametric with design regeneration (optional) | As V2 but regenerate P2 from simulated P1 with upstream's Rasch + `_stratified_groups` | As V2, plus release code = paper code | Captures adaptive design |
| V3 delta method | Cov(τ̂, α̂) ≈ H⁻¹ (analytic Hessian, §12); v_j ≈ ∇D_jᵀ H⁻¹ ∇D_j | Local linearity | Fast cross-check |

### 6.2 Resampling under each regime (cross-query dependence)
| Target | Procedure |
|---|---|
| Var(Δ̂ \| J), F | Resample windows independently per query; refit that query's (τ, α) only |
| Var(Δ̂ \| J), R | In each replicate, resample windows in **every** suite query simultaneously, then refit γ, β and all (τ, α) jointly. Σ c_jk estimated as Var_joint − Σ v_j/n² |
| Var_full(Δ̂), R | Query-cluster bootstrap stratified by task, original evidence of each sampled query, joint refit per replicate. **No within-query resampling**: it would double-count within-query variance (Field & Welsh 2007) |
| Var_naive | Query bootstrap with gains fixed (replicates B.3) |
| T | As F for task t, plus item variability from bootstrapping the other tasks' queries and refitting their items |

### 6.3 Implementation rules for resampling
- **Matched draws (common random numbers).** Within a replicate, the same query indices and window draws are used for all 14 rerankers, all 91 pairs, and every regime or design being compared. Whole leaderboards are recomputed per replicate, which preserves dependence between pairs and makes regime/design differences paired.
- **Duplicate query IDs.** A query drawn twice in a cluster bootstrap becomes two clusters with new IDs (`query-id#copy`). Each copy gets its own (τ, α) in R; under F the two fits are identical and may be reused. No grouping step may merge copies.
- **Seeds.** One recorded master seed per experiment; per-replicate seeds derived deterministically; seeds and draws saved in run manifests.

## 7. Evidence-removal designs (retrospective vs prospective)

| Design | Kept | Budgets | Ignorable w.r.t. retained data? | Prospective-equivalent? |
|---|---|---|---|---|
| **D-P1only** | all P1, no P2 | 50% | Yes | **Yes**: exactly a 50-window P1-only schedule (control) |
| D-P1thin | random subset of P1 | 10–50% | Yes | No: less balanced than a real smaller balanced design; coverage reported |
| D-P2thin | all P1 + random subset of P2 | 50–100% | Yes (P2 selection used only P1, fully retained) | No |
| D-mixed | uniform over all windows (the pilot) | any | Not in principle (retained P2 chosen using discarded P1 answers) | No; kept for comparability |

**Removal mechanisms** (RQ2), applied within ignorable designs unless labelled:
- **M0, uniform within phase.** Variance reference.
- **M1, covariate-dependent.** Retention depends on the window documents' BT scores. Ignorable *if* the model is correctly specified, but variance, covariate coverage and information can still differ from M0.
- **M2, outcome-dependent.** An adversarial MNAR stress test, motivated by real content-dependent invalid windows (72 of 64,860 NanoBEIR Stage B windows excluded per the release docs; small in practice).

Each mechanism × budget reports bias, SD, RMSE, information retained (Σ per-query Fisher information for (τ, α)), covariate coverage (share of documents with zero retained placements; x range), and a consistency rate. The consistency rate is the share of reduced-evidence 95% intervals containing Δ̂_full; it is **not** truth coverage.

## 8. Research questions and falsifiable hypotheses

**RQ3 (primary candidate contribution).** How does the estimation uncertainty of jointly fitted, shared IRT item parameters propagate through calibrated gains into pairwise RCP-nDCG comparisons, and how does fixed-gain query-level variance compare with refitted variance across budgets and designs? (We do not claim novelty for combining query and judgment uncertainty in general; see the literature review §6.)
- **H3a:** κ ≠ 1 for at least some pairs, in either direction. The null κ = 1 is plausible at full budget with 649 queries (Yang et al. 2012 report small effects with large calibration samples). Reported as estimates with intervals, not a significance verdict. A κ ≠ 1 finding is described as a variance difference. "Miscalibration" is claimed only if supported by the synthetic coverage experiments.
- **H3b:** if c̄ ≠ 0, |κ − 1| is larger for suite-mean contrasts than for single-task contrasts (the n·c̄ prediction).
- **H3c:** Var(Δ̂ | J) under R differs from F at matched budget; direction not assumed.

**RQ1 (supporting).** Size of λ and SD_E(Δ̂), P_flip at the released budget, and scaling with budget b.
- **H1a:** under F, v_j(b) ∝ 1/b to first order. Falsified if the fitted exponent's interval excludes −1.
- **H1b:** at b = 1, pairs with full-evidence |t| ≥ 3 have P_flip ≈ 0; flips concentrate in |t| < 2.

**RQ2 (secondary).** Bias, variance and information under nonrandom removal at matched budget.
- **H2a:** |bias_M1| ≤ MC error; a rejection indicates misspecification, not "selection bias" of a correct model.
- **H2b:** Var_M1 ≠ Var_M0 (two-sided), interpreted with information and coverage diagnostics.
- **H2c:** bias_M2 ≠ 0, growing with selection strength.
- **H2d:** at 50%, D-mixed differs from D-P1only and D-P2thin(0.0) by no more than MC error.

**Secondary investigations** (only after primaries): criterion-cell dropout and leave-one-criterion-out (distinguishing missing evidence from a changed gain definition; G.6 already covers subsets); transfer regime T as a comparator; human/NIST validity (§9).

## 9. Endpoints, ties, multiplicity, validity

**Primary (estimation):**
- per task × pair: κ̂ (RQ3); λ̂ and SD_E(Δ̂)/|Δ̂_full| (RQ1);
- summarised by median and maximum over pairs, with intervals from matched query bootstraps.

**Decision endpoints**, each against our own full-evidence reference:
1. All-pair strict sign-reversal rate (comparable with the pilot).
2. Separated-pair reversal rate, with separation as in the paper (paired t, 5%, B.2 p. 18); reported unadjusted (for comparability) **and** Holm-adjusted within task.
3. Separation-status flip rate.
4. Results stratified by full-evidence |t| band: [0, 1), [1, 2), [2, 3), ≥ 3.

**Ties:**
- Exact ties in mean scores are reported separately as tie changes.
- Near-ties are handled by the |t| bands.
- The paper's 0.02 RCP-nDCG@5 contest margin (H.3, p. 41) is **not** reused.

**Multiplicity:** rates summarise 91 dependent pairs and are descriptive. Holm is applied wherever a pair-level significance statement is made. Kendall τ-b is descriptive, with no p-value.

**Validity (secondary):**
- Human study: 7,080 counted grades on 2,102 documents, about 100 NanoBEIR contests. Documents and contests were selected using full-evidence RCP outputs. The `doc_id` → `corpus-id` join is still to be verified.
- TREC-DL NIST grades: a different judge and items, and CAL-A is unverified. **Deferred** (user decision 2026-11-27); must not delay the primary investigation.
- Both are used only as secondary, selection-caveated checks.

## 10. Data splits and leakage controls

**Split sizes approved 2026-11-27:** NanoFiQA + 2 development tasks, 4 validation, 6 held-out.

**Selection procedure (recorded 2026-11-27, before any uncertainty-experiment outcome on these tasks was inspected):**
1. Take the 12 NanoBEIR task names other than NanoFiQA2018Retrieval, sorted alphabetically (Python `sorted`).
2. Compute `numpy.random.default_rng(20261127).permutation(12)` (numpy 2.5.5).
3. Positions 1–2 → development; 3–6 → validation; 7–12 → held-out.

| Split | Tasks |
|---|---|
| Development | NanoFiQA2018Retrieval (fixed; already used), NanoFEVERRetrieval, NanoNFCorpusRetrieval |
| Validation | NanoDBPediaRetrieval, NanoArguAnaRetrieval, NanoMSMARCORetrieval, NanoTouche2020Retrieval |
| Held-out | NanoClimateFeverRetrieval, NanoQuoraRetrieval, NanoNQRetrieval, NanoSCIDOCSRetrieval, NanoSciFactRetrieval, NanoHotpotQARetrieval |

**Meaning of "held-out":** held out from our *new* uncertainty experiments and from method, estimator, threshold and B/R selection. These tasks are **not** unseen data: the official release-2 leaderboards for all 13 tasks were reproduced (`results/baseline/reproduction.log`), the published item parameters were fit on all of them, and the authors used them throughout.

- Per-task pool conventions (C.5) are encoded first. NFCorpus, in development, has injected qrel documents and truncated pairs; ArguAna, in validation, has removed self-documents.
- BRIGHT is an external suite if its schema matches (U4).
- Leakage notes:
  - F items contain all suite evidence, so "held-out" under F means analysis decisions are frozen before inspection, not that the evidence is unseen.
  - T is the only regime with task-out items.
  - R refits on retained evidence only.
  - No removal mechanism may use responses it removes, except the labelled adversarial M2.
  - No held-out outcome is inspected while choosing estimators, B, R or thresholds.

## 11. Validation before any formal experiment (development only)

1. **Numerical diagnostics** (see §12): analytic gradient and Hessian, finite-difference agreement, projected-gradient convergence, explanation of the released-θ discrepancy.
2. **Synthetic validation with known parameters.**
   - Simulate from the 2PL using the real x, the real placement designs, published-like γ, β, and known (τ_j, α_j). Optionally add a window random effect to create overdispersion.
   - Generate R independent Stage B datasets, so that the true Var(Δ̂ | J) is known by Monte Carlo.
   - Check V1/V2/V3 against it, and check the coverage of the R-regime query-cluster bootstrap on synthetic query populations.
   - This validates the estimators under a known model, **not** against reality.
3. **Estimators on FiQA, regime F:** V1, V2 (B = 200 each), V3.
4. **Decomposition:** λ̂ per pair with query-bootstrap intervals.
5. **Thinning-relation check:** D-P2thin and D-P1thin at f = 0.5, R = 200. Compare the empirical Var_thin, measured against the same-design reference fit (§5.3), with the phase-specific prediction V_φ(m_φ) − V_φ(K_φ) from §5.3.
6. **Design check (H2d)** at 50%.

**Acceptance criteria (proposed):**
- 100% of fits meet the projected-gradient tolerance; failures logged, not dropped.
- Seeded reruns bit-identical.
- Synthetic: median ratio of estimated to true evidence variance within [0.8, 1.25] for V2 under correct specification, and the V1 direction behaves as predicted under overdispersion.
- Step 5: median over pairs of empirical/predicted thinning variance within [0.8, 1.25], with the MC interval containing 1.
- Wall time ≤ 1 h.
- If synthetic validation or step 5 fails: no budget curves and no regime-R work until the cause is explained.

**Monte Carlo precision:** relative SE of a variance estimated from B replicates ≈ √(2/(B−1)) (B = 200 → 10%; B = 500 → 6.3%). SE of a coverage proportion p from R runs is √(p(1−p)/R) (R = 500 → ~1% at p = 0.95). Final B and R are chosen from these and from pilot timing, and recorded.

**Feasibility checks (to measure, not assume):**
- Per-query F fits: ~1,000 placements × 5 responses; 10,000 fits expected in minutes.
- Joint R fit: ~3.2M binary responses; float64 arrays ≈ 26 MB each, so a few hundred MB peak within 16 GB.
- Refit time to be timed before choosing B.

## 12. Next technical step: explaining the θ discrepancy

**Observed** (user's REPL, not re-run here): mean |θ_ours − θ_released| 0.0055, max 0.122 over 7,500 pairs; all 14 ranks preserved.

**Objective per query** (sum units; with fixed items this equals NC × Eq. 7 up to a constant):

L(τ, α) = Σ_n Σ_c [log(1 + e^{z_nc}) − y_nc z_nc] + (τ−1)²/2 + α²/8, with z_nc = γ_c(τ x_n + α − β_c).

**Derivatives.** Let p_nc = σ(z_nc), r_nc = p_nc − y_nc, w_nc = p_nc(1 − p_nc). Since ∂z/∂τ = γ_c x_n and ∂z/∂α = γ_c:
- g_τ = Σ r_nc γ_c x_n + (τ − 1)
- g_α = Σ r_nc γ_c + α/4
- H_ττ = Σ w_nc γ_c² x_n² + 1
- H_τα = Σ w_nc γ_c² x_n
- H_αα = Σ w_nc γ_c² + 1/4

**Strict convexity, existence and the domain.**
- The data part of H is Σ w γ² [x_n, 1]ᵀ[x_n, 1], positive semidefinite because w > 0. The priors add diag(1, 1/4), which is positive definite. So H is positive definite everywhere and L is strictly convex on all of ℝ², even without data.
- The priors also make L coercive (L → ∞ as ‖(τ, α)‖ → ∞).
- **Closed feasible set {τ ≥ ε}, with ε = 1e-8 (our implementation).** A continuous, coercive, strictly convex function on a closed convex set attains its minimum, and the minimiser is unique.
- **Open domain {τ > 0} (the model's definition).** If the minimiser over ℝ² has τ > 0, it is the unique minimiser on the open set too. If it has τ ≤ 0, then over {τ > 0} the infimum is approached as τ → 0⁺ but is **not attained**: there is no minimiser, only a boundary infimum. Our ε-bound then returns τ = ε, an artefact of the constraint rather than a property of the model.
- Upstream's τ = softplus(t) is the open-domain version. There, the same situation appears as t → −∞, which an optimizer can only approach, and L in t is not necessarily convex.
- Practical rule: every fitted τ is reported with an "at bound" flag. Any query at the bound is investigated, not silently accepted.

**Optimality conditions (KKT), to be checked instead of "gradient = 0" when the bound is active.**
- Interior (τ > ε): g_τ = 0 and g_α = 0.
- Active bound (τ = ε): g_α = 0 and g_τ ≥ 0 (increasing τ cannot decrease L).
- Projected gradient: pg_α = g_α; pg_τ = g_τ if τ > ε, else min(g_τ, 0). Convergence means ‖pg‖∞ ≤ tolerance.

**Tolerances grounded in precision and scale (not arbitrary constants).**
- Gradient tolerance: the gradient is a sum of about N_j·C ≈ 5,000 terms, each O(γ) ≈ O(1). The float64 rounding floor is roughly ε64·Σ|terms| ≈ 1e-16 × 5e3 ≈ 1e-12, so require ‖pg‖∞ ≤ 1e-8 in sum units, well above the floor. The resulting parameter accuracy is roughly H⁻¹·1e-8 ≲ 1e-10, which is negligible relative to the differences we study.
- Finite differences: central differences with h ≈ ε64^(1/3)·max(1, |p|) ≈ 6e-6·max(1, |p|). Expected error is about h² (truncation) + ε64·|L|/h (rounding). With |L| ~ 1e3 this gives about 1e-8 absolute, so we test relative agreement to ~1e-6. The scratch check reached ~1e-10.
- Affine reconstruction of released θ: the released BT scores and γ are exactly float32-representable (stored from float32); released θ is float64 and not float32-representable (verified 2026-11-27). Expected residual scale:
  - θ computed in float64 from the stored inputs → about ε64·|θ| ≤ ~1e-14;
  - θ computed in float32, then cast → about ε32·|θ| ≈ 6e-8 × 15 ≈ 1e-6.
  - Only residuals well above ~1e-5, or a pattern such as query-dependent non-affinity, would suggest different inputs. A residual between these levels indicates a precision path, not a data mismatch. (Query 10246: 3.55e-15, consistent with the float64 path.)

**Checks, in order:**
1. **Finite differences:** synthetic data and one real query, at several points including far from the optimum and near τ = ε.
2. **Our optimum:** ‖pg‖∞ ≤ 1e-8, confirmed by 2–3 Newton steps using H (each should reduce ‖pg‖ quadratically); at-bound flag recorded.
3. **Identical comparison conditions:** our fit and the released parameters must be compared under the **same** evidence (the 4,995 released windows, all phases), the same objective (sum-unit Eq. 7 with fixed items), the same published item values (as stored), the same priors, and the same τ ≥ ε constraint. Any difference in these is reported as a protocol difference, not an optimizer difference.
4. **Released parameters:** recover (τ_rel, α_rel) per query by least squares of released θ on x, check residuals against the scale above, then evaluate L, g, ‖pg‖ and H at the released point.
5. **Interpretation:**
   - L(rel) < L(ours) − (numerical tolerance) ⇒ our optimizer failed.
   - Otherwise ΔL = L(rel) − L(ours) ≥ 0 and the size of g at the released point measure **how far** the released parameters are from the optimum of *our* objective.
   - The Newton displacement s = −H⁻¹g(rel) estimates the parameter gap. If released + s ≈ ours, the gap is consistent with released parameters lying in the basin of the same objective but not at its optimum.
   - **This does not identify the cause.** Upstream non-convergence (stopping at a sum-unit gradient ≤ 1.0, `CONVERGED_GRAD_SUM`), float32 arithmetic, a joint rather than conditional fit, or small evidence differences can each produce such a gap. Attributing the cause would require separate evidence, e.g. reproducing upstream's own fit in float32 with its stopping rule. That is optional and not on the critical path.
   - If the Newton step does not close the gap, or ΔL is large, suspect different evidence, items or x, and check them directly.
6. **Boundary:** synthetic data whose responses decrease in x, so the unconstrained τ < 0. Expect τ = ε, ‖pg‖∞ ≈ 0, g_τ ≥ 0, g_α ≈ 0, and finite L and g at τ = ε.
7. **Regression reference:** the committed pilot outputs (`results/pilot/*`, `summary.json`) must remain reproducible. Any change to `src/calibration.py` is checked against them: identical leaderboard ranks; per-query score differences within a tolerance justified by the tighter convergence; reported, not hidden.

**Milestone acceptance (M1–M4; canonical, referenced from `TODO.md`):**
- **M1** analytic gradient matches central differences to relative error ≤ 1e-6 at ≥ 3 points (including far from the optimum and near τ = ε), on synthetic data and one real query.
- **M2** analytic Hessian matches the differenced analytic gradient to ≤ 1e-6 and is positive definite at the test points; tests run with one command.
- **M3** every query reports L, ‖pg‖∞ ≤ 1e-8, iterations, status and an at-bound flag; Newton polish reduces ‖pg‖; the released-vs-ours comparison follows checks 3–5 above.
- **M4** gain, nDCG and sampling edge-case tests pass; pilot regression shows identical ranks, with per-query differences within a stated tolerance.

**Necessary improvements only:**
- Pass the analytic gradient to L-BFGS-B.
- Record L, |pg|∞, iterations, status and message per query.
- Replace `zip` truncation in `gain.py` with explicit length checks.
- Use a numerically stable sigmoid.
- Validate input shapes and finiteness.

No class hierarchy, no refactor of `pilot.py`, and no change to committed pilot outputs.

## 13. Stop / narrow rules and practical thresholds

**PROVISIONAL.** These thresholds are decision aids for go / narrow / stop, not scientific claims. They will be finalised (or revised) only after the development-only validation in §11, using the measured Monte Carlo precision and runtimes. Continuous estimates with intervals are always reported regardless.

**Mathematical consequences (computed 2026-11-27):**

| √κ | κ | Naive-95% coverage *if* Var_full were the true variance and Δ̂ normal |
|---|---|---|
| 0.95 | 0.9025 | 96.1% (naive interval conservative) |
| 1.02 | 1.0404 | 94.5% |
| 1.05 | 1.1025 | 93.8% |
| 1.10 | 1.2100 | 92.5% |
| 1.20 | 1.4400 | 89.8% |

| λ | Query multiplier 1/(1−λ) |
|---|---|
| 0.05 | 1.05 |
| 0.09 | 1.10 |
| 0.20 | 1.25 |
| 0.33 | 1.49 |

**Two different kinds of uncertainty in κ̂ (do not conflate them):**
- **Monte Carlo (MC) error.** This comes from using finitely many bootstrap replicates B, and shrinks as B grows. Only for roughly normal replicate statistics is the relative SE of one bootstrap variance about √(2/(B−1)). For a ratio of two independent variance estimates it is roughly √2 times that, and for √κ about half the ratio's: ≈ 7.1% (B = 200), 4.5% (500), 3.2% (1,000), 2.2% (2,000). Heavy-tailed replicates increase it; matched draws, which correlate numerator and denominator, usually decrease it. **The actual MC SE is measured in development** (e.g. by splitting replicates into batches); these figures are planning approximations, not guarantees.
- **Statistical (sampling) uncertainty.** κ itself is estimated from one finite set of queries and judgments. Its scientific confidence interval reflects that, and **does not shrink with B**. It is estimated separately: an outer resampling of queries (nested bootstrap) or a delete-one-query jackknife; to be chosen in development by cost.
- Reporting rule: B must be large enough that MC error is small relative to the statistical interval, e.g. MC SE ≤ ¼ of the interval half-width. Both are reported.

| Quantity | Proposed provisional "practically negligible" | Practical meaning | Justification |
|---|---|---|---|
| κ (two-sided) | Statistical 95% interval for √κ (MC error made negligible as above) within [0.95, 1.05] | Fixed-gain query SEs within ±5% of refitted SEs; hypothetical naive coverage between 93.8% and 96.1% | ±5% on an SE is below typical reporting precision for system comparisons. **Whether an interval this narrow is achievable is unknown**; it depends on the statistical uncertainty of κ̂, not only on B. If the achieved interval is wider than [0.95, 1.05] while containing 1, the verdict is "inconclusive at this precision", never "negligible". The band and B are fixed only after development validation. |
| λ | 95% upper bound < 0.09 | Stage B noise costs < 10% more queries for the same precision | Practical: smaller than typical variation in benchmark query budgets; open to revision |
| Allocator reconsideration | λ ≥ 0.33 at a practically relevant budget | Stage B noise would cost ≥ 1.5× queries | Only at this size could smarter allocation plausibly matter, given strong prior art (literature review §4.2) |

Note: κ-based coverage numbers are hypothetical translations. Actual coverage is measured only in the synthetic experiments (§11).

- **Stop RQ3** and report a careful null if κ is negligible across validation tasks at all budgets ≥ 25%.
- **Narrow to RQ2** if only M2 shows effects.
- **Drop regime R** if joint refits are not reproducibly convergent within the compute budget.
- **Abandon budget curves** if the §11 validation fails without explanation.

## 14. Limitations and anticipated reviewer objections

| Objection | Response |
|---|---|
| "Everything is conditional on Stage A." | Correct and stated; raw Stage A windows are not public. |
| "Bootstrapping adaptive windows is invalid." | Triangulation (V1/V2/V3), synthetic validation, phase-aware designs, and the D-P1only prospective control. |
| "The full-evidence fit is not truth." | Correct; all bias/MSE are relative to it; validity endpoints are secondary. |
| "Cohere already did budget replay / transfer / gain sensitivity." | Acknowledged (C.4, E.1, E.5, G.6). These are baselines and replications, not our findings. |
| "Merlo et al. / Oosterhuis et al. already combine topic and judge uncertainty." | Acknowledged. Our focus is label-free estimation uncertainty of a jointly calibrated IRT metric and its effect on pairwise decisions. |
| "Effects may be tiny." | A quantified null with bounds is reportable and useful. |
| "Forking paths after the pilot." | Protocol frozen after development validation and before validation/held-out inspection; the pilot is labelled exploratory. |
| "MAP, not a full posterior." | We study the sampling behaviour of the estimator the paper uses; Bayesian alternatives are out of scope unless justified. |
| "50 queries per task is small." | Suite-level pooling with task-stratified resampling; per-task results reported with intervals. |

## 15. Decisions

**Made (2026-11-27):**
- RQ3 primary, RQ1 supporting, RQ2 secondary (provisional approval).
- Split sizes approved; seed-based assignment recorded in §10.
- TREC-DL NIST validity (G4) deferred: optional, not on the critical path.
- Allocator and hierarchical Bayesian modelling deferred.
- The design remains provisional.

**Still open (decided after development-only validation):**
1. Final thresholds in §13.
2. B and R values (from measured MC precision and runtime).
3. Whether V2′ (design regeneration) is implemented.
4. Final acceptance tolerances in §11 (ratio bands [0.8, 1.25] are provisional).

## 16. Development Review and Proposed Protocol Amendments

**Status: PROPOSED — not yet frozen.**

This review follows the FiQA development experiments,
synthetic coverage feasibility pilot, computational profiling,
and Newton-first optimizer validation.

The original validation outcomes and acceptance criteria
remain part of the historical record.

### 16.1 Evidence-Variance Approximation

The original thinning approximation,

    V_thin(m) ≈ V_boot(m) - V_boot(K)

did not satisfy the provisional acceptance criteria.

Observed median empirical/predicted variance ratios:

| Diagnostic | Phase 1 | Phase 2 |
|---|---:|---:|
| Original approximation | 1.264670 | 55.099504 |
| Usable pairs | 91 | 9 |
| Matched-budget correction | 1.057810 | 1.087710 |
| Corrected MC lower bound | 0.975047 | 1.024739 |
| Corrected MC upper bound | 1.140950 | 1.153134 |

The original approximation failed in both phases.

The alternative matched-budget correction improved agreement,
but the Phase 2 Monte Carlo interval excluded one.

The original acceptance criteria have therefore not been met.

The observed results contradict simple inverse-budget
variance scaling under the tested conditions.

Potential explanations include:

- Nonlinear calibration and gain transformations.
- Changes in information retained at different budgets.
- Balanced Phase 1 placement designs.
- Adaptive Phase 2 placement designs.
- Dependence between judgment responses.

The relative contributions of these mechanisms have not
been independently established.

### 16.2 Proposed Empirical Estimation Strategy

Direct replicated evidence-removal experiments should be
the primary method for estimating reference-relative bias,
variance and mean squared error.

The failed thinning approximation should not be used
to generate formal uncertainty estimates or budget curves.

The alternative finite-population correction remains
exploratory until independently validated.

The failure of an analytical variance approximation does
not automatically invalidate direct empirical estimation.

The proposed amendment is to separate validation of
analytical approximations from validation of empirical
resampling procedures.

Until this amendment is approved, the original Section 11
restrictions remain in effect.

### 16.3 Shared-Parameter Variance Interpretation

Let F denote a fixed-gain bootstrap contrast, R the
corresponding jointly refitted contrast, and S = R - F.

For matched bootstrap draws:

    Var(R) = Var(F) + Var(S) + 2 Cov(F, S)

Therefore:

    kappa = 1 + Var(S)/Var(F) + 2 Cov(F,S)/Var(F)

provided Var(F) is positive.

This decomposition is exact when the variance and
covariance estimates use consistent normalization.

Joint refitting can affect both marginal contrast
variability and cross-query dependence.

The variance ratio must not be interpreted as identifying
cross-query covariance alone.

A variance ratio close to one does not necessarily imply
that recalibration contributes no variability.

### 16.4 Covariate-Dependent Missingness

Correct model specification and ignorable missingness do
not guarantee an unbiased finite-sample nonlinear MAP
estimator.

RQ2 will therefore distinguish:

- Systematic reference-relative bias.
- Increased sampling variance.
- Reduced calibration information.
- Changes in covariate coverage.
- Effects of model misspecification.
- Effects of finite-sample regularization.

Nonzero bias under covariate-dependent removal is not,
by itself, proof of model misspecification.

### 16.5 Delta-Method Interpretation

The inverse objective Hessian provides a local
curvature-based covariance approximation.

It is not automatically equal to the frequentist sampling
covariance of a regularized estimator.

Dependence, regularization, model misspecification and
active constraints may affect its accuracy.

V3 remains a computationally inexpensive approximation
whose performance must be evaluated against synthetic
and empirical variance diagnostics.

### 16.6 Computational Development

Single-thread OpenBLAS execution reduced the median
synthetic bootstrap runtime from 5.073 to 1.274 seconds
in a three-replicate matched benchmark.

Direct Newton optimization was validated against:

- 30 real-FiQA bootstrap replicates.
- Six synthetic full/reduced-evidence comparisons.
- Evidence retention levels of 100%, 50% and 10%.

The integrated optional Newton-first optimizer additionally
passed dedicated regression tests covering:

- Interior solution equivalence.
- Forced curvature-check rejection.
- Original optimizer fallback.
- Cold-start compatibility.
- Boundary-solution fallback.

The original objective and convergence tolerance remain
unchanged.

Newton-first remains optional and is not assumed to
converge to the same solution under every possible condition.

Further optimizer development is deferred unless required
for the scientific experiments.

### 16.7 Multi-Task Development

Development remains restricted to:

- NanoFiQA2018Retrieval
- NanoFEVERRetrieval
- NanoNFCorpusRetrieval

Task-specific candidate pools, exclusions, judgment
coverage and ranking conventions must be independently
verified before uncertainty analysis.

Any joint calibration performed during development must
use development-task evidence only.

The resulting development-only joint calibration is not
equivalent to the final full-suite calibration regime.

Validation and held-out uncertainty outcomes must not
be inspected during development.

The existing split assignments remain unchanged.

### 16.8 Outstanding Decisions Before Protocol Freeze

- Approve or reject the proposed empirical estimation strategy.
- Reconcile the failed original thinning validation gate.
- Establish formal simulation precision requirements.
- Establish feasible computational budgets.
- Finalize practical equivalence criteria.
- Validate shared-parameter uncertainty across development tasks.
- Specify how pooled calibration interacts with reserved tasks.
- Distinguish Monte Carlo uncertainty from statistical uncertainty.

No claims of formal coverage validity, practical equivalence
or generalization are established by the current pilots.

The research protocol remains provisional.
---

## 17. Approved Methodological Amendment

**Status: APPROVED by the user.**

The research protocol as a whole remains provisional.

### 17.1 Resolution of the Thinning Validation Gate

The original analytical thinning-variance approximation
failed its provisional acceptance criteria.

This failure remains part of the research record.
Its underlying causes have not been independently isolated.

The original approximation is rejected for formal inference.

The alternative matched-budget finite-population correction
remains exploratory and must not be treated as validated.

Direct replicated evidence removal is adopted as the primary
estimation method for retrospective removal experiments.

### 17.2 Empirical Estimation

For a fixed benchmark, evidence-removal mechanism and budget,
let Delta_r denote the mean contrast in replicate r, and
Delta_ref the corresponding reference contrast.

Define e_r = Delta_r - Delta_ref.

Report:

- Reference-relative bias: mean(e_r).
- Empirical variance: mean((e_r - mean(e_r))^2).
- Empirical MSE: mean(e_r^2).
- RMSE: sqrt(MSE).
- Sample variance using denominator R-1.
- Monte Carlo standard error of the estimated bias.

The empirical decomposition is:

    MSE = bias^2 + empirical variance

when the variance uses denominator R.

Sample variance with denominator R-1 is reported separately
as an estimate of variance under the removal distribution.

Reference-relative bias must not be interpreted as
truth-relative statistical bias.

Retrospective removal variability must not be interpreted
as independent re-judging variability.

### 17.3 Revised Development Gate

This section supersedes the dependency in Section 11 that
prevented further development work following failure of the
analytical thinning approximation.

The failure does not prohibit independently implemented
direct empirical removal experiments.

Development-only joint calibration and matched query-cluster
bootstrap experiments are permitted under existing numerical
safeguards.

Earlier regime-R feasibility experiments conducted before
this amendment are recorded as development-stage deviations
from the original gate, not as successful completion of it.

The following requirements remain in effect:

- Existing numerical convergence tolerances.
- Explicit reporting of failed fits and boundary solutions.
- Deterministic reproducibility checks.
- Independent synthetic validation.
- Formal statistical coverage validation for coverage claims.
- Separation of Monte Carlo and statistical uncertainty.
- Preservation of negative results.
- No reserved-task uncertainty experiments before protocol freeze.

The final simulation precision, runtime requirements,
practical equivalence thresholds and formal acceptance
criteria remain unresolved.

### 17.4 Next Development Experiment

Extend uniform retrospective thinning diagnostics to:

- NanoFEVERRetrieval.
- NanoNFCorpusRetrieval.

Use the existing FiQA phase-validation results as a
historical development comparator.

Configuration:

- Fixed published item parameters (regime F).
- Fixed Stage A tournament scores.
- Complete judgment windows sampled without replacement.
- 200 independent removal replicates per design and task.
- Master seed: 20261128.
- nDCG cutoff: 10.
- D-P1thin: retain half of available Phase 1 windows,
  with Phase 2 excluded.
- D-P2thin: retain all available Phase 1 windows and
  half of available Phase 2 windows.
- Use the existing phase-aware sampling implementation.
- Record actual retained counts and candidate coverage.
- Compare each design against its own full-budget reference.

The two designs use matched replicate seeds, but their
reference conditions and overall evidence budgets differ.

The new experiments need not reproduce the exact random
draws of the historical FiQA experiment.

Report task-specific results without treating the model
pairs as independent observations.

This is a development experiment, not confirmatory analysis.

The six methodological decisions approved in this section
do not constitute approval of every remaining proposal in
Section 16 or a freeze of the complete research protocol.

### 17.5 Development-Only Pooled Joint Bootstrap

- Tasks: FiQA, FEVER and NFCorpus.
- 150 development queries.
- Full available Stage B evidence.
- Fixed Stage A tournament scores.
- Shared rubric item parameters fitted jointly.
- Master seed: 20261129.
- Bootstrap replicates: 30.
- Sample 50 queries per task with replacement.
- Preserve duplicate draws as distinct query clusters.
- No within-query evidence resampling.
- Matched fixed-gain and joint-refit branches.
- Common pooled joint-calibration reference.
- nDCG cutoff: 10.
- Minimum fixed-gain variance for kappa: 1e-12.
- Neutral and published-based reference initializations.
- Newton-first enabled for warm bootstrap refits.
- Independently check the first three refits using
  the original cold-start optimizer.
- Retain existing numerical convergence requirements.

Report task-specific and equally weighted development-task
aggregate contrasts, variance ratios and matched variance
decomposition.

Published item parameters are used only for the alternative
initialization. The pooled objective uses development-task
evidence exclusively.

This is a development pilot, not the final full-suite
experiment or formal statistical coverage validation.
