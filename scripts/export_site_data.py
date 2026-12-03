import hashlib
import json
import re

import numpy as np
import pandas as pd


# Single source of truth for every empirical number shown on the site.
# Writes docs/data/claims.json, docs/data/series.json and CLAIMS.md.
# Do not edit any of them by hand.
#
# Three separate labels per claim:
#   status        = numerical provenance (how the number is known and checked)
#   finding       = scientific standing (what the number can support)
#   redistribution = licence under which the value is shared (see CONTENT_LICENSE.md)

REVISION = "cb6c981c80a70b6a46f8b7ba3a60206a9fab5d8e"

BASELINE_LOG = "results/baseline/reproduction.log"
POOLED = "results/development/pooled_joint_bootstrap_pilot.npz"
FIQA_THINNING = "results/fiqa/phase_validation.npz"
FIQA_PHASE_SUMMARY = "results/fiqa/phase_summary.csv"
FEVER_THINNING = "results/development/fever_uniform_thinning.npz"
NFCORPUS_THINNING = "results/development/nfcorpus_uniform_thinning.npz"
FEVER_SUMMARY = "results/development/fever_uniform_thinning_summary.csv"
NFCORPUS_SUMMARY = "results/development/nfcorpus_uniform_thinning_summary.csv"
ITEMS = f"data/raw/nanobeir/{REVISION}/provenance/item_params.qwen35.json"
UPSTREAM_COMMIT = "upstream-commit.txt"
RESEARCH_DESIGN = "references/research_design.md"

TASKS = ["NanoFiQA2018Retrieval", "NanoFEVERRetrieval", "NanoNFCorpusRetrieval"]
DESIGNS = ["p1", "p2"]

# Values previously recorded in references/development_log.md.
# Recomputed values must agree to the printed precision.
LOGGED_TOLERANCE = 5e-7

DEVELOPMENT = "Exploratory; development tasks only; protocol never frozen"

# Track redistribution separately from numerical verification.
REDISTRIBUTION = "CC BY 4.0 with attribution (CONTENT_LICENSE.md)"


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def claim(identifier, statement, value, source, aggregation, status,
          scope, finding, unit="", logged=None):
    if logged is not None:
        assert abs(value - logged) <= LOGGED_TOLERANCE, (
            f"{identifier}: recomputed {value} disagrees with logged {logged}"
        )

    return {
        "id": identifier,
        "statement": statement,
        "value": value,
        "unit": unit,
        "source": source,
        "source_sha256": sha256(source),
        "aggregation": aggregation,
        "status": status,
        "finding": finding,
        "scope": scope,
        "redistribution": REDISTRIBUTION
    }


def series(identifier, description, values, source, aggregation):
    sources = source if isinstance(source, list) else [source]
    return {
        "id": identifier,
        "description": description,
        "values": values,
        "sources": [{"path": path, "sha256": sha256(path)} for path in sources],
        "aggregation": aggregation
    }


# ---------- Baseline reproduction ----------

def baseline_claims():
    with open(BASELINE_LOG) as file:
        text = file.read()

    pattern = (
        r"^(leaderboards|human study|external LLM judges): "
        r"(\d+) checks, (\d+) match, (\d+) known deviations, (\d+) failed"
    )

    rows = re.findall(pattern, text, flags=re.MULTILINE)
    assert [row[0] for row in rows] == ["leaderboards", "human study", "external LLM judges"]

    totals = [sum(int(row[k]) for row in rows) for k in range(1, 5)]
    assert totals == [1171, 1146, 25, 0]

    scope = ("Upstream experiments/run_all.py at the pinned commit on the pinned release-2 data; "
             "recomputes from released gains, not from the calibration")
    finding = "Reproduction of released values; does not validate the calibration procedure"
    aggregation = "Parsed from the summary line of each section of the upstream check output."

    claims = []
    for label, values in [("total", totals)] + [
        (row[0].replace(" ", "_").replace("external_LLM_judges", "external_judges"),
         [int(value) for value in row[1:]]) for row in rows
    ]:
        for name, value in zip(["checks", "matches", "known_deviations", "failed"], values):
            claims.append(claim(
                f"baseline.{label}.{name}",
                f"Reproduction {name.replace('_', ' ')}, {label.replace('_', ' ')}",
                value, BASELINE_LOG,
                aggregation if label != "total" else "Sum over the three sections.",
                "verified-artifact", scope, finding
            ))

    return claims


def thinning_scope(design):
    if design == "p1":
        return ("Retrospective removal: half of the Phase 1 windows kept, Phase 2 excluded "
                "(about 25% of all windows); reference = all Phase 1 windows; 200 replicates; "
                "published item parameters")
    return ("Retrospective removal: all Phase 1 windows plus half of the Phase 2 windows "
            "(about 75% of all windows); reference = all windows; 200 replicates; "
            "published item parameters")


LOGGED_THINNING = {
    ("NanoFiQA2018Retrieval", "p1"): (0.009520, 0.080922, None),
    ("NanoFiQA2018Retrieval", "p2"): (0.028240, 0.031028, None),
    ("NanoFEVERRetrieval", "p1"): (0.437183, 0.127326, 5),
    ("NanoFEVERRetrieval", "p2"): (0.121621, 0.043529, 3),
    ("NanoNFCorpusRetrieval", "p1"): (0.034390, 0.107505, 4),
    ("NanoNFCorpusRetrieval", "p2"): (0.122635, 0.149430, 4)
}


def thinning_claims_and_series():
    claims, rows = [], []

    t_definition = ("Reference t = mean / (SD / sqrt(50)) of the 50 per-query contrasts of the "
                    "same-design reference (SD with ddof = 1); reproduces the development-log values "
                    "-0.018177 and -7.031248.")

    for task in TASKS:
        designs, pairs = thinning_arrays(task)

        for design in DESIGNS:
            reference, replicates, source = designs[design]
            reference_mean = reference.mean(axis=0)
            errors = replicates - reference_mean

            bias = 100 * errors.mean(axis=0)
            sd = 100 * errors.std(axis=0, ddof=1)
            reversal = (replicates * reference_mean < 0).mean(axis=0)
            t = reference_mean / (reference.std(axis=0, ddof=1) / np.sqrt(reference.shape[0]))

            logged_bias, logged_sd, logged_reversals = LOGGED_THINNING[(task, design)]
            scope, prefix = thinning_scope(design), f"thinning.{task}.{design}"
            reversing = reversal > 0

            claims += [
                claim(f"{prefix}.median_abs_bias",
                      f"Median absolute reference-relative bias, {task}, {design.upper()} design",
                      float(np.median(np.abs(bias))), source,
                      "Mean over 200 replicates of (replicate query-mean contrast minus same-design "
                      "reference contrast), absolute value, median over 91 model pairs.",
                      "verified-artifact", scope, DEVELOPMENT, "pp", logged_bias),
                claim(f"{prefix}.median_sd",
                      f"Median replicate standard deviation, {task}, {design.upper()} design",
                      float(np.median(sd)), source,
                      "Sample SD (ddof = 1) over 200 replicates of the query-mean contrast; "
                      "median over 91 model pairs.",
                      "verified-artifact", scope, DEVELOPMENT, "pp", logged_sd),
                claim(f"{prefix}.pairs_with_reversals",
                      f"Model pairs whose mean contrast changed sign in at least one replicate, {task}, {design.upper()} design",
                      int(reversing.sum()), source,
                      "Count over 91 model pairs of replicate-mean contrast times reference contrast < 0 "
                      "in at least one of 200 replicates.",
                      "verified-artifact", scope, DEVELOPMENT, "", logged_reversals),
                claim(f"{prefix}.max_abs_t_among_reversals",
                      f"Largest reference |t| among pairs with any reversal, {task}, {design.upper()} design",
                      float(np.abs(t[reversing]).max()), source, t_definition,
                      "verified-artifact", scope, DEVELOPMENT)
            ]

            for k, (a, b) in enumerate(pairs):
                rows.append([task, design, str(a), str(b), float(100 * reference_mean[k]), float(t[k]),
                             float(bias[k]), float(sd[k]), float(reversal[k])])

    pair_series = series(
        "thinning.pairs",
        "Per task, design and model pair: reference contrast (pp), reference t, bias (pp), SD (pp), reversal rate",
        {"columns": ["task", "design", "model_a", "model_b", "reference_contrast_pp",
                     "reference_t", "bias_pp", "sd_pp", "reversal_rate"], "rows": rows},
        [FIQA_THINNING, FEVER_THINNING, NFCORPUS_THINNING],
        "As in the thinning claims. " + t_definition
    )

    # The per-pair bias and SD must agree with the experiment's own summaries.
    for path, task in [(FEVER_SUMMARY, "NanoFEVERRetrieval"), (NFCORPUS_SUMMARY, "NanoNFCorpusRetrieval")]:
        summary = pd.read_csv(path)
        for design in DESIGNS:
            ours = [row for row in rows if row[0] == task and row[1] == design]
            theirs = summary[summary["design"] == f"{design}_thin"]
            assert np.allclose([row[6] for row in ours], 100 * theirs["bias"], rtol=1e-10, atol=1e-12)
            assert np.allclose([row[7] for row in ours], 100 * theirs["evidence_sd"], rtol=1e-10, atol=1e-12)
            assert np.allclose([row[8] for row in ours], theirs["reversal_rate"])

    return claims, [pair_series]


# ---------- Matched joint bootstrap ----------

def select_pairs(kappa, pairs):
    # Pre-registered rule (approved 2026-12-02): in the pooled scope, the pair whose
    # kappa is closest to the median over the 91 pairs, and the pair with the largest
    # |kappa - 1|. Ties are broken by (model_a, model_b) in lexicographic order.
    order = sorted(range(len(pairs)), key=lambda k: (str(pairs[k][0]), str(pairs[k][1])))
    median = np.median(kappa)
    median_pair = min(order, key=lambda k: abs(kappa[k] - median))
    extreme_pair = min(order, key=lambda k: -abs(kappa[k] - 1))
    return median_pair, extreme_pair


def pooled_claims_and_series():
    data = np.load(POOLED)

    scopes = data["scopes"].tolist()
    kappa = data["kappa"]
    fixed = data["fixed_draws"]
    refit = data["refit_draws"]
    pairs = data["model_pairs"]

    scope = "Development tasks only (FiQA, FEVER, NFCorpus); 30 matched bootstrap replicates"
    kappa_definition = ("kappa = Var(refit) / Var(fixed) across 30 matched replicates (ddof = 1) of the "
                        "scope-mean contrast, per model pair.")

    claims = [
        claim("pooled.replicates", "Matched query-cluster bootstrap replicates",
              int(fixed.shape[0]), POOLED, "Count of saved replicates.",
              "verified-artifact", scope, DEVELOPMENT),
        claim("pooled.max_gradient", "Largest projected gradient over all bootstrap refits",
              float(data["gradients"].max()), POOLED,
              "Maximum over 30 replicate fits (convergence tolerance 1e-8).",
              "verified-artifact", scope, "Numerical verification")
    ]

    for index, name in enumerate(scopes):
        values = kappa[index][np.isfinite(kappa[index])]
        assert len(values) == 91

        for label, value in [("median", np.median(values)), ("min", values.min()), ("max", values.max())]:
            claims.append(claim(
                f"pooled.kappa.{name}.{label}",
                f"Variance ratio kappa, {label} over the 91 model pairs, {name}",
                float(value), POOLED, kappa_definition + f" {label.capitalize()} over 91 pairs (an observed "
                "range, not a confidence interval).",
                "verified-artifact", scope, DEVELOPMENT
            ))

        correlations = [np.corrcoef(fixed[:, index, k], refit[:, index, k])[0, 1] for k in range(91)]
        claims.append(claim(
            f"pooled.correlation.{name}.median",
            f"Median correlation between fixed-gain and refit contrasts, {name}",
            float(np.median(correlations)), POOLED,
            "Pearson correlation across the 30 replicates of the scope-mean contrast, per model pair; "
            "median over 91 pairs.",
            "verified-artifact", scope, DEVELOPMENT
        ))

    pooled_index = scopes.index("development_equal_weight")
    median_pair, extreme_pair = select_pairs(kappa[pooled_index], pairs)

    kappa_series = series(
        "pooled.kappa",
        "Per scope and model pair: kappa and the fixed-gain and refit variances (pp squared)",
        {"columns": ["scope", "model_a", "model_b", "reference_contrast_pp", "kappa",
                     "fixed_variance_pp2", "refit_variance_pp2"],
         "rows": [[name, str(a), str(b), float(100 * data["reference_means"][s, k]), float(kappa[s, k]),
                   float(1e4 * data["fixed_variance"][s, k]), float(1e4 * data["refit_variance"][s, k])]
                  for s, name in enumerate(scopes) for k, (a, b) in enumerate(pairs)]},
        POOLED, kappa_definition
    )

    selected = series(
        "pooled.selected_pairs",
        "Selected (not random) pooled-scope pairs: the median-kappa pair and the largest |kappa - 1| pair, "
        "with all 30 fixed-gain and refit replicate contrasts (pp)",
        [{"role": role, "model_a": str(pairs[k][0]), "model_b": str(pairs[k][1]),
          "kappa": float(kappa[pooled_index, k]),
          "fixed_pp": (100 * fixed[:, pooled_index, k]).tolist(),
          "refit_pp": (100 * refit[:, pooled_index, k]).tolist()}
         for role, k in [("median kappa", median_pair), ("largest |kappa - 1|", extreme_pair)]],
        POOLED,
        "Selection rule: pooled scope; pair closest to the median kappa, and pair with the largest "
        "|kappa - 1|; ties broken by (model_a, model_b) lexicographically."
    )

    return claims, [kappa_series, selected]


# ---------- The failed thinning approximation ----------

def approximation_claims_and_series():
    summary = pd.read_csv(FIQA_PHASE_SUMMARY)
    data = np.load(FIQA_THINNING)

    scope = ("NanoFiQA2018Retrieval; 200 replicates per design; published item parameters; "
             "prediction = bootstrap variance at half budget minus bootstrap variance at full budget")
    finding = "Failed its pre-specified validation"

    claims = [
        claim("approximation.criterion.band_low", "Pre-specified lower bound for the median empirical/predicted ratio",
              0.8, RESEARCH_DESIGN, "Section 11, acceptance criteria (step 5).", "protocol", scope, "Protocol"),
        claim("approximation.criterion.band_high", "Pre-specified upper bound for the median empirical/predicted ratio",
              1.25, RESEARCH_DESIGN, "Section 11, acceptance criteria (step 5); the Monte Carlo interval "
              "must also contain 1.", "protocol", scope, "Protocol")
    ]

    ratio_rows = []
    for phase, logged in [("p1", 1.264670), ("p2", 55.099504)]:
        rows = summary[summary["phase"] == phase]
        predicted = rows["predicted_thinning_variance"].to_numpy()
        ratios = rows["variance_ratio"].to_numpy()
        usable = np.isfinite(ratios)
        assert np.array_equal(usable, predicted > 1e-12)

        claims += [
            claim(f"approximation.{phase}.median_ratio",
                  f"Median empirical/predicted thinning-variance ratio, {phase.upper()}",
                  float(np.median(ratios[usable])), FIQA_PHASE_SUMMARY,
                  "Median over model pairs with a usable (positive) predicted variance.",
                  "verified-artifact", scope, finding, "", logged),
            claim(f"approximation.{phase}.usable_pairs",
                  f"Model pairs with a positive predicted variance, {phase.upper()}",
                  int(usable.sum()), FIQA_PHASE_SUMMARY,
                  "Count of 91 pairs with predicted variance > 1e-12.",
                  "verified-artifact", scope, finding),
            claim(f"approximation.{phase}.nonpositive_predictions",
                  f"Model pairs whose predicted variance was zero or negative, {phase.upper()}",
                  int((predicted <= 0).sum()), FIQA_PHASE_SUMMARY,
                  "Count of 91 pairs with predicted variance <= 0.",
                  "verified-artifact", scope, finding)
        ]

        batches = data[f"{phase}_mc_ratios"]
        finite = batches[np.isfinite(batches)]
        claims.append(claim(
            f"approximation.{phase}.mc_usable_batches",
            f"Monte Carlo batches in which every originally usable pair stayed usable, {phase.upper()}",
            int(finite.size), FIQA_THINNING,
            "Count of 500 replicate-resampling batches (recorded in phase_validation.npz).",
            "verified-artifact", scope, finding
        ))
        if finite.size == batches.size:
            lower, upper = np.quantile(finite, [0.025, 0.975])
            for label, value in [("mc_lower", lower), ("mc_upper", upper)]:
                claims.append(claim(
                    f"approximation.{phase}.{label}",
                    f"Monte Carlo 95% interval {label[3:]} bound for the median ratio, {phase.upper()}",
                    float(value), FIQA_THINNING,
                    "2.5% / 97.5% quantiles of the 500 batch medians, as computed by experiments/phase_validation.py.",
                    "verified-artifact", scope, finding
                ))

        ratio_rows += [[phase, str(a), str(b), float(r)] for a, b, r in
                       zip(rows["model_a"], rows["model_b"], ratios) if np.isfinite(r)]

    return claims, [series(
        "approximation.ratios",
        "Per usable model pair: empirical/predicted thinning-variance ratio",
        {"columns": ["phase", "model_a", "model_b", "ratio"], "rows": ratio_rows},
        FIQA_PHASE_SUMMARY, "Pairs with predicted variance > 1e-12 only."
    )]


# ---------- Constants and log-only values ----------

def constant_claims():
    with open(ITEMS) as file:
        items = json.load(file)

    with open(UPSTREAM_COMMIT) as file:
        commit = file.read().strip()

    return [
        claim("constants.items.gamma", "Published NanoBEIR discriminations (Qwen3.5-397B)",
              items["gamma"], ITEMS, "Released file, as stored.", "constant",
              f"rcp-ndcg-nanobeir@{REVISION}", "Released parameter"),
        claim("constants.items.beta", "Published NanoBEIR difficulties (Qwen3.5-397B)",
              items["beta"], ITEMS, "Released file, as stored.", "constant",
              f"rcp-ndcg-nanobeir@{REVISION}", "Released parameter"),
        claim("constants.upstream_commit", "Pinned upstream commit",
              commit, UPSTREAM_COMMIT, "As recorded.", "constant",
              "Upstream REPRODUCIBILITY.md states that release 2 carries the numbers of arXiv v2; "
              "arXiv v2 is not public, so this correspondence is not independently verified",
              "Identifier")
    ]


DISCREPANCY_SUMMARY = "results/development/released_calibration_discrepancy_summary.json"
DISCREPANCY_QUERIES = "results/development/released_calibration_discrepancy_queries.csv"


def discrepancy_claims_and_series():
    # Regenerated by experiments/released_calibration_discrepancy.py; every
    # value was checked there against references/development_log.md.
    with open(DISCREPANCY_SUMMARY) as file:
        summary = json.load(file)
    queries = pd.read_csv(DISCREPANCY_QUERIES, dtype={"query-id": str})

    scope = ("Released per-query calibration versus our float64 conditional fit, same evidence, objective, "
             "priors and published item parameters; cause of the difference not established")
    finding = "Verified numerical difference; cause open; says nothing about evaluation validity"

    labels = {
        "max_objective_improvement": ("Largest per-query objective decrease from reoptimizing", ""),
        "min_objective_improvement": ("Smallest per-query objective decrease from reoptimizing", ""),
        "max_released_projected_gradient": ("Largest projected gradient at the released parameters", ""),
        "max_projected_gradient": ("Largest projected gradient at our reoptimized parameters", ""),
        "max_theta_difference": ("Largest calibrated-ability difference over the pool", "logits"),
        "mean_abs_query_score_difference_pp": ("Mean absolute per-query RCP-nDCG@10 difference", "pp"),
        "max_query_score_difference_pp": ("Largest single per-query RCP-nDCG@10 difference", "pp"),
        "max_leaderboard_difference_pp": ("Largest difference in a reranker's mean RCP-nDCG@10", "pp"),
        "max_contrast_difference_pp": ("Largest difference in a mean pairwise contrast", "pp"),
        "strict_reversals": ("Pairwise orderings that reversed", ""),
        "tie_changes": ("Exact ties created or broken", "")
    }

    claims = []
    for task in TASKS:
        entry = summary["tasks"][task]
        assert all(entry["agrees_with_log"].values()), task
        rows = queries[queries["task"] == task]
        improvement = rows["released_loss"] - rows["ours_loss"]

        claims.append(claim(
            f"discrepancy.{task}.queries_improved", f"Queries whose objective decreased when reoptimized, {task}",
            int((improvement > 0).sum()), DISCREPANCY_QUERIES,
            "Count of 50 queries with released objective minus reoptimized objective > 0.",
            "verified-artifact", scope, finding))
        claims.append(claim(
            f"discrepancy.{task}.min_released_projected_gradient",
            f"Smallest projected gradient at the released parameters, {task}",
            float(rows["released_projected_gradient"].min()), DISCREPANCY_QUERIES,
            "Minimum over 50 queries of the projected-gradient norm (sum units) of the conditional objective.",
            "verified-artifact", scope, finding))

        for key, (statement, unit) in labels.items():
            value = entry["values"][key]
            logged = entry["logged"].get(key)
            claims.append(claim(
                f"discrepancy.{task}.{key}", f"{statement}, {task}", value, DISCREPANCY_SUMMARY,
                "Computed by experiments/released_calibration_discrepancy.py; see its header for definitions.",
                "verified-artifact", scope, finding, unit,
                logged if isinstance(logged, float) and key != "max_projected_gradient" else None))

    query_series = series(
        "discrepancy.queries",
        "Projected-gradient norms at the released and reoptimized parameters, grouped by task",
        {"columns": ["task", "released_projected_gradient", "ours_projected_gradient"],
         "rows": [[r["task"],
                   float(r["released_projected_gradient"]), float(r["ours_projected_gradient"])]
                  for _, r in queries.sort_values(["task", "released_projected_gradient", "ours_projected_gradient"]).iterrows()]},
        DISCREPANCY_QUERIES, "Values as saved by the reproducer; projected gradients in sum units."
    )
    return claims, [query_series]


THEOREMQA_SUMMARY = "results/bright/theoremqa_gold_ids_summary.json"
THEOREMQA_TABLE = "results/bright/theoremqa_gold_ids.csv"


def theoremqa_claims():
    # Regenerated by experiments/theoremqa_gold_ids.py.
    with open(THEOREMQA_SUMMARY) as file:
        summary = json.load(file)
    table = pd.read_csv(THEOREMQA_TABLE)

    assert len(table) == summary["values"] == 28
    assert int(table["later_matches_paper"].sum()) == summary["later_matches"]

    scope = ("BRIGHT qrel-nDCG@10, TheoremQA Theorems cells and BRIGHT means for 14 rerankers; "
             "only the TheoremQA Theorems positives are replaced, scored with upstream's own code")
    finding = ("Supports upstream's documented explanation of its 25 known deviations; "
               "does not identify which later revision the paper used")
    hub = f"xlangai/BRIGHT@{summary['hub_revision'][:8]}"
    later = f"xlangai/BRIGHT@{summary['later_revision'][:8]}"

    return [
        claim("theoremqa.changed_gold_sets", f"TheoremQA Theorems queries whose gold ids differ between {hub} and {later}",
              summary["changed_gold_sets"], THEOREMQA_SUMMARY, "Count over the 58 hub queries, comparing gold-id sets.",
              "verified-artifact", scope, finding),
        claim("theoremqa.hub_matches", f"Values matching the paper at one decimal with the hub gold ids ({hub})",
              summary["hub_matches"], THEOREMQA_TABLE, "Count of 28 values (14 cells, 14 means), round(x, 1) == printed.",
              "verified-artifact", scope, finding),
        claim("theoremqa.later_matches", f"Values matching the paper at one decimal with the later gold ids ({later})",
              summary["later_matches"], THEOREMQA_TABLE, "Count of 28 values (14 cells, 14 means), round(x, 1) == printed.",
              "verified-artifact", scope, finding),
        claim("theoremqa.max_abs_difference", f"Largest absolute difference from the printed paper value with the later gold ids",
              summary["max_abs_later_minus_paper"], THEOREMQA_TABLE, "Maximum over the 28 values of |ours - printed|.",
              "verified-artifact", scope, finding, "pp"),
    ]


COVERAGE = "results/synthetic/joint_coverage_formal.npz"
PROTOCOL_STAGES = ("validation", "held_out")


def coverage_claims():
    # PROTOCOL.md section A3, rule fixed before the run.
    data = np.load(COVERAGE)
    scope = "Synthetic FiQA population, 200 datasets x 100 bootstrap replicates, seed 20261205"
    outcome = int(data["outcome"])
    finding = f"Pre-specified outcome {outcome} of PROTOCOL.md A3"
    claims = []

    for branch in ["fixed", "refit"]:
        covered = data[f"{branch}_covered"]
        claims += [
            claim(f"coverage.{branch}.mean", f"Mean coverage of nominal 95% intervals, {branch} branch",
                  float(covered.mean()), COVERAGE, "Mean over 200 datasets x 91 pairs.",
                  "verified-artifact", scope, finding),
            claim(f"coverage.{branch}.pairs_below_band", f"Pairs with coverage below 0.925, {branch} branch",
                  int((covered.mean(axis=0) < 0.925).sum()), COVERAGE, "Count of 91 pairs.",
                  "verified-artifact", scope, finding)
        ]

    return claims


def protocol_claims():
    claims = []

    for stage in PROTOCOL_STAGES:
        source = f"reports/{stage}_report.json"
        with open(source) as file:
            report = json.load(file)

        scope = f"{stage} run under the frozen PROTOCOL.md section B"

        for task, entry in report["tasks"].items():
            e = entry["evidence"]
            claims += [
                claim(f"{stage}.{task}.max_lambda", f"Largest evidence share lambda (V1), {task}",
                      e["max_lambda"], source, "Maximum over 91 pairs.", "verified-artifact", scope,
                      f"Lambda verdict: {e['lambda_verdict']}"),
                claim(f"{stage}.{task}.median_sd_e", f"Median evidence SD of a pair contrast (V1), {task}",
                      e["median_sd_e_pp"], source, "Median over 91 pairs.", "verified-artifact", scope,
                      "Descriptive", "pp"),
                claim(f"{stage}.{task}.h1a_share", f"Share of pairs whose budget-slope interval excludes -1, {task}",
                      e["share_slope_interval_excluding_minus_1"], source, "Over pairs with finite intervals.",
                      "verified-artifact", scope, f"H1a {e['h1a']}"),
                claim(f"{stage}.{task}.h1b_max_flip", f"Largest sign-flip probability among pairs with |t| >= 3, {task}",
                      e["max_sign_flip_abs_t_ge_3"], source, "Maximum over pairs.", "verified-artifact", scope,
                      f"H1b {e['h1b']}")
            ]

            for design, mechanisms in entry["removal"].items():
                for mechanism in ["M1_s2", "M2_s2"]:
                    m = mechanisms[mechanism]
                    verdict = m.get("h2a", m.get("h2c"))
                    hypothesis = "H2a" if "h2a" in m else "H2c"
                    claims.append(claim(
                        f"{stage}.{task}.{design}.{mechanism}.median_shift",
                        f"Median absolute shift from uniform removal, {mechanism}, {design}, {task}",
                        m["median_abs_difference_pp"], source, "Median over 91 pairs of |mean(M) - mean(M0)|.",
                        "verified-artifact", scope, f"{hypothesis} {verdict}", "pp"))

                worst = max(m["mean_separated_reversals_holm"] for m in mechanisms.values())
                claims.append(claim(
                    f"{stage}.{task}.{design}.separated_reversals", f"Most Holm-separated reversals per replicate, any mechanism, {design}, {task}",
                    worst, source, "Maximum over mechanisms of the mean per replicate.", "verified-artifact", scope,
                    "Descriptive"))

        if isinstance(report.get("kappa"), dict):
            for scope_name, k in report["kappa"].items():
                for key in ["negligible", "inconclusive"]:
                    claims.append(claim(
                        f"{stage}.kappa.{scope_name}.{key}", f"Pairs with a {key} sqrt(kappa) verdict, {scope_name}",
                        k[key], source, "Count of 91 pairs.", "verified-artifact", scope, "B6 verdict count"))
                claims.append(claim(
                    f"{stage}.kappa.{scope_name}.different", f"Pairs whose sqrt(kappa) interval excludes 1, {scope_name}",
                    k["different_above_1"] + k["different_below_1"], source, "Count of 91 pairs.",
                    "verified-artifact", scope, "B6 verdict count"))

    return claims


def sensitivity_claims():
    # Post-hoc audit checks (reports/SENSITIVITY.md); not frozen verdicts.
    source = "reports/audit_sensitivity.json"
    with open(source) as file:
        report = json.load(file)

    scope = "post-hoc sensitivity analysis after the 2026-12-03 audit; not pre-registered"
    claims = []

    for stage in PROTOCOL_STAGES:
        for task, entry in report[stage]["tasks"].items():
            e = entry["evidence"]
            for key in ["h1a_realized_budgets", "h1a_with_mc_error", "h1a_realized_budgets_with_mc_error"]:
                claims.append(claim(
                    f"{stage}.{task}.{key}.share", f"Share of pairs whose budget-slope interval excludes -1 ({key.replace('_', ' ')}), {task}",
                    e[key]["share_excluding_minus_1"], source, "Over pairs with finite intervals.", "verified-artifact",
                    scope, f"H1a {e[key]['h1a']}; flatter/steeper {e[key]['pairs_flatter_than_minus_1']}/{e[key]['pairs_steeper_than_minus_1']}"))

            for design, d in entry["removal"].items():
                claims += [
                    claim(f"{stage}.{task}.{design}.min_holm_margin", f"Smallest full-evidence margin of a Holm-separated pair, {design}, {task}",
                          d["min_margin_holm_separated_pp"], source, "Minimum over Holm-separated pairs.", "verified-artifact",
                          scope, "Descriptive", "pp"),
                    claim(f"{stage}.{task}.{design}.max_shift", f"Largest replicate shift of any pair, any mechanism, {design}, {task}",
                          d["max_replicate_shift_any_pair_pp"], source, "Maximum over pairs, replicates and mechanisms.",
                          "verified-artifact", scope, "Descriptive", "pp"),
                    claim(f"{stage}.{task}.{design}.strict_reversals", f"Most strict reversals per replicate, all pairs, any mechanism, {design}, {task}",
                          d["max_mean_strict_reversals_per_replicate"], source, "Maximum over mechanisms of the mean per replicate.",
                          "verified-artifact", scope, "Descriptive (RD l.167)")
                ]

        for scope_name, k in report[stage]["kappa"].items():
            claims.append(claim(
                f"{stage}.kappa.{scope_name}.median_corr", f"Median correlation of fixed and refitted bootstrap draws, {scope_name}",
                k["median_corr_fixed_refit"], source, "Median over 91 pairs.", "verified-artifact", scope, "Descriptive"))

    s = report["item_parameters"]
    claims.append(claim("items.pooled_13_vs_released", "Largest difference between 13-task pooled and released item parameters",
                        s["max_abs_diff_13_task_vs_released"], source, "Maximum over 5 gamma and 5 beta.",
                        "verified-artifact", scope, "Released items are in-sample for held-out tasks"))
    for task, shift in s["max_contrast_shift_7_to_13_pp"].items():
        claims.append(claim(f"items.{task}.suite_shift", f"Largest contrast shift between 7- and 13-task item fits, {task}",
                            shift, source, "Maximum over 91 pairs.", "verified-artifact", scope, "Descriptive", "pp"))

    return claims


# ---------- Retrospective removal ----------

def thinning_arrays(task):
    # Returns, per design: same-design reference (queries x pairs),
    # replicate query-mean contrasts (replicates x pairs) and the source path.
    if task == "NanoFiQA2018Retrieval":
        data = np.load(FIQA_THINNING)
        return {
            "p1": (data["phase_one_reference"], data["p1_thin"].mean(axis=1), FIQA_THINNING),
            "p2": (data["full_reference"], data["p2_thin"].mean(axis=1), FIQA_THINNING)
        }, data["model_pairs"]

    path = FEVER_THINNING if task == "NanoFEVERRetrieval" else NFCORPUS_THINNING
    data = np.load(path)
    assert data["designs"].tolist() == ["p1_thin", "p2_thin"]
    return {
        design: (data["references"][k], data["draws"][k].mean(axis=1), path)
        for k, design in enumerate(DESIGNS)
    }, data["model_pairs"]


def build():
    thinning, thinning_series = thinning_claims_and_series()
    pooled, pooled_series = pooled_claims_and_series()
    approximation, approximation_series = approximation_claims_and_series()
    discrepancy, discrepancy_series = discrepancy_claims_and_series()

    claims = (baseline_claims() + theoremqa_claims() + pooled + thinning + approximation
              + discrepancy + constant_claims() + coverage_claims() + protocol_claims() + sensitivity_claims())
    identifiers = [entry["id"] for entry in claims]
    assert len(identifiers) == len(set(identifiers))

    return claims, thinning_series + pooled_series + approximation_series + discrepancy_series


def markdown(claims):
    lines = [
        "# Claims ledger",
        "",
        "Generated by `python -m scripts.export_site_data`. Do not edit by hand.",
        "",
        "Three independent labels. A number can be numerically verified, scientifically exploratory "
        "and not yet legally cleared all at once.",
        "",
        "- **Status** (numerical provenance): `verified-artifact` = recomputed from a saved artifact "
        "and checked; `protocol` = quoted from the committed research design; `constant` = released "
        "parameter or pinned identifier, copied as stored; `log-only` = recorded without a saved "
        "artifact (never shown on the site).",
        "- **Finding** (scientific standing): what the number can and cannot support.",
        "- **Redistribution** (legal): see the source terms in `CONTENT_LICENSE.md`.",
        "",
        "| ID | Statement | Value | Status | Finding | Redistribution | Source | Aggregation | Scope |",
        "|---|---|---|---|---|---|---|---|---|"
    ]

    for entry in claims:
        value = entry["value"]
        if isinstance(value, float):
            value = f"{value:.6g}"
        lines.append(
            f"| `{entry['id']}` | {entry['statement']} | {value} {entry['unit']}".rstrip()
            + f" | {entry['status']} | {entry['finding']} | {entry['redistribution']} | `{entry['source']}` "
            f"| {entry['aggregation']} | {entry['scope']} |"
        )

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    claims, all_series = build()

    with open("docs/data/claims.json", "w") as file:
        json.dump(claims, file, indent=1)
        file.write("\n")

    with open("docs/data/series.json", "w") as file:
        json.dump(all_series, file)
        file.write("\n")

    with open("CLAIMS.md", "w") as file:
        file.write(markdown(claims))

    print(f"Exported {len(claims)} claims "
          f"({sum(entry['status'] == 'log-only' for entry in claims)} log-only) "
          f"and {len(all_series)} series.")
