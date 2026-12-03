import json

import numpy as np
from rcp.judging.schedule import RubricSchedule
from scipy.special import softmax

from src.endpoints import separated
from src.pipeline import load_task, judged_pool_sizes, RAW_DIR

from experiments.protocol_evidence import budget_slope
from experiments.protocol_run import STAGES, DESIGNS, MECHANISMS


# Post-hoc sensitivity analyses added after the 2026-12-03 independent audit.
# They do NOT change any frozen verdict (scripts/protocol_report.py); they
# show how far each verdict depends on choices the protocol did not cover.
# Usage: python -c "from scripts.audit_sensitivity import main; main()"

SEED = 20261206  # resampling of the 200 V1 replicates for the Monte Carlo SE
MC_RESAMPLES = 200
H1A_SHARE = 0.10


def realized_budgets(task, fractions):
    # bootstrap_phase_calls draws max(1, round(n * f)) windows per phase, and
    # Python rounds halves to even, so 50 windows at f = 0.25 give 12, not 12.5.
    observations = load_task(task)[0]
    pools = judged_pool_sizes(task)
    schedule = RubricSchedule()
    shares = []

    for query_id, group in observations.groupby("query-id"):
        phase_one, _ = schedule.windows_for(pools[query_id])
        calls = np.unique(group["call_index"].to_numpy())
        counts = [int((calls < phase_one).sum()), int((calls >= phase_one).sum())]
        total = sum(counts)
        shares.append([sum(max(1, round(n * f)) for n in counts if n) / total for f in fractions])

    return np.mean(shares, axis=0)


def slope_mc_se(v1_draws, budgets, rng):
    # Monte Carlo SE of the slope from resampling the replicates of the full
    # budget, assuming the same log-variance error at every budget.
    log_budget = np.log(budgets)
    spread = ((log_budget - log_budget.mean()) ** 2).sum()
    count = len(v1_draws)
    log_totals = [np.log(v1_draws[rng.integers(0, count, count)].var(axis=0, ddof=1).sum(axis=0))
                  for _ in range(MC_RESAMPLES)]
    return np.std(log_totals, axis=0, ddof=1) / np.sqrt(spread)


def h1a_rows(data, budgets, mc_se=None):
    variances = np.concatenate([data["budget_variances"], data["v1_variances"][None]])
    estimate, lower, upper = budget_slope(budgets, variances, data["query_draws"])

    if mc_se is not None:
        lower = estimate - np.sqrt((estimate - lower) ** 2 + (1.96 * mc_se) ** 2)
        upper = estimate + np.sqrt((upper - estimate) ** 2 + (1.96 * mc_se) ** 2)

    finite = np.isfinite(lower) & np.isfinite(upper)
    flatter = int((finite & (lower > -1)).sum())
    steeper = int((finite & (upper < -1)).sum())
    share = (flatter + steeper) / finite.sum()

    return {
        "median_slope": float(np.nanmedian(estimate)),
        "share_excluding_minus_1": float(share),
        "pairs_flatter_than_minus_1": flatter,
        "pairs_steeper_than_minus_1": steeper,
        "h1a": "falsified" if share > H1A_SHARE else "not falsified"
    }


def evidence_sensitivity(data, task, rng):
    nominal = list(data["budgets"]) + [1.0]
    realized = list(realized_budgets(task, data["budgets"])) + [1.0]
    mc_se = slope_mc_se(data["v1_draws"], np.array(nominal), rng)

    return {
        "realized_budgets": [round(b, 4) for b in realized[:-1]],
        "median_slope_mc_se": float(np.median(mc_se)),
        "h1a_frozen_rule": h1a_rows(data, nominal),
        "h1a_realized_budgets": h1a_rows(data, realized),
        "h1a_with_mc_error": h1a_rows(data, nominal, mc_se),
        "h1a_realized_budgets_with_mc_error": h1a_rows(data, realized, mc_se),
        "h1b_total_sign_flips": float(data["v1_sign_flip"].sum())
    }


def removal_sensitivity(data):
    rows = {}

    for design, _, _ in DESIGNS:
        reference = data[f"{design}|reference"]
        margin = 100 * np.abs(reference.mean(axis=0))
        holm = separated(reference, adjust=True)
        unadjusted = separated(reference)

        shifts = np.max([np.abs(data[f"{design}|{m[0]}|replicate_means"] - reference.mean(axis=0)).max(axis=0)
                         for m in MECHANISMS], axis=0) * 100

        rows[design] = {
            "holm_separated_pairs": int(holm.sum()),
            "unadjusted_separated_pairs": int(unadjusted.sum()),
            "min_margin_holm_separated_pp": float(margin[holm].min()) if holm.any() else None,
            "max_replicate_shift_holm_separated_pp": float(shifts[holm].max()) if holm.any() else None,
            "max_replicate_shift_any_pair_pp": float(shifts.max()),
            "max_mean_strict_reversals_per_replicate": max(
                float(data[f"{design}|{m[0]}|strict_reversals"].mean()) for m in MECHANISMS)
        }

    return rows


def kappa_sensitivity(main):
    fixed, refit = main["fixed_draws"], main["refit_draws"]
    scopes = {}

    for index, scope in enumerate(main["scopes"]):
        a, b = fixed[:, index], refit[:, index]
        correlation = [np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(a.shape[1])]
        ratio = (b - a).std(axis=0, ddof=1) / a.std(axis=0, ddof=1)
        scopes[str(scope)] = {
            "median_corr_fixed_refit": float(np.median(correlation)),
            "median_sd_difference_over_sd_fixed": float(np.median(ratio)),
            "max_sd_difference_over_sd_fixed": float(np.max(ratio))
        }

    return scopes


def item_parameters(main):
    # Same layout as src/joint_calibration.py: tau, alpha, gamma_raw, beta_raw.
    queries = len(main["query_ids"])
    raw = main["reference_parameters"][2 * queries:]
    return len(raw) // 2 * softmax(raw[:len(raw) // 2]), raw[len(raw) // 2:] - raw[len(raw) // 2:].mean()


def suite_sensitivity(validation, held_out):
    # Pooled item parameters from the 7-task (validation) and 13-task
    # (held-out) fits, against each other and against the released ones.
    with open(f"{RAW_DIR}/provenance/item_params.qwen35.json") as file:
        released = json.load(file)

    gamma_7, beta_7 = item_parameters(validation)
    gamma_13, beta_13 = item_parameters(held_out)
    scopes_7, scopes_13 = list(validation["scopes"]), list(held_out["scopes"])
    shifts = {str(s): float(100 * np.abs(held_out["reference_means"][scopes_13.index(s)]
                                         - validation["reference_means"][scopes_7.index(s)]).max())
              for s in scopes_7 if s != "equal_weight"}

    return {
        "max_abs_diff_13_task_vs_released": float(max(np.abs(gamma_13 - released["gamma"]).max(),
                                                      np.abs(beta_13 - released["beta"]).max())),
        "beta_shift_7_to_13_in_bootstrap_sd": [float(x) for x in (beta_13 - beta_7) / validation["beta_draws"].std(axis=0, ddof=1)],
        "max_contrast_shift_7_to_13_pp": shifts
    }


def main():
    rng = np.random.default_rng(SEED)
    result = {"seed": SEED, "note": "Post-hoc; frozen verdicts are in reports/*_report.json."}

    for stage in ("validation", "held_out"):
        folder = f"results/protocol/{stage}"
        result[stage] = {"tasks": {}}

        for task in STAGES[stage]["tasks"]:
            result[stage]["tasks"][task] = {
                "evidence": evidence_sensitivity(np.load(f"{folder}/evidence_{task}.npz"), task, rng),
                "removal": removal_sensitivity(np.load(f"{folder}/removal_{task}.npz"))
            }
            print(stage, task, "done", flush=True)

        result[stage]["kappa"] = kappa_sensitivity(np.load(f"{folder}/kappa.npz"))

    result["item_parameters"] = suite_sensitivity(np.load("results/protocol/validation/kappa.npz"),
                                                  np.load("results/protocol/held_out/kappa.npz"))

    with open("reports/audit_sensitivity.json", "w") as file:
        json.dump(result, file, indent=2)

    markdown(result)
    return result


def markdown(r):
    lines = ["# Post-hoc sensitivity analyses", "",
             "Added after an independent audit (2026-12-03). These analyses were **not** pre-registered and do not change any frozen verdict in [VALIDATION.md](VALIDATION.md) or [HELD-OUT.md](HELD-OUT.md). They show how much each verdict depends on choices the protocol did not cover. Code: `scripts/audit_sensitivity.py`; numbers: `reports/audit_sensitivity.json`.", "",
             "## H1a, budget scaling", "",
             "`bootstrap_phase_calls` keeps `round(n × f)` windows per phase, and Python rounds halves to even, so the realized budgets are about 0.24, 0.50 and 0.76 rather than the nominal 0.25, 0.50 and 0.75 used in the slope (deviation 7). The frozen interval also omits Monte Carlo error from the 200 replicates per budget. The columns give the H1a verdict with the share of pairs whose interval excludes −1 and the direction of those departures (flatter/steeper than −1).", "",
             "| Task | Frozen rule | Realized budgets | With MC error | Both |", "|---|---|---|---|---|"]

    def cell(h):
        return f"{h['h1a']} ({h['share_excluding_minus_1']:.2f}; {h['pairs_flatter_than_minus_1']}/{h['pairs_steeper_than_minus_1']})"

    counts = {}
    for stage in ("validation", "held_out"):
        for task, v in r[stage]["tasks"].items():
            e = v["evidence"]
            keys = ("h1a_frozen_rule", "h1a_realized_budgets", "h1a_with_mc_error", "h1a_realized_budgets_with_mc_error")
            lines.append(f"| {task} | " + " | ".join(cell(e[k]) for k in keys) + " |")
            for k in keys:
                counts.setdefault((stage, k), 0)
                counts[(stage, k)] += e[k]["h1a"] == "falsified"

    lines += ["", "Tasks falsified (validation of 4 / held-out of 6): " + "; ".join(
        f"{k.replace('h1a_', '').replace('_', ' ')} {counts[('validation', k)]}/{counts[('held_out', k)]}"
        for k in ("h1a_frozen_rule", "h1a_realized_budgets", "h1a_with_mc_error", "h1a_realized_budgets_with_mc_error")), "",
        "Departures that survive are mostly flatter than −1, which finite-sample MAP prior shrinkage at low budget predicts. The frozen counts are therefore not robust, and departures are not reliably in both directions.", "",
        "## H1b", "",
        "Tasks with no sign flip at all pass H1b by the code's 0/0 convention: " + ", ".join(
            t for s in ("validation", "held_out") for t, v in r[s]["tasks"].items()
            if v["evidence"]["h1b_total_sign_flips"] == 0) + ". On these tasks H1b holds trivially.", "",
        "## RQ2, why no Holm-separated pair reversed", "",
        "| Task | Design | Holm-separated pairs | smallest margin (pp) | largest replicate shift of those pairs (pp) | largest replicate shift, any pair (pp) | most strict reversals per replicate, all pairs |",
        "|---|---|---|---|---|---|---|"]

    for stage in ("validation", "held_out"):
        for task, v in r[stage]["tasks"].items():
            for design, d in v["removal"].items():
                margin = "–" if d["min_margin_holm_separated_pp"] is None else f"{d['min_margin_holm_separated_pp']:.2f}"
                shift = "–" if d["max_replicate_shift_holm_separated_pp"] is None else f"{d['max_replicate_shift_holm_separated_pp']:.2f}"
                lines.append(f"| {task} | {design} | {d['holm_separated_pairs']} | {margin} | {shift} | {d['max_replicate_shift_any_pair_pp']:.2f} | {d['max_mean_strict_reversals_per_replicate']:.2f} |")

    lines += ["", "Holm-separated pairs lead by more than any removal moved a contrast, so this endpoint could hardly fire. Strict reversals (any pair, including near-ties) were pre-specified for reporting (RD l.167) and are listed in the last column.", "",
              "## RQ3, why κ ≈ 1", "",
              "| Stage | Scope | median corr(fixed, refit) | median SD(refit − fixed)/SD(fixed) | max |", "|---|---|---|---|---|"]

    for stage in ("validation", "held_out"):
        for scope, k in r[stage]["kappa"].items():
            lines.append(f"| {stage} | {scope} | {k['median_corr_fixed_refit']:.5f} | {k['median_sd_difference_over_sd_fixed']:.3f} | {k['max_sd_difference_over_sd_fixed']:.3f} |")

    s = r["item_parameters"]
    lines += ["", "Refitting the 10 shared item parameters moves each bootstrap draw by about 1% of the query-sampling spread, as expected with about 5,000 rubric answers per query. The result is specific to the full judging budget and to this task suite; it does not extend to sparse budgets.", "",
              "## Item parameters depend on the task suite", "",
              f"The 13-task pooled fit matches the released item parameters to within {s['max_abs_diff_13_task_vs_released']:.4f}, so the released parameters are in-sample for every held-out task. Moving from the 7-task to the 13-task fit shifts β by " + ", ".join(f"{x:+.1f}" for x in s["beta_shift_7_to_13_in_bootstrap_sd"]) + " bootstrap SDs. The largest per-task contrast shift is " + ", ".join(f"{k} {v:.3f} pp" for k, v in s["max_contrast_shift_7_to_13_pp"].items()) + ". The query bootstrap holds the task set fixed and does not include this.", ""]

    with open("reports/SENSITIVITY.md", "w") as file:
        file.write("\n".join(lines))
