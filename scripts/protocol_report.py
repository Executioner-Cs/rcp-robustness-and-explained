import json

import numpy as np

from src.endpoints import paired_t

from experiments.protocol_evidence import budget_slope
from experiments.protocol_kappa import batch_mc_se
from experiments.protocol_removal import removal_summary
from experiments.protocol_run import STAGES, DESIGNS, MECHANISMS


# Applies the frozen decision rules of PROTOCOL.md sections B4-B6 to the
# saved results. Nothing here is tuned to the results: every threshold is
# quoted from the protocol.
# Usage: python -c "from scripts.protocol_report import report; report('validation')"

LAMBDA_BOUND = 0.09          # B4, RD l.331
LAMBDA_SHARE = 0.90
ALLOCATOR = 0.33             # B4, RD l.332
H1A_SHARE = 0.10
H1B_FLIP = 0.01
H1B_SHARE = 0.90
H2_SHARE = 0.10
Z = 2.0
KAPPA_BAND = (0.95, 1.05)    # B6, RD l.330
MC_FRACTION = 0.25           # B6, RD l.326


def evidence_verdicts(data):
    upper = data["v1_lambda_intervals"][1]
    usable = np.isfinite(upper)
    point = data["v1_lambda"]

    share_below = float((upper[usable] < LAMBDA_BOUND).mean())

    if np.nanmax(point) >= ALLOCATOR:
        lam = "allocator reconsideration"
    elif share_below >= LAMBDA_SHARE:
        lam = "negligible"
    else:
        lam = "not negligible"

    budgets = list(data["budgets"]) + [1.0]
    variances = np.concatenate([data["budget_variances"], data["v1_variances"][None]])
    slope, lower, upper_slope = budget_slope(budgets, variances, data["query_draws"])
    finite = np.isfinite(lower) & np.isfinite(upper_slope)
    excludes = (lower[finite] > -1) | (upper_slope[finite] < -1)
    share_excluding = float(excludes.mean())

    t, _ = paired_t(data["reference"])
    flips = data["v1_sign_flip"]
    strong = np.abs(t) >= 3
    weak = np.abs(t) < 2
    max_strong = float(flips[strong].max()) if strong.any() else 0.0
    total = flips.sum()
    weak_share = float(flips[weak].sum() / total) if total > 0 else 1.0

    return {
        "median_sd_e_pp": float(100 * np.median(data["v1_evidence_sd"])),
        "max_sd_e_pp": float(100 * np.max(data["v1_evidence_sd"])),
        "median_lambda": float(np.nanmedian(point)),
        "max_lambda": float(np.nanmax(point)),
        "share_lambda_upper_below_0.09": share_below,
        "lambda_verdict": lam,
        "median_budget_slope": float(np.nanmedian(slope)),
        "share_slope_interval_excluding_minus_1": share_excluding,
        "h1a": "falsified" if share_excluding > H1A_SHARE else "not falsified",
        "max_sign_flip_abs_t_ge_3": max_strong,
        "share_sign_flips_abs_t_lt_2": weak_share,
        "h1b": "supported" if max_strong <= H1B_FLIP and weak_share >= H1B_SHARE else "not supported",
        "pairs_with_any_flip": int((data["v1_any_flip"] > 0).sum()),
        "max_any_flip": float(data["v1_any_flip"].max()),
        "v2_median_sd_e_pp": float(100 * np.median(data["v2_evidence_sd"]))
    }


def removal_verdicts(data):
    rows = {}

    for design, _, _ in DESIGNS:
        summaries = {m[0]: removal_summary(data, design, m[0]) for m in MECHANISMS if m[0] != "M0"}
        m0 = removal_summary(data, design, "M0", baseline="M0")

        rows[design] = {"M0": {
            "median_abs_bias_pp": float(100 * np.median(np.abs(m0["bias"]))),
            "median_sd_pp": float(100 * np.median(np.sqrt(m0["variance"]))),
            "mean_strict_reversals": float(data[f"{design}|M0|strict_reversals"].mean()),
            "mean_separated_reversals_holm": float(data[f"{design}|M0|separated_reversals_holm"].mean())
        }}

        median_m2 = {name: float(np.median(np.abs(s["difference_from_baseline"])))
                     for name, s in summaries.items() if name.startswith("M2")}

        for name, s in summaries.items():
            share = float((np.abs(s["difference_z"]) > Z).mean())
            row = {
                "share_abs_z_gt_2": share,
                "median_abs_difference_pp": float(100 * np.median(np.abs(s["difference_from_baseline"]))),
                "median_abs_bias_pp": float(100 * np.median(np.abs(s["bias"]))),
                "variance_ratio_to_m0": float(np.median(s["variance"] / np.maximum(m0["variance"], 1e-30))),
                "mean_strict_reversals": float(data[f"{design}|{name}|strict_reversals"].mean()),
                "mean_separated_reversals_holm": float(data[f"{design}|{name}|separated_reversals_holm"].mean()),
                "mean_document_gap": float(data[f"{design}|{name}|document_gap"].mean()),
                "mean_log_information_change": float(np.nanmean(data[f"{design}|{name}|log_information_change"]))
            }

            if name.startswith("M1"):
                row["h2a"] = "supported" if share <= H2_SHARE else "not supported"
            else:
                increasing = median_m2.get("M2_s2", 0) > median_m2.get("M2_s1", 0)
                row["h2c"] = "supported" if share > H2_SHARE and increasing else "not supported"

            rows[design][name] = row

    return rows


def kappa_verdicts(main, nested):
    low, high = KAPPA_BAND
    lower, upper = nested["lower"], nested["upper"]
    point = np.sqrt(main["kappa"])
    mc_se = batch_mc_se(main["fixed_draws"], main["refit_draws"], 10)
    half_width = (upper - lower) / 2

    scopes = {}

    for index, scope in enumerate(main["scopes"]):
        finite = np.isfinite(lower[index]) & np.isfinite(upper[index])
        negligible = finite & (lower[index] >= low) & (upper[index] <= high)
        different = finite & ~negligible & ((upper[index] < 1) | (lower[index] > 1))
        inconclusive = finite & ~negligible & ~different

        scopes[str(scope)] = {
            "median_sqrt_kappa": float(np.nanmedian(point[index])),
            "min_sqrt_kappa": float(np.nanmin(point[index])),
            "max_sqrt_kappa": float(np.nanmax(point[index])),
            "negligible": int(negligible.sum()),
            "inconclusive": int(inconclusive.sum()),
            "different_above_1": int((different & (lower[index] > 1)).sum()),
            "different_below_1": int((different & (upper[index] < 1)).sum()),
            "unusable": int((~finite).sum()),
            "median_interval": [float(np.nanmedian(lower[index])), float(np.nanmedian(upper[index]))],
            "share_mc_se_within_quarter_half_width": float(
                (mc_se[index][finite] <= MC_FRACTION * half_width[index][finite]).mean()
            )
        }

    return scopes


def report(stage):
    folder = f"results/protocol/{stage}"
    result = {"stage": stage, "tasks": {}}

    for task in STAGES[stage]["tasks"]:
        result["tasks"][task] = {
            "evidence": evidence_verdicts(np.load(f"{folder}/evidence_{task}.npz")),
            "removal": removal_verdicts(np.load(f"{folder}/removal_{task}.npz"))
        }

    try:
        main = np.load(f"{folder}/kappa.npz")
        nested = np.load(f"{folder}/kappa_interval.npz")
        result["kappa"] = kappa_verdicts(main, nested)
        result["kappa_max_gradient"] = float(main["gradients"].max())
    except FileNotFoundError as error:
        result["kappa"] = f"not available: {error}"

    with open(f"{folder}/report.json", "w") as file:
        json.dump(result, file, indent=2)

    print(json.dumps(result, indent=2))
    return result
