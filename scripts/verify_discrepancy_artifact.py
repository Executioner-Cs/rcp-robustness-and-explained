import hashlib
import json

import numpy as np
import pandas as pd

from src.calibration import calibration_loss, calibration_gradient, projected_gradient_norm
from src.pipeline import check, CRITERION_COLUMNS, DEVELOPMENT_TASKS, load_task, score_queries
from src.uncertainty import paired_contrasts


# Independent read-only check of the artifacts written by
# experiments/released_calibration_discrepancy.py: both parameter sets are
# re-evaluated with the same conditional objective on the same evidence, and
# all reranker scores are rebuilt from the saved parameters to re-derive the
# aggregate score claims.

ARTIFACT = "results/development/released_calibration_discrepancy"


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


queries = pd.read_csv(f"{ARTIFACT}_queries.csv", dtype={"query-id": str})
with open(f"{ARTIFACT}_summary.json") as file:
    summary = json.load(file)

check(len(queries) == 150, "check failed")
check(summary["upstream_commit"] == open("upstream-commit.txt").read().strip(), "check failed")

for task in DEVELOPMENT_TASKS:
    observations, candidates, rerankers, gamma, beta = load_task(task)
    rows = queries[queries["task"] == task].set_index("query-id")
    check(len(rows) == 50, "check failed")

    for query_id, group in observations.groupby("query-id"):
        # Identical objective inputs for both parameter sets.
        args = (group["tournament_score"].to_numpy(), group[CRITERION_COLUMNS].to_numpy(), gamma, beta)
        row = rows.loc[str(query_id)]

        for prefix in ["released", "ours"]:
            params = np.array([row[f"{prefix}_tau"], row[f"{prefix}_alpha"]])
            loss = calibration_loss(params, *args)
            gradient = projected_gradient_norm(params, calibration_gradient(params, *args))
            check(abs(loss - row[f"{prefix}_loss"]) <= 1e-9 * abs(loss), f"mismatch: {(task, query_id, prefix)}")
            check(abs(gradient - row[f"{prefix}_projected_gradient"]) <= 1e-9 * max(gradient, 1e-6), f"mismatch: {(task, query_id, prefix)}")

    values = summary["tasks"][task]["values"]
    improvement = rows["released_loss"] - rows["ours_loss"]
    check(np.isclose(values["max_objective_improvement"], improvement.max(), rtol=1e-12), "check failed")
    check(np.isclose(values["min_objective_improvement"], improvement.min(), rtol=1e-12), "check failed")
    check(np.isclose(values["max_projected_gradient"], rows["ours_projected_gradient"].max(), rtol=1e-12), "check failed")
    check(np.isclose(values["max_released_projected_gradient"], rows["released_projected_gradient"].max(), rtol=1e-12), "check failed")
    check(np.isclose(values["max_theta_difference"], rows["max_theta_difference"].max(), rtol=1e-12), "check failed")
    check(all(summary["tasks"][task]["agrees_with_log"].values()), f"check failed for {task}")

    # The CSV stores parameters only. Rebuild both sets of reranker scores from the
    # saved parameters with the project scorer (itself checked against upstream in
    # tests/test_scoring.py) and re-derive every aggregate score claim.
    scores = {}
    for prefix in ["released", "ours"]:
        parameters = rows.reset_index()[["query-id", f"{prefix}_tau", f"{prefix}_alpha"]]
        parameters.columns = ["query-id", "tau", "alpha"]
        parameters["query-id"] = parameters["query-id"].astype(candidates["query-id"].dtype)
        scores[prefix] = score_queries(parameters, candidates, rerankers, gamma, beta)

    merged = scores["released"].merge(scores["ours"], on=["model", "query-id"], suffixes=("_released", "_ours"),
                                      validate="one_to_one")
    difference = 100 * (merged["rcp_ndcg_ours"] - merged["rcp_ndcg_released"]).abs()
    board = merged.groupby("model")[["rcp_ndcg_released", "rcp_ndcg_ours"]].mean()
    released_contrasts = paired_contrasts(scores["released"]).mean()
    ours_contrasts = paired_contrasts(scores["ours"]).mean()

    rebuilt = {
        "mean_abs_query_score_difference_pp": difference.mean(),
        "max_query_score_difference_pp": difference.max(),
        "max_leaderboard_difference_pp": 100 * (board["rcp_ndcg_ours"] - board["rcp_ndcg_released"]).abs().max(),
        "max_contrast_difference_pp": 100 * (ours_contrasts - released_contrasts).abs().max(),
        "strict_reversals": int((np.sign(ours_contrasts) * np.sign(released_contrasts) < 0).sum()),
        "tie_changes": int(((ours_contrasts == 0) != (released_contrasts == 0)).sum())
    }
    for name, value in rebuilt.items():
        check(np.isclose(values[name], value, rtol=1e-9, atol=1e-12), f"mismatch: {(task, name, values[name], value)}")

    print(f"{task}: objective lower for {int((improvement > 0).sum())} of 50 queries; "
          f"max improvement {improvement.max():.6f}; released |pg| max {rows['released_projected_gradient'].max():.3f}; "
          f"ours |pg| max {rows['ours_projected_gradient'].max():.2e}")

print("\nAll discrepancy-artifact checks passed.")
for suffix in ["_summary.json", "_queries.csv"]:
    print(f"SHA-256 {ARTIFACT}{suffix}: {sha256(ARTIFACT + suffix)}")
