import json
from time import perf_counter

import numpy as np
import pandas as pd

from src.calibration import (
    calibration_loss,
    calibration_gradient,
    projected_gradient_norm
)
from src.pipeline import (
    REVISION,
    DEVELOPMENT_TASKS,
    CRITERION_COLUMNS,
    load_task,
    evaluate,
    score_queries
)
from src.uncertainty import paired_contrasts


# Deterministic reproduction of the released-versus-conditional calibration
# comparison recorded in references/development_log.md ("Three-Task
# Full-Evidence Conditional Calibration"). No new experiment: the same data,
# objective, published item parameters and scoring as the original check.
#
# Released (tau, alpha) per query: least-squares affine map from the
# tournament score to the released calibrated theta over the query's pool
# (as in experiments/released_theta_check.py). Ours: src.calibration fits.

OUTPUT = "results/development/released_calibration_discrepancy"

DATA_DIR = f"upstream-rcp/experiments/data/rcp-ndcg-nanobeir/{REVISION}"

# Development-log values: (value, absolute tolerance). Six-decimal values are
# compared at their printed precision; three-significant-figure gradient norms
# at their printed relative precision.
LOGGED = {
    "NanoFiQA2018Retrieval": {
        "max_objective_improvement": 0.017217, "max_theta_difference": 0.122056,
        "mean_abs_query_score_difference_pp": 0.009741, "max_query_score_difference_pp": 0.256944,
        "max_leaderboard_difference_pp": 0.006890, "max_contrast_difference_pp": 0.005446,
        "max_projected_gradient": 7.11e-13, "boundary_fits": 0, "strict_reversals": 0, "tie_changes": 0
    },
    "NanoFEVERRetrieval": {
        "max_objective_improvement": 0.511053, "max_theta_difference": 1.377339,
        "mean_abs_query_score_difference_pp": 0.132046, "max_query_score_difference_pp": 2.176656,
        "max_leaderboard_difference_pp": 0.138925, "max_contrast_difference_pp": 0.100945,
        "max_projected_gradient": 7.67e-9, "boundary_fits": 0, "strict_reversals": 0, "tie_changes": 0
    },
    "NanoNFCorpusRetrieval": {
        "max_objective_improvement": 0.342852, "max_theta_difference": 0.476409,
        "mean_abs_query_score_difference_pp": 0.083191, "max_query_score_difference_pp": 5.272073,
        "max_leaderboard_difference_pp": 0.107444, "max_contrast_difference_pp": 0.113055,
        "max_projected_gradient": 8.99e-9, "boundary_fits": 0, "strict_reversals": 0, "tie_changes": 0
    }
}


def agrees(name, value, logged):
    if name == "max_projected_gradient":
        return abs(value - logged) <= 0.005 * logged
    if isinstance(logged, int):
        return value == logged
    return abs(value - logged) <= 5e-7


def released_parameters(task, candidates):
    qrels = pd.read_parquet(f"{DATA_DIR}/{task}/qrels.parquet")

    # NFCorpus carries extra conventional qrels without a calibrated theta.
    pool = candidates.merge(
        qrels[qrels["theta"].notna()][["query-id", "corpus-id", "theta"]],
        on=["query-id", "corpus-id"], how="left", validate="one_to_one"
    )
    assert pool["theta"].notna().all()

    rows = []
    for query_id, group in pool.groupby("query-id"):
        x = group["tournament_score"].to_numpy()
        theta = group["theta"].to_numpy()
        tau, alpha = np.polyfit(x, theta, 1)
        residual = np.abs(tau * x + alpha - theta).max()
        rows.append({"query-id": query_id, "tau": tau, "alpha": alpha, "affine_residual": residual})

    return pd.DataFrame(rows), pool


def compare(task):
    observations, candidates, rerankers, gamma, beta = load_task(task)

    released, pool = released_parameters(task, candidates)
    ours_scores, ours = evaluate(observations, candidates, rerankers, gamma, beta)
    released_scores = score_queries(released, candidates, rerankers, gamma, beta)

    per_query = []
    for query_id, group in observations.groupby("query-id"):
        args = (group["tournament_score"].to_numpy(), group[CRITERION_COLUMNS].to_numpy(), gamma, beta)
        rel = released.set_index("query-id").loc[query_id]
        fit = ours.set_index("query-id").loc[query_id]
        rel_params = np.array([rel["tau"], rel["alpha"]])
        x = pool.loc[pool["query-id"] == query_id, "tournament_score"].to_numpy()

        per_query.append({
            "task": task,
            "query-id": query_id,
            "released_tau": rel["tau"], "released_alpha": rel["alpha"],
            "ours_tau": fit["tau"], "ours_alpha": fit["alpha"],
            "affine_residual": rel["affine_residual"],
            "released_loss": calibration_loss(rel_params, *args),
            "ours_loss": fit["loss"],
            "released_projected_gradient": projected_gradient_norm(rel_params, calibration_gradient(rel_params, *args)),
            "ours_projected_gradient": fit["gradient_norm"],
            "ours_at_bound": bool(fit["at_bound"]),
            "max_theta_difference": np.abs((rel["tau"] - fit["tau"]) * x + rel["alpha"] - fit["alpha"]).max()
        })

    per_query = pd.DataFrame(per_query)

    merged = released_scores.merge(ours_scores, on=["model", "query-id"], suffixes=("_released", "_ours"),
                                   validate="one_to_one")
    score_difference = 100 * (merged["rcp_ndcg_ours"] - merged["rcp_ndcg_released"]).abs()

    leaderboard = merged.groupby("model")[["rcp_ndcg_released", "rcp_ndcg_ours"]].mean()
    released_contrasts = paired_contrasts(released_scores).mean()
    ours_contrasts = paired_contrasts(ours_scores).mean()

    summary = {
        "converged_fits": int(ours["converged"].sum()),
        "max_projected_gradient": float(per_query["ours_projected_gradient"].max()),
        "boundary_fits": int(per_query["ours_at_bound"].sum()),
        "max_released_projected_gradient": float(per_query["released_projected_gradient"].max()),
        "max_affine_residual": float(per_query["affine_residual"].max()),
        "max_objective_improvement": float((per_query["released_loss"] - per_query["ours_loss"]).max()),
        "min_objective_improvement": float((per_query["released_loss"] - per_query["ours_loss"]).min()),
        "max_theta_difference": float(per_query["max_theta_difference"].max()),
        "mean_abs_query_score_difference_pp": float(score_difference.mean()),
        "max_query_score_difference_pp": float(score_difference.max()),
        "max_leaderboard_difference_pp": float(100 * (leaderboard["rcp_ndcg_ours"] - leaderboard["rcp_ndcg_released"]).abs().max()),
        "max_contrast_difference_pp": float(100 * (ours_contrasts - released_contrasts).abs().max()),
        "strict_reversals": int((np.sign(ours_contrasts) * np.sign(released_contrasts) < 0).sum()),
        "tie_changes": int(((ours_contrasts == 0) != (released_contrasts == 0)).sum())
    }

    return per_query, summary


if __name__ == "__main__":
    start = perf_counter()

    tables, summaries = [], {}
    for task in DEVELOPMENT_TASKS:
        per_query, summary = compare(task)
        tables.append(per_query)

        checks = {name: agrees(name, summary[name], logged) for name, logged in LOGGED[task].items()}
        summaries[task] = {"values": summary, "logged": LOGGED[task], "agrees_with_log": checks}

        print(f"\n{task}")
        for name, value in summary.items():
            mark = "" if name not in checks else ("  matches log" if checks[name] else f"  DIFFERS from log {LOGGED[task][name]}")
            print(f"  {name}: {value:.6g}{mark}")

    with open("upstream-commit.txt") as file:
        upstream = file.read().strip()

    record = {
        "description": ("Released calibration versus float64 conditional fits with the published item "
                        "parameters, on the three development tasks. Cause of any difference not established."),
        "dataset_revision": REVISION,
        "upstream_commit": upstream,
        "script": "experiments/released_calibration_discrepancy.py",
        "elapsed_seconds": perf_counter() - start,
        "tasks": summaries
    }

    pd.concat(tables, ignore_index=True).to_csv(f"{OUTPUT}_queries.csv", index=False, mode="x")

    with open(f"{OUTPUT}_summary.json", "x") as file:
        json.dump(record, file, indent=1)
        file.write("\n")

    disagreements = [(task, name) for task, entry in summaries.items()
                     for name, ok in entry["agrees_with_log"].items() if not ok]
    print("\nDisagreements with the development log:", disagreements or "none")
