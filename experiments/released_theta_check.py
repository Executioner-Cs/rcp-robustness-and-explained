import json

import numpy as np
import pandas as pd

from src.calibration import (
    calibration_loss,
    calibration_gradient,
    calibration_hessian,
    fit_query_calibration,
    projected_gradient_norm
)


# Compare released per-query calibration (tau, alpha) with our conditional fit
# under identical evidence, published items, objective and tau bound.
# See references/research_design.md section 12.

revision = "cb6c981c80a70b6a46f8b7ba3a60206a9fab5d8e"
data_dir = f"upstream-rcp/experiments/data/rcp-ndcg-nanobeir/{revision}"
raw_dir = f"data/raw/nanobeir/{revision}"
task = "NanoFiQA2018Retrieval"
criterion_columns = ["C1", "C2", "C3", "C4", "C5"]

with open(f"{raw_dir}/provenance/item_params.qwen35.json") as file:
    params = json.load(file)

gamma = np.array(params["gamma"])
beta = np.array(params["beta"])

runs = pd.read_parquet(f"{data_dir}/provenance/runs/{task}.parquet")
tournament = runs[runs["is_judge"] & runs["model"].str.contains("tournament")][
    ["query-id", "corpus-id", "score"]
].rename(columns={"score": "bt_score"})
qrels = pd.read_parquet(f"{data_dir}/{task}/qrels.parquet")
pool = qrels.merge(tournament, on=["query-id", "corpus-id"], how="left", validate="one_to_one")
assert pool["bt_score"].notna().all()

criteria = pd.read_parquet(f"{raw_dir}/provenance/judge_criteria/{task}.parquet")
observations = criteria.merge(tournament, on=["query-id", "corpus-id"], how="left", validate="many_to_one")
assert observations["bt_score"].notna().all()

rows = []

for query_id, group in observations.groupby("query-id"):
    bt_scores = group["bt_score"].to_numpy()
    judgments = group[criterion_columns].to_numpy()
    args = (bt_scores, judgments, gamma, beta)

    # Released (tau, alpha): exact affine map from BT score to released theta over the pool
    query_pool = pool[pool["query-id"] == query_id]
    released = np.polyfit(query_pool["bt_score"], query_pool["theta"], 1)
    residual = np.max(np.abs(np.polyval(released, query_pool["bt_score"]) - query_pool["theta"]))

    fit = fit_query_calibration(*args)
    ours = np.array([fit["tau"], fit["alpha"]])

    gradient = calibration_gradient(released, *args)
    newton = released - np.linalg.solve(calibration_hessian(released, *args), gradient)

    rows.append({
        "query-id": query_id,
        "affine_residual": residual,
        "converged": fit["converged"],
        "ours_gradient_norm": fit["gradient_norm"],
        "released_gradient_norm": projected_gradient_norm(released, gradient),
        "loss_gap": calibration_loss(released, *args) - fit["loss"],
        "parameter_gap": np.max(np.abs(released - ours)),
        "newton_gap": np.max(np.abs(newton - ours)),
        "theta_gap": np.max(np.abs(
            np.polyval(released, query_pool["bt_score"])
            - (ours[0] * query_pool["bt_score"] + ours[1])
        ))
    })

results = pd.DataFrame(rows)

print(f"Queries: {len(results)}, all converged: {results['converged'].all()}")
print(results.drop(columns=["query-id", "converged"]).describe(percentiles=[0.5, 0.9]).T[["min", "50%", "90%", "max"]].to_string())

worst = results.sort_values("theta_gap", ascending=False).head(3)
print("\nLargest theta gaps:")
print(worst[["query-id", "theta_gap", "parameter_gap", "newton_gap", "released_gradient_norm", "loss_gap"]].to_string(index=False))
