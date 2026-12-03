
import json

import numpy as np
import pandas as pd

from itertools import combinations
from scipy.stats import kendalltau

from src.pipeline import REVISION, load_task, evaluate
from src.sampling import sample_calls


# Experiment configuration

task = "NanoFiQA2018Retrieval"
fraction = 0.5
seed = 42
k = 10

observations, candidates, rerankers, gamma, beta = load_task(task)


# Full-evidence experiment

print("Running full-evidence calibration...")

full_results, full_fits = evaluate(observations, candidates, rerankers, gamma, beta, k)
print("Max projected gradient norm:", full_fits["gradient_norm"].max())


# Reduced-evidence experiment

print("Sampling judgment calls...")

reduced_observations = sample_calls(
    observations,
    fraction=fraction,
    seed=seed
)

original_call_sizes = observations.groupby(
    ["query-id", "call_index"]
).size()

retained_call_sizes = reduced_observations.groupby(
    ["query-id", "call_index"]
).size()

assert retained_call_sizes.eq(
    original_call_sizes.loc[retained_call_sizes.index]
).all()

assert set(reduced_observations["query-id"]) == set(
    observations["query-id"]
)

original_calls = len(original_call_sizes)
retained_calls = len(retained_call_sizes)
retained_fraction = retained_calls / original_calls

print("Original calls:", original_calls)
print("Retained calls:", retained_calls)
print("Removed calls:", original_calls - retained_calls)
print("Retained fraction:", retained_fraction)

print("Running reduced-evidence calibration...")

reduced_results, reduced_fits = evaluate(reduced_observations, candidates, rerankers, gamma, beta, k)
print("Max projected gradient norm:", reduced_fits["gradient_norm"].max())


# Validate comparable evaluation results

result_keys = ["model", "query-id"]

assert not full_results.duplicated(result_keys).any()
assert not reduced_results.duplicated(result_keys).any()

assert set(zip(
    full_results["model"], full_results["query-id"]
)) == set(zip(
    reduced_results["model"], reduced_results["query-id"]
))


# Generate leaderboards

full_scores = full_results.groupby("model")["rcp_ndcg"].mean()

reduced_scores = reduced_results.groupby("model")["rcp_ndcg"].mean()

comparison = pd.DataFrame({
    "full_score": full_scores,
    "reduced_score": reduced_scores
})

comparison["score_change_pp"] = (
    comparison["reduced_score"] - comparison["full_score"]
) * 100

comparison["full_rank"] = comparison["full_score"].rank(
    ascending=False,
    method="average"
)

comparison["reduced_rank"] = comparison["reduced_score"].rank(
    ascending=False,
    method="average"
)

comparison["rank_change"] = (
    comparison["full_rank"] - comparison["reduced_rank"]
)

comparison = comparison.sort_values("full_rank")

print("\nLeaderboard comparison:")
print(comparison.round(6).to_string())


# Measure pairwise ranking reversals

reversals = []
tie_changes = 0
total_pairs = 0

for model_a, model_b in combinations(comparison.index, 2):

    full_difference = full_scores[model_a] - full_scores[model_b]

    reduced_difference = (
        reduced_scores[model_a] - reduced_scores[model_b]
    )

    total_pairs += 1

    if full_difference * reduced_difference < 0:
        reversals.append((model_a, model_b))

    if (full_difference == 0) != (reduced_difference == 0):
        tie_changes += 1

reversal_rate = len(reversals) / total_pairs


# Measure ranking agreement

tau_b = kendalltau(
    comparison["full_score"],
    comparison["reduced_score"],
    variant="b"
).statistic


# Measure score drift

mean_absolute_drift = comparison["score_change_pp"].abs().mean()

max_absolute_drift = comparison["score_change_pp"].abs().max()


# Print experimental results

print("\nRanking stability results:")

print("Total pairs:", total_pairs)
print("Ranking reversals:", len(reversals))
print("Reversal rate:", reversal_rate)
print("Reversed pairs:", reversals)
print("Tie changes:", tie_changes)
print("Kendall tau-b:", tau_b)
print("Mean absolute score drift (pp):", mean_absolute_drift)
print("Maximum absolute score drift (pp):", max_absolute_drift)


# Save experimental results

full_results.to_csv(
    "results/pilot/full_query_scores.csv",
    index=False,
    mode="x"
)

reduced_results.to_csv(
    "results/pilot/reduced_query_scores.csv",
    index=False,
    mode="x"
)

comparison.to_csv(
    "results/pilot/leaderboard_comparison.csv",
    mode="x"
)


# Save experiment configuration and summary

summary = {
    "task": task,
    "dataset_revision": REVISION,
    "seed": seed,
    "ndcg_cutoff": k,
    "requested_fraction": fraction,
    "retained_fraction": retained_fraction,
    "original_calls": original_calls,
    "retained_calls": retained_calls,
    "removed_calls": original_calls - retained_calls,
    "num_queries": int(observations["query-id"].nunique()),
    "num_models": len(comparison),
    "num_candidates": len(candidates),
    "total_pairs": total_pairs,
    "ranking_reversals": len(reversals),
    "reversal_rate": reversal_rate,
    "reversed_pairs": reversals,
    "tie_changes": tie_changes,
    "kendall_tau_b": float(tau_b) if np.isfinite(tau_b) else None,
    "mean_absolute_score_drift_pp": float(mean_absolute_drift),
    "max_absolute_score_drift_pp": float(max_absolute_drift),
    "fixed_tournament_scores": True,
    "fixed_item_parameters": True
}

with open("results/pilot/summary.json", "x") as file:
    json.dump(summary, file, indent=4, allow_nan=False)

print("\nPilot experiment completed.")
print("Results saved to results/pilot/")
