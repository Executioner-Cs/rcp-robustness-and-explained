import numpy as np

from src.pipeline import load_task
from src.sampling import (
    sample_phase_calls,
    sample_phase_calls_weighted,
    window_covariate
)


def window_counts(sampled):
    return sampled.groupby(["query-id", sampled["call_index"] >= 50]).size()


def test_weighted_removal_on_fiqa():
    observations, candidates, _, _, _ = load_task("NanoFiQA2018Retrieval")
    pool_sizes = candidates.groupby("query-id").size()

    for phase_one, phase_two in [(0.5, 0.0), (1.0, 0.5), (0.25, 0.0)]:
        uniform = sample_phase_calls(observations, pool_sizes, phase_one, phase_two, seed=1)

        for covariate in ["score", "outcome"]:
            for strength in [0.0, 1.0, 3.0]:
                sampled = sample_phase_calls_weighted(
                    observations, pool_sizes, phase_one, phase_two,
                    seed=1, covariate=covariate, strength=strength
                )

                # Matched budget: same windows per query and phase as M0.
                assert window_counts(sampled).equals(window_counts(uniform))

                # Whole windows only.
                assert (sampled.groupby(["query-id", "call_index"]).size() == 10).all()

                # Deterministic for a fixed seed.
                again = sample_phase_calls_weighted(
                    observations, pool_sizes, phase_one, phase_two,
                    seed=1, covariate=covariate, strength=strength
                )
                assert again.equals(sampled)

    # Strength 0 ignores the covariate entirely.
    by_score = sample_phase_calls_weighted(observations, pool_sizes, 0.5, 0.0, 7, "score", 0.0)
    by_outcome = sample_phase_calls_weighted(observations, pool_sizes, 0.5, 0.0, 7, "outcome", 0.0)
    assert by_score.equals(by_outcome)

    print("Weighted removal keeps budgets, whole windows and determinism.")


def test_strong_selection_keeps_high_covariate_windows():
    observations, candidates, _, _, _ = load_task("NanoFiQA2018Retrieval")
    pool_sizes = candidates.groupby("query-id").size()

    for covariate in ["score", "outcome"]:
        sampled = sample_phase_calls_weighted(
            observations, pool_sizes, 0.5, 0.0, seed=3, covariate=covariate, strength=1e6
        )

        checked = 0

        for query_id, group in observations.groupby("query-id"):
            calls = np.sort(group.loc[group["call_index"] < 50, "call_index"].unique())
            z = window_covariate(group, calls, covariate)
            kept = np.isin(calls, sampled.loc[sampled["query-id"] == query_id, "call_index"])

            if kept.any() and (~kept).any() and z.std() > 0:
                # With an overwhelming weight the kept windows are the top ones;
                # the noise only breaks exact ties.
                assert z[kept].min() >= z[~kept].max() - 1e-12
                checked += 1

        assert checked > 0

    print("Strong selection keeps the highest-covariate windows.")


if __name__ == "__main__":
    test_weighted_removal_on_fiqa()
    test_strong_selection_keeps_high_covariate_windows()
    print("All missingness checks passed.")
