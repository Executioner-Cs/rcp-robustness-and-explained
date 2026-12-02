import glob
from time import perf_counter

import numpy as np
import pandas as pd

from scipy.special import expit
from scipy.stats import norm

from src.pipeline import load_task, score_queries, CRITERION_COLUMNS
from src.uncertainty import paired_contrasts

from experiments.synthetic_coverage import (
    group_clusters,
    sample_clusters,
    fit_and_score,
    MIN_VARIANCE
)


# Formal run of PROTOCOL.md section A3. Same design as the pilot in
# experiments/synthetic_coverage.py; only seed and sizes differ.
SEED = 20261205
OUTER_REPLICATES = 200
BOOTSTRAP_REPLICATES = 100
CONFIDENCE_LEVEL = 0.95
ACCEPTANCE_BAND = (0.925, 0.975)

PART_DIRECTORY = "results/synthetic/coverage_formal"
OUTPUT = "results/synthetic/joint_coverage_formal"

# Usage, from the repository root (create the part directory first).
# Run parts in parallel, then merge once every part exists:
#   python -c "from experiments.synthetic_coverage_formal import run_part; run_part(0, 34)"
#   python -c "from experiments.synthetic_coverage_formal import merge_all; merge_all()"


def setup():
    observations, candidates, rerankers, _, _ = load_task(
        "NanoFiQA2018Retrieval"
    )

    with np.load("results/fiqa/joint_bootstrap_pilot.npz") as data:
        query_ids = data["query_ids"].tolist()
        generating_parameters = data["reference_parameters"].copy()
        gamma = data["reference_gamma"].copy()
        beta = data["reference_beta"].copy()
        saved_reference = data["reference"].copy()
        saved_model_pairs = data["model_pairs"].copy()

    number_of_queries = len(query_ids)

    assert set(query_ids) == set(observations["query-id"].unique())
    assert len(set(query_ids)) == number_of_queries

    generating_tau = generating_parameters[:number_of_queries]
    generating_alpha = generating_parameters[
        number_of_queries:2 * number_of_queries
    ]

    oracle_parameters = pd.DataFrame({
        "query-id": query_ids,
        "tau": generating_tau,
        "alpha": generating_alpha
    })

    oracle_contrasts = paired_contrasts(
        score_queries(oracle_parameters, candidates, rerankers, gamma, beta)
    ).loc[query_ids]

    oracle = oracle_contrasts.to_numpy()

    np.testing.assert_array_equal(
        np.asarray(oracle_contrasts.columns.tolist(), dtype=str),
        saved_model_pairs
    )
    np.testing.assert_allclose(oracle, saved_reference, atol=1e-12, rtol=0)

    # All draws are generated up front, so splitting the outer
    # datasets into parts cannot change any result.
    rng = np.random.default_rng(SEED)

    outer_draws = rng.integers(
        0, number_of_queries, size=(OUTER_REPLICATES, number_of_queries)
    )
    bootstrap_draws = rng.integers(
        0, number_of_queries,
        size=(OUTER_REPLICATES, BOOTSTRAP_REPLICATES, number_of_queries)
    )
    response_seeds = rng.integers(0, 2**32, size=OUTER_REPLICATES)

    return {
        "observations": observations,
        "candidates": candidates,
        "rerankers": rerankers,
        "query_ids": query_ids,
        "generating_parameters": generating_parameters,
        "generating_tau": generating_tau,
        "generating_alpha": generating_alpha,
        "gamma": gamma,
        "beta": beta,
        "oracle": oracle,
        "oracle_contrasts": oracle_contrasts,
        "outer_draws": outer_draws,
        "bootstrap_draws": bootstrap_draws,
        "response_seeds": response_seeds
    }


def run_part(start, stop):
    s = setup()

    query_ids = s["query_ids"]
    number_of_queries = len(query_ids)
    oracle = s["oracle"]
    number_of_pairs = oracle.shape[1]
    gamma, beta = s["gamma"], s["beta"]

    population_groups = group_clusters(
        s["observations"], s["candidates"], s["rerankers"]
    )

    sample_ids = [f"{index:04d}" for index in range(number_of_queries)]
    sample_mapping = {query_id: index for index, query_id in enumerate(sample_ids)}

    indices = np.arange(start, stop)
    count = len(indices)

    estimates = np.empty((count, number_of_pairs))
    sampled_oracle_means = np.empty_like(estimates)
    fixed_draws = np.empty((count, BOOTSTRAP_REPLICATES, number_of_pairs))
    refit_draws = np.empty_like(fixed_draws)
    outer_gradients = np.empty(count)
    bootstrap_gradients = np.empty((count, BOOTSTRAP_REPLICATES))
    outer_boundary_counts = np.zeros(count, dtype=int)
    bootstrap_boundary_counts = np.zeros((count, BOOTSTRAP_REPLICATES), dtype=int)
    runtimes = np.empty(count)

    for position, outer_index in enumerate(indices):
        outer_start = perf_counter()
        draw = s["outer_draws"][outer_index]

        source_ids = [query_ids[index] for index in draw]

        synthetic_observations, synthetic_candidates, synthetic_rerankers = (
            sample_clusters(population_groups, source_ids, sample_ids)
        )

        synthetic_indices = synthetic_observations["query-id"].map(
            sample_mapping
        ).to_numpy(dtype=int)

        synthetic_bt_scores = synthetic_observations[
            "tournament_score"
        ].to_numpy(dtype=float)

        # Each sampled occurrence receives independently generated answers.
        theta = (
            s["generating_tau"][draw][synthetic_indices] * synthetic_bt_scores
            + s["generating_alpha"][draw][synthetic_indices]
        )
        probabilities = expit(gamma * (theta[:, None] - beta))

        response_rng = np.random.default_rng(s["response_seeds"][outer_index])
        synthetic_observations[CRITERION_COLUMNS] = response_rng.binomial(
            1, probabilities
        )

        sampled_oracle_means[position] = oracle[draw].mean(axis=0)

        # Fit from a neutral start; true parameters are not fitting inputs.
        outer_fit, outer_contrasts = fit_and_score(
            synthetic_observations,
            synthetic_candidates,
            synthetic_rerankers,
            sample_ids
        )

        assert outer_contrasts.columns.equals(s["oracle_contrasts"].columns)

        outer_array = outer_contrasts.to_numpy()
        estimates[position] = outer_array.mean(axis=0)
        outer_gradients[position] = outer_fit["gradient_norm"]
        outer_boundary_counts[position] = outer_fit["at_bound"].sum()

        # Resample the realised clusters; no fresh answers in the bootstrap.
        synthetic_groups = group_clusters(
            synthetic_observations, synthetic_candidates, synthetic_rerankers
        )

        item_parameters = outer_fit["parameters"][2 * number_of_queries:]

        for bootstrap_index, inner_draw in enumerate(
            s["bootstrap_draws"][outer_index]
        ):
            fixed_draws[position, bootstrap_index] = (
                outer_array[inner_draw].mean(axis=0)
            )

            inner_source_ids = [sample_ids[index] for index in inner_draw]

            bootstrap_observations, bootstrap_candidates, bootstrap_rerankers = (
                sample_clusters(synthetic_groups, inner_source_ids, sample_ids)
            )

            initialization = np.concatenate([
                outer_fit["tau"][inner_draw],
                outer_fit["alpha"][inner_draw],
                item_parameters
            ])

            bootstrap_fit, bootstrap_contrasts = fit_and_score(
                bootstrap_observations,
                bootstrap_candidates,
                bootstrap_rerankers,
                sample_ids,
                initial_parameters=initialization
            )

            assert bootstrap_contrasts.columns.equals(s["oracle_contrasts"].columns)

            refit_draws[position, bootstrap_index] = (
                bootstrap_contrasts.to_numpy().mean(axis=0)
            )
            bootstrap_gradients[position, bootstrap_index] = bootstrap_fit["gradient_norm"]
            bootstrap_boundary_counts[position, bootstrap_index] = (
                bootstrap_fit["at_bound"].sum()
            )

        runtimes[position] = perf_counter() - outer_start

        print(
            f"Dataset {outer_index + 1}/{OUTER_REPLICATES} "
            f"runtime {runtimes[position]:.1f} s",
            flush=True
        )

    with open(f"{PART_DIRECTORY}/part_{start:03d}_{stop:03d}.npz", "xb") as file:
        np.savez_compressed(
            file,
            outer_indices=indices,
            estimates=estimates,
            sampled_oracle_means=sampled_oracle_means,
            fixed_draws=fixed_draws,
            refit_draws=refit_draws,
            outer_gradients=outer_gradients,
            bootstrap_gradients=bootstrap_gradients,
            outer_boundary_counts=outer_boundary_counts,
            bootstrap_boundary_counts=bootstrap_boundary_counts,
            runtimes=runtimes
        )


def merge(part_files):
    s = setup()
    oracle = s["oracle"]
    truth = oracle.mean(axis=0)
    model_pairs = s["oracle_contrasts"].columns.tolist()

    parts = [dict(np.load(path)) for path in part_files]
    order = np.argsort([part["outer_indices"][0] for part in parts])
    parts = [parts[index] for index in order]

    def stack(key):
        return np.concatenate([part[key] for part in parts])

    outer_indices = stack("outer_indices")

    if not np.array_equal(outer_indices, np.arange(OUTER_REPLICATES)):
        raise ValueError("Parts must cover every outer dataset exactly once")

    estimates = stack("estimates")
    sampled_oracle_means = stack("sampled_oracle_means")
    fixed_draws = stack("fixed_draws")
    refit_draws = stack("refit_draws")
    outer_gradients = stack("outer_gradients")
    bootstrap_gradients = stack("bootstrap_gradients")
    outer_boundary_counts = stack("outer_boundary_counts")
    bootstrap_boundary_counts = stack("bootstrap_boundary_counts")
    runtimes = stack("runtimes")

    # From here on the computation follows the pilot's summary exactly.
    fixed_variance = fixed_draws.var(axis=1, ddof=1)
    refit_variance = refit_draws.var(axis=1, ddof=1)

    valid = fixed_variance > MIN_VARIANCE
    kappa = np.divide(
        refit_variance, fixed_variance,
        out=np.full_like(fixed_variance, np.nan), where=valid
    )

    critical_value = norm.ppf((1 + CONFIDENCE_LEVEL) / 2)

    fixed_half_width = critical_value * np.sqrt(fixed_variance)
    refit_half_width = critical_value * np.sqrt(refit_variance)

    fixed_lower = estimates - fixed_half_width
    fixed_upper = estimates + fixed_half_width
    refit_lower = estimates - refit_half_width
    refit_upper = estimates + refit_half_width

    fixed_covered = (fixed_lower <= truth) & (truth <= fixed_upper)
    refit_covered = (refit_lower <= truth) & (truth <= refit_upper)

    fixed_coverage = fixed_covered.mean(axis=0)
    refit_coverage = refit_covered.mean(axis=0)

    estimation_error = estimates - truth
    conditional_calibration_error = estimates - sampled_oracle_means

    summary = pd.DataFrame({
        "model_a": [pair[0] for pair in model_pairs],
        "model_b": [pair[1] for pair in model_pairs],
        "oracle_contrast": truth,
        "fixed_coverage": fixed_coverage,
        "refit_coverage": refit_coverage,
        "coverage_difference": refit_coverage - fixed_coverage,
        "mean_fixed_variance": fixed_variance.mean(axis=0),
        "mean_refit_variance": refit_variance.mean(axis=0),
        "empirical_sampling_variance": estimates.var(axis=0, ddof=1),
        "median_kappa": np.nanmedian(kappa, axis=0),
        "bias": estimation_error.mean(axis=0),
        "calibration_bias": conditional_calibration_error.mean(axis=0),
        "rmse": np.sqrt((estimation_error**2).mean(axis=0)),
        "mean_fixed_interval_width": 2 * fixed_half_width.mean(axis=0),
        "mean_refit_interval_width": 2 * refit_half_width.mean(axis=0)
    })

    low, high = ACCEPTANCE_BAND
    verdict = {}

    for branch, covered, coverage in [
        ("fixed", fixed_covered, fixed_coverage),
        ("refit", refit_covered, refit_coverage)
    ]:
        mean_coverage = float(covered.mean())
        verdict[branch] = {
            "mean_coverage": mean_coverage,
            "median_pair_coverage": float(np.median(coverage)),
            "min_pair_coverage": float(coverage.min()),
            "pairs_below_band": int((coverage < low).sum()),
            "calibrated": bool(low <= mean_coverage <= high)
        }

    fixed_ok = verdict["fixed"]["calibrated"]
    refit_ok = verdict["refit"]["calibrated"]

    # Pre-specified interpretation, PROTOCOL.md section A3.
    if fixed_ok and refit_ok:
        outcome = 1
    elif verdict["fixed"]["mean_coverage"] < low and refit_ok:
        outcome = 2
    elif not refit_ok:
        outcome = 3
    else:
        outcome = 4

    for branch in ["fixed", "refit"]:
        print(branch, verdict[branch])
    print("Pre-specified outcome:", outcome)
    print("Maximum outer gradient:", outer_gradients.max())
    print("Maximum bootstrap gradient:", bootstrap_gradients.max())
    print("Total boundary fits:", outer_boundary_counts.sum() + bootstrap_boundary_counts.sum())
    print("Median dataset runtime:", np.median(runtimes))

    summary.to_csv(f"{OUTPUT}_summary.csv", index=False, mode="x")

    with open(f"{OUTPUT}.npz", "xb") as file:
        np.savez_compressed(
            file,
            seed=SEED,
            confidence_level=CONFIDENCE_LEVEL,
            acceptance_band=np.asarray(ACCEPTANCE_BAND),
            minimum_variance=MIN_VARIANCE,
            query_ids=np.asarray(s["query_ids"], dtype=str),
            model_pairs=np.asarray(model_pairs, dtype=str),
            generating_parameters=s["generating_parameters"],
            gamma=s["gamma"],
            beta=s["beta"],
            oracle=oracle,
            truth=truth,
            outer_draws=s["outer_draws"],
            bootstrap_draws=s["bootstrap_draws"],
            response_seeds=s["response_seeds"],
            estimates=estimates,
            sampled_oracle_means=sampled_oracle_means,
            fixed_draws=fixed_draws,
            refit_draws=refit_draws,
            kappa=kappa,
            fixed_covered=fixed_covered,
            refit_covered=refit_covered,
            fixed_mean_coverage=verdict["fixed"]["mean_coverage"],
            refit_mean_coverage=verdict["refit"]["mean_coverage"],
            outcome=outcome,
            outer_gradients=outer_gradients,
            bootstrap_gradients=bootstrap_gradients,
            outer_boundary_counts=outer_boundary_counts,
            bootstrap_boundary_counts=bootstrap_boundary_counts,
            runtimes=runtimes
        )


def merge_all():
    merge(sorted(glob.glob(f"{PART_DIRECTORY}/part_*.npz")))
