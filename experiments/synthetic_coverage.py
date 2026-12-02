from time import perf_counter

import numpy as np
import pandas as pd

from scipy.special import expit
from scipy.stats import norm

from src.pipeline import (
    load_task,
    score_queries,
    CRITERION_COLUMNS
)

from src.joint_calibration import (
    fit_joint_calibration,
    GRADIENT_TOLERANCE
)

from src.uncertainty import paired_contrasts


SEED = 20261130
OUTER_REPLICATES = 10
BOOTSTRAP_REPLICATES = 20
CONFIDENCE_LEVEL = 0.95
MIN_VARIANCE = 1e-12


def group_clusters(observations, candidates, rerankers):
    return [
        {
            query_id: group
            for query_id, group in frame.groupby("query-id")
        }
        for frame in [
            observations,
            candidates,
            rerankers
        ]
    ]


def sample_clusters(groups, source_ids, target_ids):
    sampled = []

    for group in groups:
        frames = []

        for source_id, target_id in zip(
            source_ids, target_ids, strict=True
        ):
            frames.append(
                group[source_id].assign(
                    **{"query-id": target_id}
                )
            )

        sampled.append(
            pd.concat(frames, ignore_index=True)
        )

    return sampled


def fit_and_score(
    observations,
    candidates,
    rerankers,
    query_ids,
    initial_parameters=None
):
    query_mapping = {
        query_id: index
        for index, query_id in enumerate(query_ids)
    }

    query_indices = observations["query-id"].map(
        query_mapping
    ).to_numpy(dtype=int)

    bt_scores = observations[
        "tournament_score"
    ].to_numpy(dtype=float)

    judgments = observations[
        CRITERION_COLUMNS
    ].to_numpy(dtype=float)

    result = fit_joint_calibration(
        bt_scores,
        judgments,
        query_indices,
        len(query_ids),
        initial_parameters=initial_parameters
    )

    if not result["converged"]:
        raise RuntimeError(
            "Joint calibration failed: "
            f"{result['gradient_norm']}"
        )

    assert (
        result["gradient_norm"] <= GRADIENT_TOLERANCE
    )

    parameters = pd.DataFrame({
        "query-id": query_ids,
        "tau": result["tau"],
        "alpha": result["alpha"]
    })

    scores = score_queries(
        parameters,
        candidates,
        rerankers,
        result["gamma"],
        result["beta"]
    )

    contrasts = paired_contrasts(scores).loc[query_ids]

    assert np.isfinite(contrasts.to_numpy()).all()

    return result, contrasts


if __name__ == "__main__":
    start = perf_counter()

    rng = np.random.default_rng(SEED)

    observations, candidates, rerankers, _, _ = load_task(
        "NanoFiQA2018Retrieval"
    )

    # Use the validated full-evidence joint fit from M8
    # as the known synthetic generating parameters.
    with np.load(
        "results/fiqa/joint_bootstrap_pilot.npz"
    ) as data:

        query_ids = data["query_ids"].tolist()

        generating_parameters = data[
            "reference_parameters"
        ].copy()

        gamma = data["reference_gamma"].copy()
        beta = data["reference_beta"].copy()

        saved_reference = data["reference"].copy()
        saved_model_pairs = data["model_pairs"].copy()

    number_of_queries = len(query_ids)

    assert set(query_ids) == set(
        observations["query-id"].unique()
    )

    assert len(set(query_ids)) == number_of_queries

    generating_tau = generating_parameters[
        :number_of_queries
    ]

    generating_alpha = generating_parameters[
        number_of_queries:2 * number_of_queries
    ]

    oracle_parameters = pd.DataFrame({
        "query-id": query_ids,
        "tau": generating_tau,
        "alpha": generating_alpha
    })

    # Calculate oracle scores from known generating gains.
    oracle_scores = score_queries(
        oracle_parameters,
        candidates,
        rerankers,
        gamma,
        beta
    )

    oracle_contrasts = paired_contrasts(
        oracle_scores
    ).loc[query_ids]

    oracle = oracle_contrasts.to_numpy()

    model_pairs = oracle_contrasts.columns.tolist()

    number_of_pairs = len(model_pairs)

    np.testing.assert_array_equal(
        np.asarray(model_pairs, dtype=str),
        saved_model_pairs
    )

    np.testing.assert_allclose(
        oracle,
        saved_reference,
        atol=1e-12,
        rtol=0
    )

    # The population is uniform over the 50 FiQA templates.
    truth = oracle.mean(axis=0)

    assert np.isfinite(truth).all()

    print("Synthetic population size:", number_of_queries)
    print("Model pairs:", number_of_pairs)
    print("Outer replicates:", OUTER_REPLICATES)
    print("Bootstrap replicates:", BOOTSTRAP_REPLICATES)
    print("Seed:", SEED)
    print("Oracle reconstruction passed")

    population_groups = group_clusters(
        observations,
        candidates,
        rerankers
    )

    sample_ids = [
        f"{index:04d}"
        for index in range(number_of_queries)
    ]

    outer_draws = rng.integers(
        0,
        number_of_queries,
        size=(OUTER_REPLICATES, number_of_queries)
    )

    bootstrap_draws = rng.integers(
        0,
        number_of_queries,
        size=(
            OUTER_REPLICATES,
            BOOTSTRAP_REPLICATES,
            number_of_queries
        )
    )

    response_seeds = rng.integers(
        0,
        2**32,
        size=OUTER_REPLICATES
    )

    estimates = np.empty(
        (OUTER_REPLICATES, number_of_pairs)
    )

    sampled_oracle_means = np.empty_like(estimates)

    fixed_draws = np.empty(
        (
            OUTER_REPLICATES,
            BOOTSTRAP_REPLICATES,
            number_of_pairs
        )
    )

    refit_draws = np.empty_like(fixed_draws)

    outer_gradients = np.empty(OUTER_REPLICATES)

    bootstrap_gradients = np.empty(
        (OUTER_REPLICATES, BOOTSTRAP_REPLICATES)
    )

    outer_boundary_counts = np.zeros(
        OUTER_REPLICATES, dtype=int
    )

    bootstrap_boundary_counts = np.zeros(
        (OUTER_REPLICATES, BOOTSTRAP_REPLICATES),
        dtype=int
    )

    runtimes = np.empty(OUTER_REPLICATES)

    sample_mapping = {
        query_id: index
        for index, query_id in enumerate(sample_ids)
    }

    for outer_index, draw in enumerate(outer_draws):

        outer_start = perf_counter()

        print(
            f"\nSynthetic dataset "
            f"{outer_index + 1}/{OUTER_REPLICATES}"
        )

        source_ids = [
            query_ids[index] for index in draw
        ]

        (
            synthetic_observations,
            synthetic_candidates,
            synthetic_rerankers
        ) = sample_clusters(
            population_groups,
            source_ids,
            sample_ids
        )

        synthetic_indices = synthetic_observations[
            "query-id"
        ].map(
            sample_mapping
        ).to_numpy(dtype=int)

        synthetic_bt_scores = synthetic_observations[
            "tournament_score"
        ].to_numpy(dtype=float)

        # Each sampled occurrence receives independently
        # generated judgment responses.
        theta = (
            generating_tau[draw][synthetic_indices]
            * synthetic_bt_scores
            + generating_alpha[draw][synthetic_indices]
        )

        probabilities = expit(
            gamma * (theta[:, None] - beta)
        )

        response_rng = np.random.default_rng(
            response_seeds[outer_index]
        )

        simulated_judgments = response_rng.binomial(
            1, probabilities
        )

        synthetic_observations[CRITERION_COLUMNS] = (
            simulated_judgments
        )

        sampled_oracle_means[outer_index] = (
            oracle[draw].mean(axis=0)
        )

        # Fit from neutral initialization.
        # The true parameters are not used as fitting inputs.
        outer_fit, outer_contrasts = fit_and_score(
            synthetic_observations,
            synthetic_candidates,
            synthetic_rerankers,
            sample_ids
        )

        assert outer_contrasts.columns.equals(
            oracle_contrasts.columns
        )

        outer_array = outer_contrasts.to_numpy()

        estimates[outer_index] = outer_array.mean(axis=0)

        outer_gradients[outer_index] = (
            outer_fit["gradient_norm"]
        )

        outer_boundary_counts[outer_index] = (
            outer_fit["at_bound"].sum()
        )

        # Resample the realised synthetic clusters.
        # Do not generate fresh responses inside the bootstrap.
        synthetic_groups = group_clusters(
            synthetic_observations,
            synthetic_candidates,
            synthetic_rerankers
        )

        item_parameters = outer_fit["parameters"][
            2 * number_of_queries:
        ]

        for bootstrap_index, inner_draw in enumerate(
            bootstrap_draws[outer_index]
        ):

            # Fixed-gain bootstrap.
            fixed_draws[
                outer_index, bootstrap_index
            ] = outer_array[inner_draw].mean(axis=0)

            inner_source_ids = [
                sample_ids[index]
                for index in inner_draw
            ]

            (
                bootstrap_observations,
                bootstrap_candidates,
                bootstrap_rerankers
            ) = sample_clusters(
                synthetic_groups,
                inner_source_ids,
                sample_ids
            )

            initialization = np.concatenate([
                outer_fit["tau"][inner_draw],
                outer_fit["alpha"][inner_draw],
                item_parameters
            ])

            # Joint-refit bootstrap.
            bootstrap_fit, bootstrap_contrasts = (
                fit_and_score(
                    bootstrap_observations,
                    bootstrap_candidates,
                    bootstrap_rerankers,
                    sample_ids,
                    initial_parameters=initialization
                )
            )

            assert bootstrap_contrasts.columns.equals(
                oracle_contrasts.columns
            )

            refit_draws[
                outer_index, bootstrap_index
            ] = bootstrap_contrasts.to_numpy().mean(axis=0)

            bootstrap_gradients[
                outer_index, bootstrap_index
            ] = bootstrap_fit["gradient_norm"]

            bootstrap_boundary_counts[
                outer_index, bootstrap_index
            ] = bootstrap_fit["at_bound"].sum()

            if (
                (bootstrap_index + 1) % 5 == 0
                or bootstrap_index + 1 == BOOTSTRAP_REPLICATES
            ):
                print(
                    f"Bootstrap "
                    f"{bootstrap_index + 1}/"
                    f"{BOOTSTRAP_REPLICATES}",
                    flush=True
                )

        runtimes[outer_index] = (
            perf_counter() - outer_start
        )

        print(
            "Dataset runtime:",
            runtimes[outer_index],
            flush=True
        )

    # Bootstrap estimates of sampling variance.
    fixed_variance = fixed_draws.var(
        axis=1, ddof=1
    )

    refit_variance = refit_draws.var(
        axis=1, ddof=1
    )

    valid = fixed_variance > MIN_VARIANCE

    kappa = np.divide(
        refit_variance,
        fixed_variance,
        out=np.full_like(fixed_variance, np.nan),
        where=valid
    )

    # Construct normal-approximation confidence intervals,
    # centred on the original synthetic dataset estimate.
    critical_value = norm.ppf(
        (1 + CONFIDENCE_LEVEL) / 2
    )

    fixed_half_width = (
        critical_value * np.sqrt(fixed_variance)
    )

    refit_half_width = (
        critical_value * np.sqrt(refit_variance)
    )

    fixed_lower = estimates - fixed_half_width
    fixed_upper = estimates + fixed_half_width

    refit_lower = estimates - refit_half_width
    refit_upper = estimates + refit_half_width

    # Coverage of the known population contrast.
    fixed_covered = (
        (fixed_lower <= truth)
        & (truth <= fixed_upper)
    )

    refit_covered = (
        (refit_lower <= truth)
        & (truth <= refit_upper)
    )

    fixed_coverage = fixed_covered.mean(axis=0)
    refit_coverage = refit_covered.mean(axis=0)

    # Diagnose finite-evidence estimation error separately
    # from variation in the sampled query population.
    estimation_error = estimates - truth

    conditional_calibration_error = (
        estimates - sampled_oracle_means
    )

    bias = estimation_error.mean(axis=0)

    calibration_bias = (
        conditional_calibration_error.mean(axis=0)
    )

    rmse = np.sqrt(
        (estimation_error**2).mean(axis=0)
    )

    empirical_variance = estimates.var(
        axis=0, ddof=1
    )

    summary = pd.DataFrame({
        "model_a": [
            pair[0] for pair in model_pairs
        ],
        "model_b": [
            pair[1] for pair in model_pairs
        ],
        "oracle_contrast": truth,
        "fixed_coverage": fixed_coverage,
        "refit_coverage": refit_coverage,
        "coverage_difference": (
            refit_coverage - fixed_coverage
        ),
        "mean_fixed_variance": (
            fixed_variance.mean(axis=0)
        ),
        "mean_refit_variance": (
            refit_variance.mean(axis=0)
        ),
        "empirical_sampling_variance": (
            empirical_variance
        ),
        "median_kappa": np.nanmedian(
            kappa, axis=0
        ),
        "bias": bias,
        "calibration_bias": calibration_bias,
        "rmse": rmse,
        "mean_fixed_interval_width": (
            2 * fixed_half_width.mean(axis=0)
        ),
        "mean_refit_interval_width": (
            2 * refit_half_width.mean(axis=0)
        )
    })

    print("\nSynthetic coverage results")

    print(
        "Nominal coverage:",
        CONFIDENCE_LEVEL
    )

    print(
        "Mean fixed-gain coverage:",
        fixed_coverage.mean()
    )

    print(
        "Mean joint-refit coverage:",
        refit_coverage.mean()
    )

    print(
        "Median fixed-gain coverage:",
        np.median(fixed_coverage)
    )

    print(
        "Median joint-refit coverage:",
        np.median(refit_coverage)
    )

    print(
        "Fixed-only coverage events:",
        (fixed_covered & ~refit_covered).sum()
    )

    print(
        "Refit-only coverage events:",
        (refit_covered & ~fixed_covered).sum()
    )

    print(
        "Median kappa:",
        np.nanmedian(kappa)
    )

    print(
        "Usable kappa entries:",
        valid.sum()
    )

    print(
        "Median absolute population bias (pp):",
        np.median(np.abs(bias)) * 100
    )

    print(
        "Median absolute calibration bias (pp):",
        np.median(np.abs(calibration_bias)) * 100
    )

    print(
        "Maximum outer gradient:",
        outer_gradients.max()
    )

    print(
        "Maximum bootstrap gradient:",
        bootstrap_gradients.max()
    )

    print(
        "Total boundary fits:",
        outer_boundary_counts.sum()
        + bootstrap_boundary_counts.sum()
    )

    print(
        "Median dataset runtime:",
        np.median(runtimes)
    )

    summary.to_csv(
        "results/synthetic/joint_coverage_pilot_summary.csv",
        index=False
    )

    np.savez_compressed(
        "results/synthetic/joint_coverage_pilot.npz",
        seed=SEED,
        confidence_level=CONFIDENCE_LEVEL,
        minimum_variance=MIN_VARIANCE,
        query_ids=np.asarray(query_ids, dtype=str),
        model_pairs=np.asarray(model_pairs, dtype=str),
        generating_parameters=generating_parameters,
        gamma=gamma,
        beta=beta,
        oracle=oracle,
        truth=truth,
        outer_draws=outer_draws,
        bootstrap_draws=bootstrap_draws,
        response_seeds=response_seeds,
        estimates=estimates,
        sampled_oracle_means=sampled_oracle_means,
        fixed_draws=fixed_draws,
        refit_draws=refit_draws,
        fixed_variance=fixed_variance,
        refit_variance=refit_variance,
        kappa=kappa,
        fixed_lower=fixed_lower,
        fixed_upper=fixed_upper,
        refit_lower=refit_lower,
        refit_upper=refit_upper,
        fixed_covered=fixed_covered,
        refit_covered=refit_covered,
        outer_gradients=outer_gradients,
        bootstrap_gradients=bootstrap_gradients,
        outer_boundary_counts=outer_boundary_counts,
        bootstrap_boundary_counts=bootstrap_boundary_counts,
        runtimes=runtimes
    )

    print("\nSynthetic coverage pilot completed.")
    print("Elapsed seconds:", perf_counter() - start)
