from time import perf_counter

import numpy as np
import pandas as pd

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


SEED = 20261129
REPLICATES = 30
COLD_START_CHECKS = 3
MIN_VARIANCE = 1e-12


if __name__ == "__main__":
    start = perf_counter()

    observations, candidates, rerankers, gamma, beta = load_task(
        "NanoFiQA2018Retrieval"
    )

    query_ids = sorted(
        observations["query-id"].unique()
    )

    number_of_queries = len(query_ids)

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

    print("Queries:", number_of_queries)
    print("Binary responses:", judgments.size)
    print("Bootstrap replicates:", REPLICATES)
    print("Seed:", SEED)

    print("\nFitting full-evidence joint reference...")

    reference_fit = fit_joint_calibration(
        bt_scores,
        judgments,
        query_indices,
        number_of_queries
    )

    if not reference_fit["converged"]:
        raise RuntimeError(
            "Reference joint calibration failed"
        )

    reference_parameters = pd.DataFrame({
        "query-id": query_ids,
        "tau": reference_fit["tau"],
        "alpha": reference_fit["alpha"]
    })

    reference_scores = score_queries(
        reference_parameters,
        candidates,
        rerankers,
        reference_fit["gamma"],
        reference_fit["beta"]
    )

    reference_contrasts = paired_contrasts(
        reference_scores
    )

    reference_contrasts = reference_contrasts.loc[
        query_ids
    ]

    reference = reference_contrasts.to_numpy()

    model_pairs = reference_contrasts.columns.tolist()

    number_of_pairs = len(model_pairs)

    assert reference.shape == (
        number_of_queries,
        number_of_pairs
    )

    assert np.isfinite(reference).all()

    print("Reference loss:", reference_fit["loss"])

    print(
        "Reference projected gradient:",
        reference_fit["gradient_norm"]
    )

    print("Model pairs:", number_of_pairs)

    # Store complete query clusters.
    observation_groups = {
        query_id: group
        for query_id, group in observations.groupby(
            "query-id"
        )
    }

    candidate_groups = {
        query_id: group
        for query_id, group in candidates.groupby(
            "query-id"
        )
    }

    reranker_groups = {
        query_id: group
        for query_id, group in rerankers.groupby(
            "query-id"
        )
    }

    rng = np.random.default_rng(SEED)

    query_draws = rng.integers(
        0,
        number_of_queries,
        size=(REPLICATES, number_of_queries)
    )

    fixed_draws = np.empty(
        (REPLICATES, number_of_pairs)
    )

    refit_draws = np.empty_like(fixed_draws)

    refit_query_contrasts = np.empty(
        (
            REPLICATES,
            number_of_queries,
            number_of_pairs
        )
    )

    fitted_parameters = []

    diagnostics = []

    cold_start_diagnostics = []

    # Shared raw item coordinates from the reference fit.
    item_parameters = reference_fit["parameters"][
        2 * number_of_queries:
    ]

    print("\nRunning matched query-cluster bootstrap...")

    for replicate, draw in enumerate(query_draws):

        replicate_start = perf_counter()

        # Branch 1: reuse the reference gains and scores.
        fixed_draws[replicate] = reference[
            draw
        ].mean(axis=0)

        sampled_observations = []
        sampled_candidates = []
        sampled_rerankers = []

        # A repeated query receives a distinct bootstrap ID.
        bootstrap_ids = [
            f"{index:04d}"
            for index in range(number_of_queries)
        ]

        for index, source_index in enumerate(draw):

            source_id = query_ids[source_index]

            bootstrap_id = bootstrap_ids[index]

            sampled_observations.append(
                observation_groups[source_id].assign(
                    **{"query-id": bootstrap_id}
                )
            )

            sampled_candidates.append(
                candidate_groups[source_id].assign(
                    **{"query-id": bootstrap_id}
                )
            )

            sampled_rerankers.append(
                reranker_groups[source_id].assign(
                    **{"query-id": bootstrap_id}
                )
            )

        sampled_observations = pd.concat(
            sampled_observations,
            ignore_index=True
        )

        sampled_candidates = pd.concat(
            sampled_candidates,
            ignore_index=True
        )

        sampled_rerankers = pd.concat(
            sampled_rerankers,
            ignore_index=True
        )

        bootstrap_mapping = {
            query_id: index
            for index, query_id in enumerate(
                bootstrap_ids
            )
        }

        sampled_indices = sampled_observations[
            "query-id"
        ].map(
            bootstrap_mapping
        ).to_numpy(dtype=int)

        sampled_bt_scores = sampled_observations[
            "tournament_score"
        ].to_numpy(dtype=float)

        sampled_judgments = sampled_observations[
            CRITERION_COLUMNS
        ].to_numpy(dtype=float)

        assert np.array_equal(
            np.unique(sampled_indices),
            np.arange(number_of_queries)
        )

        assert (
            sampled_candidates["query-id"].nunique()
            == number_of_queries
        )

        # Warm-start query parameters from their source queries.
        initialization = np.concatenate([
            reference_fit["tau"][draw],
            reference_fit["alpha"][draw],
            item_parameters
        ])

        # Branch 2: jointly refit all parameters.
        fit_start = perf_counter()

        result = fit_joint_calibration(
            sampled_bt_scores,
            sampled_judgments,
            sampled_indices,
            number_of_queries,
            initial_parameters=initialization
        )

        fit_seconds = perf_counter() - fit_start

        if not result["converged"]:
            raise RuntimeError(
                f"Replicate {replicate + 1} failed convergence: "
                f"{result['gradient_norm']}"
            )

        assert (
            result["gradient_norm"]
            <= GRADIENT_TOLERANCE
        )

        parameters = pd.DataFrame({
            "query-id": bootstrap_ids,
            "tau": result["tau"],
            "alpha": result["alpha"]
        })

        scores = score_queries(
            parameters,
            sampled_candidates,
            sampled_rerankers,
            result["gamma"],
            result["beta"]
        )

        contrasts = paired_contrasts(scores)

        contrasts = contrasts.loc[bootstrap_ids]

        assert contrasts.columns.equals(
            reference_contrasts.columns
        )

        contrast_array = contrasts.to_numpy()

        assert contrast_array.shape == reference.shape
        assert np.isfinite(contrast_array).all()

        refit_query_contrasts[replicate] = contrast_array

        refit_draws[replicate] = contrast_array.mean(
            axis=0
        )

        fitted_parameters.append(
            result["parameters"].copy()
        )

        # Verify that warm-starting does not change the
        # solution for the first three bootstrap replicates.
        if replicate < COLD_START_CHECKS:

            print(
                f"\nCold-start verification "
                f"for replicate {replicate + 1}..."
            )

            cold_start = perf_counter()

            cold_result = fit_joint_calibration(
                sampled_bt_scores,
                sampled_judgments,
                sampled_indices,
                number_of_queries
            )

            cold_seconds = perf_counter() - cold_start

            if not cold_result["converged"]:
                raise RuntimeError(
                    "Cold-start calibration failed"
                )

            cold_parameters = pd.DataFrame({
                "query-id": bootstrap_ids,
                "tau": cold_result["tau"],
                "alpha": cold_result["alpha"]
            })

            cold_scores = score_queries(
                cold_parameters,
                sampled_candidates,
                sampled_rerankers,
                cold_result["gamma"],
                cold_result["beta"]
            )

            cold_contrasts = paired_contrasts(
                cold_scores
            ).loc[bootstrap_ids]

            assert cold_contrasts.columns.equals(
                contrasts.columns
            )

            loss_difference = abs(
                result["loss"] - cold_result["loss"]
            )

            contrast_difference = np.abs(
                contrast_array
                - cold_contrasts.to_numpy()
            ).max()

            print(
                "Warm/cold loss difference:",
                loss_difference
            )

            print(
                "Warm/cold maximum contrast difference:",
                contrast_difference
            )

            print("Warm-start seconds:", fit_seconds)
            print("Cold-start seconds:", cold_seconds)

            cold_start_diagnostics.append([
                replicate,
                loss_difference,
                contrast_difference,
                fit_seconds,
                cold_seconds,
                cold_result["gradient_norm"]
            ])

            assert loss_difference <= 1e-7
            assert contrast_difference <= 1e-7

            print("Warm-start equivalence passed")

        elapsed = perf_counter() - replicate_start

        diagnostics.append([
            result["loss"],
            result["gradient_norm"],
            result["iterations"],
            result["evaluations"],
            result["newton_steps"],
            result["at_bound"].sum(),
            fit_seconds,
            elapsed,
            len(np.unique(draw))
        ])

        print(
            f"Completed {replicate + 1}/{REPLICATES} | "
            f"Unique queries: {len(np.unique(draw))} | "
            f"Gradient: {result['gradient_norm']:.2e} | "
            f"Fit seconds: {fit_seconds:.2f}"
        )

    # Compute variance over the matched bootstrap replicates.
    fixed_variance = fixed_draws.var(
        axis=0,
        ddof=1
    )

    refit_variance = refit_draws.var(
        axis=0,
        ddof=1
    )

    valid = fixed_variance > MIN_VARIANCE

    if not valid.any():
        raise RuntimeError(
            "No usable fixed-gain variance denominators"
        )

    kappa = np.full(
        number_of_pairs,
        np.nan
    )

    kappa[valid] = (
        refit_variance[valid]
        / fixed_variance[valid]
    )

    standard_error_ratio = np.sqrt(kappa)

    reference_mean = reference.mean(axis=0)

    refit_shift = (
        refit_draws.mean(axis=0)
        - fixed_draws.mean(axis=0)
    )

    fixed_reversal_frequency = (
        fixed_draws * reference_mean < 0
    ).mean(axis=0)

    refit_reversal_frequency = (
        refit_draws * reference_mean < 0
    ).mean(axis=0)

    # Matched variance decomposition.
    #
    # refit = fixed + recalibration_shift
    #
    # Var(refit) = Var(fixed) + Var(shift)
    #              + 2 * Cov(fixed, shift)

    recalibration_shift = (
        refit_draws - fixed_draws
    )

    shift_variance = recalibration_shift.var(
        axis=0,
        ddof=1
    )

    covariance = (
        (
            fixed_draws
            - fixed_draws.mean(axis=0)
        )
        * (
            recalibration_shift
            - recalibration_shift.mean(axis=0)
        )
    ).sum(axis=0) / (REPLICATES - 1)

    reconstructed_variance = (
        fixed_variance
        + shift_variance
        + 2 * covariance
    )

    np.testing.assert_allclose(
        refit_variance,
        reconstructed_variance,
        rtol=1e-10,
        atol=1e-14
    )

    diagnostics = np.asarray(
        diagnostics,
        dtype=float
    )

    summary = pd.DataFrame({
        "model_a": [
            pair[0] for pair in model_pairs
        ],
        "model_b": [
            pair[1] for pair in model_pairs
        ],
        "reference_contrast": reference_mean,
        "fixed_variance": fixed_variance,
        "refit_variance": refit_variance,
        "kappa": kappa,
        "standard_error_ratio": standard_error_ratio,
        "mean_recalibration_shift": refit_shift,
        "recalibration_shift_variance": shift_variance,
        "fixed_shift_covariance": covariance,
        "fixed_reversal_frequency": fixed_reversal_frequency,
        "refit_reversal_frequency": refit_reversal_frequency
    })

    print("\nMatched bootstrap results")
    print("Usable model pairs:", valid.sum())

    print("Minimum kappa:", np.nanmin(kappa))
    print("Median kappa:", np.nanmedian(kappa))
    print("Maximum kappa:", np.nanmax(kappa))

    print(
        "Kappa 10th and 90th percentiles:",
        np.nanquantile(kappa, [0.1, 0.9])
    )

    print(
        "Median standard error ratio:",
        np.nanmedian(standard_error_ratio)
    )

    print(
        "Pairs with kappa above 1:",
        (kappa > 1).sum()
    )

    print(
        "Pairs with kappa below 1:",
        (kappa < 1).sum()
    )

    print(
        "Median absolute recalibration shift (pp):",
        np.median(np.abs(refit_shift)) * 100
    )

    print(
        "Maximum absolute recalibration shift (pp):",
        np.max(np.abs(refit_shift)) * 100
    )

    print(
        "Maximum projected gradient:",
        diagnostics[:, 1].max()
    )

    print(
        "Total boundary fits:",
        int(diagnostics[:, 5].sum())
    )

    print(
        "Median warm-start fit seconds:",
        np.median(diagnostics[:, 6])
    )

    print(
        "Mean unique queries per replicate:",
        diagnostics[:, 8].mean()
    )

    print("\nFive largest kappa estimates")

    print(
        summary.nlargest(5, "kappa")[
            [
                "model_a",
                "model_b",
                "kappa",
                "standard_error_ratio"
            ]
        ].to_string(index=False)
    )

    print("\nFive smallest kappa estimates")

    print(
        summary.nsmallest(5, "kappa")[
            [
                "model_a",
                "model_b",
                "kappa",
                "standard_error_ratio"
            ]
        ].to_string(index=False)
    )

    summary.to_csv(
        "results/fiqa/joint_bootstrap_pilot_summary.csv",
        index=False,
        mode="x"
    )

    open("results/fiqa/joint_bootstrap_pilot.npz", "x").close()  # refuse to overwrite an archived result

    np.savez_compressed(
        "results/fiqa/joint_bootstrap_pilot.npz",
        seed=SEED,
        minimum_variance=MIN_VARIANCE,
        query_ids=np.asarray(query_ids, dtype=str),
        model_pairs=np.asarray(model_pairs, dtype=str),
        query_draws=query_draws,
        reference=reference,
        reference_parameters=reference_fit["parameters"],
        reference_gamma=reference_fit["gamma"],
        reference_beta=reference_fit["beta"],
        fixed_draws=fixed_draws,
        refit_draws=refit_draws,
        refit_query_contrasts=refit_query_contrasts,
        fitted_parameters=np.asarray(fitted_parameters),
        fixed_variance=fixed_variance,
        refit_variance=refit_variance,
        kappa=kappa,
        standard_error_ratio=standard_error_ratio,
        shift_variance=shift_variance,
        covariance=covariance,
        diagnostics=diagnostics,
        diagnostic_columns=np.asarray([
            "loss",
            "gradient_norm",
            "iterations",
            "evaluations",
            "newton_steps",
            "boundary_fits",
            "fit_seconds",
            "replicate_seconds",
            "unique_queries"
        ]),
        cold_start_diagnostics=np.asarray(
            cold_start_diagnostics
        ),
        cold_start_diagnostic_columns=np.asarray([
            "replicate",
            "loss_difference",
            "contrast_difference",
            "warm_seconds",
            "cold_seconds",
            "cold_gradient_norm"
        ])
    )

    print("\nJoint bootstrap pilot completed.")
    print("Elapsed seconds:", perf_counter() - start)
