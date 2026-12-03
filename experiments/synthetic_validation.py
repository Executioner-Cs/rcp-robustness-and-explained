from time import perf_counter

import numpy as np

from src.pipeline import load_task, evaluate

from src.uncertainty import (
    paired_contrasts,
    bootstrap_phase_calls,
    simulate_judgments,
    delta_variances
)


SEED = 20261127

NUMBER_OF_QUERIES = 10
REFERENCE_REPLICATES = 500
BOOTSTRAP_REPLICATES = 200
OUTER_REPLICATES = 5

SAVE_RESULTS = True


def run_validation(
    observations,
    candidates,
    rerankers,
    gamma,
    beta,
    generating_parameters,
    window_dependence,
    seed
):
    start = perf_counter()

    rng = np.random.default_rng(seed)

    pool_sizes = candidates.groupby("query-id").size()

    number_of_queries = len(pool_sizes)

    reference_draws = []

    print("\nGenerating Monte Carlo reference variance...")

    for replicate in range(REFERENCE_REPLICATES):
        simulation_seed = int(rng.integers(0, 2**32))

        simulated = simulate_judgments(
            observations,
            generating_parameters,
            gamma,
            beta,
            seed=simulation_seed,
            window_dependence=window_dependence
        )

        results, fits = evaluate(
            simulated,
            candidates,
            rerankers,
            gamma,
            beta
        )

        contrasts = paired_contrasts(results)

        reference_draws.append(
            contrasts.to_numpy()
        )

        if (replicate + 1) % 20 == 0:
            print(
                "Reference replicate:",
                replicate + 1,
                "/",
                REFERENCE_REPLICATES
            )

    reference_draws = np.array(reference_draws)

    reference_query_variances = np.var(
        reference_draws,
        axis=0,
        ddof=1
    )

    reference_variance = (
        reference_query_variances.sum(axis=0)
        / number_of_queries**2
    )

    empirical_mean_variance = np.var(
        reference_draws.mean(axis=1),
        axis=0,
        ddof=1
    )

    bootstrap_draws = []
    parametric_draws = []
    delta_estimates = []

    maximum_gradient_norm = 0.0
    boundary_fits = 0

    for outer_replicate in range(OUTER_REPLICATES):
        print(
            "\nOuter dataset:",
            outer_replicate + 1,
            "/",
            OUTER_REPLICATES
        )

        observed = simulate_judgments(
            observations,
            generating_parameters,
            gamma,
            beta,
            seed=int(rng.integers(0, 2**32)),
            window_dependence=window_dependence
        )

        observed_results, observed_fits = evaluate(
            observed,
            candidates,
            rerankers,
            gamma,
            beta
        )

        maximum_gradient_norm = max(
            maximum_gradient_norm,
            observed_fits["gradient_norm"].max()
        )

        boundary_fits += observed_fits["at_bound"].sum()

        delta = delta_variances(
            observed,
            candidates,
            rerankers,
            observed_fits,
            gamma,
            beta
        )

        delta_estimates.append(delta.to_numpy())

        outer_bootstrap_draws = []
        outer_parametric_draws = []

        for replicate in range(BOOTSTRAP_REPLICATES):
            bootstrap_sample = bootstrap_phase_calls(
                observed,
                pool_sizes,
                seed=int(rng.integers(0, 2**32))
            )

            parametric_sample = simulate_judgments(
                observed,
                observed_fits,
                gamma,
                beta,
                seed=int(rng.integers(0, 2**32))
            )

            for method, evidence in [
                ("V1", bootstrap_sample),
                ("V2", parametric_sample)
            ]:
                try:
                    results, fits = evaluate(
                        evidence,
                        candidates,
                        rerankers,
                        gamma,
                        beta
                    )

                except RuntimeError:
                    print(
                        "Failed fit:",
                        method,
                        "outer replicate:",
                        outer_replicate,
                        "inner replicate:",
                        replicate
                    )
                    raise

                maximum_gradient_norm = max(
                    maximum_gradient_norm,
                    fits["gradient_norm"].max()
                )

                boundary_fits += fits["at_bound"].sum()

                contrasts = paired_contrasts(results)

                if method == "V1":
                    outer_bootstrap_draws.append(
                        contrasts.to_numpy()
                    )

                else:
                    outer_parametric_draws.append(
                        contrasts.to_numpy()
                    )

        bootstrap_draws.append(outer_bootstrap_draws)
        parametric_draws.append(outer_parametric_draws)

    bootstrap_draws = np.array(bootstrap_draws)
    parametric_draws = np.array(parametric_draws)
    delta_estimates = np.array(delta_estimates)

    bootstrap_query_variances = np.var(
        bootstrap_draws,
        axis=1,
        ddof=1
    ).mean(axis=0)

    parametric_query_variances = np.var(
        parametric_draws,
        axis=1,
        ddof=1
    ).mean(axis=0)

    delta_query_variances = delta_estimates.mean(axis=0)

    bootstrap_variance = (
        bootstrap_query_variances.sum(axis=0)
        / number_of_queries**2
    )

    parametric_variance = (
        parametric_query_variances.sum(axis=0)
        / number_of_queries**2
    )

    delta_variance = (
        delta_query_variances.sum(axis=0)
        / number_of_queries**2
    )

    # Exclude numerically negligible denominators from ratios.
    valid_reference = reference_variance > 1e-12

    print("\nSynthetic validation results")
    print("Window dependence:", window_dependence)
    print("Queries:", number_of_queries)
    print("Model pairs:", len(reference_variance))
    print("Usable reference variances:", valid_reference.sum())
    print("Maximum monitored gradient norm:", maximum_gradient_norm)
    print("Monitored boundary fits:", boundary_fits)

    if not valid_reference.any():
        raise RuntimeError("No usable reference variances")

    for method, estimated_variance in [
        ("V1 window bootstrap", bootstrap_variance),
        ("V2 parametric", parametric_variance),
        ("V3 delta method", delta_variance)
    ]:
        valid = (
            valid_reference
            & np.isfinite(estimated_variance)
        )

        if not valid.any():
            print(method, ": unavailable")
            continue

        ratios = (
            estimated_variance[valid]
            / reference_variance[valid]
        )

        print(f"\n{method}")
        print("Median variance ratio:", np.median(ratios))
        print("10th percentile:", np.quantile(ratios, 0.1))
        print("90th percentile:", np.quantile(ratios, 0.9))
        print("Usable model pairs:", valid.sum())

    empirical_ratio = (
        empirical_mean_variance[valid_reference]
        / reference_variance[valid_reference]
    )

    print(
        "\nMedian empirical-mean / summed variance ratio:",
        np.median(empirical_ratio)
    )

    print("Elapsed seconds:", perf_counter() - start)

    if SAVE_RESULTS:
        filename = (
            "results/synthetic/independent.npz"
            if window_dependence == 0
            else "results/synthetic/dependent.npz"
        )

        open(filename, "x").close()  # refuse to overwrite an archived result

        np.savez_compressed(
            filename,
            seed=seed,
            window_dependence=window_dependence,
            query_ids=contrasts.index.to_numpy(dtype=str),
            model_pairs=np.array(
                list(contrasts.columns),
                dtype=str
            ),
            generating_parameters=generating_parameters[
                ["tau", "alpha"]
            ].to_numpy(),
            generating_query_ids=generating_parameters[
                "query-id"
            ].to_numpy(dtype=str),
            gamma=gamma,
            beta=beta,
            reference_draws=reference_draws,
            bootstrap_draws=bootstrap_draws,
            parametric_draws=parametric_draws,
            delta_estimates=delta_estimates,
            reference_variance=reference_variance,
            bootstrap_variance=bootstrap_variance,
            parametric_variance=parametric_variance,
            delta_variance=delta_variance,
            empirical_mean_variance=empirical_mean_variance
        )

        print("Saved:", filename)


if __name__ == "__main__":
    observations, candidates, rerankers, gamma, beta = load_task(
        "NanoFiQA2018Retrieval"
    )

    rng = np.random.default_rng(SEED)

    available_queries = np.sort(
        candidates["query-id"].unique()
    )

    selected_queries = rng.choice(
        available_queries,
        size=NUMBER_OF_QUERIES,
        replace=False
    )

    observations = observations[
        observations["query-id"].isin(selected_queries)
    ].copy()

    candidates = candidates[
        candidates["query-id"].isin(selected_queries)
    ].copy()

    rerankers = rerankers[
        rerankers["query-id"].isin(selected_queries)
    ].copy()

    _, generating_parameters = evaluate(
        observations,
        candidates,
        rerankers,
        gamma,
        beta
    )

    print("Selected queries:", sorted(selected_queries))
    print("Reference replicates:", REFERENCE_REPLICATES)
    print("Bootstrap replicates:", BOOTSTRAP_REPLICATES)
    print("Outer datasets:", OUTER_REPLICATES)

    for window_dependence in [0.0, 0.25]:
        run_validation(
            observations,
            candidates,
            rerankers,
            gamma,
            beta,
            generating_parameters,
            window_dependence,
            seed=SEED
        )