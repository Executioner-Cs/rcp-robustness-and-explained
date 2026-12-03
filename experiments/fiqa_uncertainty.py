from time import perf_counter

import numpy as np
import pandas as pd

from src.pipeline import load_task, evaluate
from src.uncertainty import (
    paired_contrasts,
    bootstrap_phase_calls,
    simulate_judgments,
    delta_variances
)


SEED = 20261127
REPLICATES = 200
QUERY_BOOTSTRAP_REPLICATES = 1000


def safe_ratio(numerator, denominator):
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=float),
        where=denominator > 0
    )


if __name__ == "__main__":
    start = perf_counter()
    rng = np.random.default_rng(SEED)

    observations, candidates, rerankers, gamma, beta = load_task(
        "NanoFiQA2018Retrieval"
    )

    pool_sizes = candidates.groupby("query-id").size()

    print("Running full-evidence calibration...")

    full_results, full_fits = evaluate(
        observations,
        candidates,
        rerankers,
        gamma,
        beta
    )

    full_contrasts = paired_contrasts(full_results)
    reference = full_contrasts.to_numpy()

    number_of_queries, number_of_pairs = reference.shape

    assert reference.shape == (50, 91)

    reference_mean = reference.mean(axis=0)
    observed_query_variance = reference.var(axis=0, ddof=1)

    print("Queries:", number_of_queries)
    print("Model pairs:", number_of_pairs)
    print("Full-evidence gradient norm:", full_fits["gradient_norm"].max())

    seeds = rng.integers(
        0, 2**32, size=(2, REPLICATES)
    )

    all_draws = {}
    query_variances = {}
    diagnostics = {}

    for method_index, method in enumerate(["V1", "V2"]):
        print(f"\nRunning {method}...")

        draws = []
        gradient_norms = []
        boundary_counts = []

        for replicate in range(REPLICATES):
            seed = int(seeds[method_index, replicate])

            if method == "V1":
                evidence = bootstrap_phase_calls(
                    observations,
                    pool_sizes,
                    seed=seed
                )

            else:
                evidence = simulate_judgments(
                    observations,
                    full_fits,
                    gamma,
                    beta,
                    seed=seed
                )

            try:
                results, fits = evaluate(
                    evidence,
                    candidates,
                    rerankers,
                    gamma,
                    beta
                )

            except RuntimeError as error:
                raise RuntimeError(
                    f"{method}, replicate {replicate}, seed {seed}: {error}"
                ) from error

            contrasts = paired_contrasts(results)

            assert contrasts.index.equals(full_contrasts.index)
            assert contrasts.columns.equals(full_contrasts.columns)
            assert len(fits) == number_of_queries
            assert fits["converged"].all()

            draws.append(contrasts.to_numpy())

            gradient_norms.append(
                fits["gradient_norm"].max()
            )

            boundary_counts.append(
                fits["at_bound"].sum()
            )

            if (replicate + 1) % 20 == 0:
                print(
                    f"{method}: {replicate + 1}/{REPLICATES}",
                    flush=True
                )

        draws = np.array(draws)

        all_draws[method] = draws

        query_variances[method] = draws.var(
            axis=0, ddof=1
        )

        diagnostics[method] = np.column_stack([
            gradient_norms,
            boundary_counts
        ])

        print(
            "Maximum projected gradient norm:",
            max(gradient_norms)
        )

        print("Boundary fits:", sum(boundary_counts))

    print("\nRunning V3 delta method...")

    delta = delta_variances(
        observations,
        candidates,
        rerankers,
        full_fits,
        gamma,
        beta
    )

    assert delta.index.equals(full_contrasts.index)
    assert delta.columns.equals(full_contrasts.columns)

    query_variances["V3"] = delta.to_numpy()

    print("Unavailable V3 estimates:", delta.isna().sum().sum())

    # Reuse the same query draws for all three estimators.
    query_draws = rng.integers(
        0,
        number_of_queries,
        size=(QUERY_BOOTSTRAP_REPLICATES, number_of_queries)
    )

    summary_tables = []
    lambda_intervals = {}

    for method in ["V1", "V2", "V3"]:
        variances = query_variances[method]

        evidence_variance = (
            variances.sum(axis=0) / number_of_queries**2
        )

        evidence_sd = np.sqrt(evidence_variance)

        evidence_share = safe_ratio(
            variances.mean(axis=0),
            observed_query_variance
        )

        relative_evidence_sd = safe_ratio(
            evidence_sd,
            np.abs(reference_mean)
        )

        # Query-bootstrap intervals for the estimated evidence share.
        lambda_draws = []

        for indices in query_draws:
            sampled_evidence = variances[indices].mean(axis=0)

            sampled_query_variance = reference[
                indices
            ].var(axis=0, ddof=1)

            lambda_draws.append(
                safe_ratio(
                    sampled_evidence,
                    sampled_query_variance
                )
            )

        lambda_draws = np.array(lambda_draws)

        lower, upper = np.quantile(
            lambda_draws,
            [0.025, 0.975],
            axis=0
        )

        lambda_intervals[method] = np.stack([
            lower, upper
        ])

        reversal_probability = np.full(
            number_of_pairs, np.nan
        )

        tie_change_probability = np.full(
            number_of_pairs, np.nan
        )

        if method in all_draws:
            replicate_means = all_draws[method].mean(axis=1)

            reversal_probability = (
                replicate_means * reference_mean < 0
            ).mean(axis=0)

            tie_change_probability = (
                (replicate_means == 0)
                != (reference_mean == 0)
            ).mean(axis=0)

        model_pairs = list(full_contrasts.columns)

        summary = pd.DataFrame({
            "method": method,
            "model_a": [pair[0] for pair in model_pairs],
            "model_b": [pair[1] for pair in model_pairs],
            "reference_contrast": reference_mean,
            "observed_query_variance": observed_query_variance,
            "evidence_variance": evidence_variance,
            "evidence_sd": evidence_sd,
            "relative_evidence_sd": relative_evidence_sd,
            "lambda": evidence_share,
            "lambda_lower": lower,
            "lambda_upper": upper,
            "reversal_probability": reversal_probability,
            "tie_change_probability": tie_change_probability
        })

        summary_tables.append(summary)

        print(f"\n{method} results")
        print("Median evidence variance:", np.nanmedian(evidence_variance))
        print("Median evidence SD (pp):", np.nanmedian(evidence_sd) * 100)
        print("Median lambda:", np.nanmedian(evidence_share))
        print("Maximum lambda:", np.nanmax(evidence_share))
        print("Pairs with lambda above 1:", (evidence_share > 1).sum())

        if method in all_draws:
            print(
                "Pairs with observed reversals:",
                (reversal_probability > 0).sum()
            )

            print(
                "Maximum reversal probability:",
                reversal_probability.max()
            )

            # Descriptive Monte Carlo sensitivity across four batches.
            print("Variance batch ratios:")

            for batch in np.array_split(all_draws[method], 4):
                batch_variance = (
                    batch.var(axis=0, ddof=1).sum(axis=0)
                    / number_of_queries**2
                )

                ratios = safe_ratio(
                    batch_variance,
                    evidence_variance
                )

                print(np.nanmedian(ratios))

    summary = pd.concat(
        summary_tables,
        ignore_index=True
    )

    assert len(summary) == 273

    summary.to_csv(
        "results/fiqa/evidence_summary.csv",
        index=False,
        mode="x"
    )

    open("results/fiqa/evidence.npz", "x").close()  # refuse to overwrite an archived result

    np.savez_compressed(
        "results/fiqa/evidence.npz",
        seed=SEED,
        seeds=seeds,
        query_draws=query_draws,
        query_ids=full_contrasts.index.to_numpy(dtype=str),
        model_pairs=np.array(
            list(full_contrasts.columns), dtype=str
        ),
        gamma=gamma,
        beta=beta,
        reference=reference,
        v1_draws=all_draws["V1"],
        v2_draws=all_draws["V2"],
        v1_variances=query_variances["V1"],
        v2_variances=query_variances["V2"],
        v3_variances=query_variances["V3"],
        v1_lambda_intervals=lambda_intervals["V1"],
        v2_lambda_intervals=lambda_intervals["V2"],
        v3_lambda_intervals=lambda_intervals["V3"],
        v1_diagnostics=diagnostics["V1"],
        v2_diagnostics=diagnostics["V2"],
        full_gradient_norms=full_fits["gradient_norm"].to_numpy(),
        full_boundary_flags=full_fits["at_bound"].to_numpy()
    )

    print("\nFiQA uncertainty experiment completed.")
    print("Elapsed seconds:", perf_counter() - start)
    print("Results saved to results/fiqa/")
    
    