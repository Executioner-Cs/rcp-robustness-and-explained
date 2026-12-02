from time import perf_counter

import numpy as np
import pandas as pd

from src.pipeline import (
    REVISION,
    load_task,
    evaluate
)

from src.sampling import sample_phase_calls
from src.uncertainty import paired_contrasts


SEED = 20261128
REPLICATES = 200
GRADIENT_TOLERANCE = 1e-8

TASKS = (
    ("NanoFEVERRetrieval", "fever"),
    ("NanoNFCorpusRetrieval", "nfcorpus")
)

DESIGNS = (
    ("p1_thin", 0.5, 0.0),
    ("p2_thin", 1.0, 0.5)
)


def fit_and_score(
    observations,
    candidates,
    rerankers,
    gamma,
    beta,
    query_ids
):
    results, fits = evaluate(
        observations,
        candidates,
        rerankers,
        gamma,
        beta,
        k=10
    )

    fits = fits.set_index("query-id").loc[query_ids]

    assert len(fits) == len(query_ids)
    assert fits["converged"].all()
    assert (
        fits["gradient_norm"].max()
        <= GRADIENT_TOLERANCE
    )

    contrasts = paired_contrasts(results).loc[query_ids]

    assert contrasts.shape == (50, 91)
    assert np.isfinite(contrasts.to_numpy()).all()

    return contrasts, fits


def summarize_design(
    design,
    draws,
    reference,
    model_pairs
):
    number_of_queries = reference.shape[0]

    reference_mean = reference.mean(axis=0)
    replicate_means = draws.mean(axis=1)

    errors = replicate_means - reference_mean

    bias = errors.mean(axis=0)

    empirical_variance = errors.var(
        axis=0, ddof=0
    )

    sample_variance = errors.var(
        axis=0, ddof=1
    )

    mse = (errors**2).mean(axis=0)

    np.testing.assert_allclose(
        mse,
        bias**2 + empirical_variance,
        atol=1e-15,
        rtol=1e-10
    )

    independent_query_variance = (
        draws.var(axis=0, ddof=1).sum(axis=0)
        / number_of_queries**2
    )

    bias_mcse = np.sqrt(
        sample_variance / len(draws)
    )

    reversal_rate = (
        replicate_means * reference_mean < 0
    ).mean(axis=0)

    tie_change_rate = (
        (replicate_means == 0)
        != (reference_mean == 0)
    ).mean(axis=0)

    summary = pd.DataFrame({
        "design": design,
        "model_a": [pair[0] for pair in model_pairs],
        "model_b": [pair[1] for pair in model_pairs],
        "reference_contrast": reference_mean,
        "bias": bias,
        "empirical_variance": empirical_variance,
        "sample_variance": sample_variance,
        "evidence_sd": np.sqrt(sample_variance),
        "independent_query_variance":
            independent_query_variance,
        "independent_query_sd":
            np.sqrt(independent_query_variance),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "bias_mcse": bias_mcse,
        "reversal_rate": reversal_rate,
        "tie_change_rate": tie_change_rate
    })

    assert len(summary) == 91

    return summary


def run_task(task, short_name, seeds):

    start = perf_counter()

    print("\n" + "=" * 65)
    print(task)
    print("=" * 65)

    observations, candidates, rerankers, gamma, beta = (
        load_task(task)
    )

    query_ids = sorted(
        candidates["query-id"].unique()
    )

    pool_sizes = (
        candidates.groupby("query-id")
        .size()
        .loc[query_ids]
    )

    assert len(query_ids) == 50
    assert (pool_sizes == 150).all()

    window_keys = ["query-id", "call_index"]

    original_window_sizes = observations.groupby(
        window_keys
    ).size()

    window_index = original_window_sizes.index

    assert (original_window_sizes == 10).all()

    window_table = window_index.to_frame(
        index=False
    )

    assert window_table["call_index"].between(
        0, 99
    ).all()

    window_table["phase"] = (
        window_table["call_index"] >= 50
    ).astype(int)

    original_counts = (
        window_table.groupby(
            ["query-id", "phase"]
        )
        .size()
        .unstack(fill_value=0)
        .reindex(
            index=query_ids,
            columns=[0, 1],
            fill_value=0
        )
        .to_numpy()
    )

    assert original_counts.shape == (50, 2)
    assert (original_counts > 0).all()

    print("Available windows:", len(window_index))

    print(
        "Phase 1 windows:",
        original_counts[:, 0].sum()
    )

    print(
        "Phase 2 windows:",
        original_counts[:, 1].sum()
    )

    # Same-design reference for Phase 1 thinning.
    phase_one_evidence = sample_phase_calls(
        observations,
        pool_sizes,
        phase_one_fraction=1.0,
        phase_two_fraction=0.0,
        seed=SEED
    )

    reference_evidence = [
        phase_one_evidence,
        observations
    ]

    reference_frames = []
    reference_gradients = []
    reference_boundaries = []

    for evidence in reference_evidence:

        contrasts, fits = fit_and_score(
            evidence,
            candidates,
            rerankers,
            gamma,
            beta,
            query_ids
        )

        reference_frames.append(contrasts)

        reference_gradients.append(
            fits["gradient_norm"].to_numpy()
        )

        reference_boundaries.append(
            fits["at_bound"].to_numpy(dtype=bool)
        )

    pd.testing.assert_index_equal(
        reference_frames[0].index,
        reference_frames[1].index
    )

    pd.testing.assert_index_equal(
        reference_frames[0].columns,
        reference_frames[1].columns
    )

    references = np.stack([
        frame.to_numpy()
        for frame in reference_frames
    ])

    model_pairs = list(
        reference_frames[0].columns
    )

    number_of_designs = len(DESIGNS)
    number_of_queries = len(query_ids)
    number_of_pairs = len(model_pairs)

    draws = np.empty((
        number_of_designs,
        REPLICATES,
        number_of_queries,
        number_of_pairs
    ))

    retained_masks = np.zeros((
        number_of_designs,
        REPLICATES,
        len(window_index)
    ), dtype=bool)

    retained_counts = np.empty((
        number_of_designs,
        REPLICATES,
        number_of_queries,
        2
    ), dtype=int)

    coverage = np.empty((
        number_of_designs,
        REPLICATES,
        number_of_queries
    ))

    gradients = np.empty_like(coverage)

    boundary_flags = np.zeros(
        coverage.shape,
        dtype=bool
    )

    runtimes = np.empty((
        number_of_designs,
        REPLICATES
    ))

    summaries = []

    for design_index, (
        design,
        phase_one_fraction,
        phase_two_fraction
    ) in enumerate(DESIGNS):

        print(f"\nRunning {design}")

        expected_counts = original_counts.copy()

        for phase_index, fraction in enumerate([
            phase_one_fraction,
            phase_two_fraction
        ]):
            expected_counts[:, phase_index] = [
                (
                    max(1, round(int(count) * fraction))
                    if fraction > 0 and count > 0
                    else 0
                )
                for count in original_counts[:, phase_index]
            ]

        for replicate, seed in enumerate(seeds):

            replicate_start = perf_counter()

            sampled = sample_phase_calls(
                observations,
                pool_sizes,
                phase_one_fraction=phase_one_fraction,
                phase_two_fraction=phase_two_fraction,
                seed=int(seed)
            )

            # Verify complete retained windows.
            sampled_sizes = sampled.groupby(
                window_keys
            ).size()

            pd.testing.assert_series_equal(
                sampled_sizes,
                original_window_sizes.loc[
                    sampled_sizes.index
                ]
            )

            positions = window_index.get_indexer(
                sampled_sizes.index
            )

            assert (positions >= 0).all()
            assert len(np.unique(positions)) == len(positions)

            retained_masks[
                design_index,
                replicate,
                positions
            ] = True

            selected_windows = window_table.iloc[
                positions
            ]

            counts = (
                selected_windows.groupby(
                    ["query-id", "phase"]
                )
                .size()
                .unstack(fill_value=0)
                .reindex(
                    index=query_ids,
                    columns=[0, 1],
                    fill_value=0
                )
                .to_numpy()
            )

            np.testing.assert_array_equal(
                counts,
                expected_counts
            )

            retained_counts[
                design_index,
                replicate
            ] = counts

            observed_documents = (
                sampled.groupby("query-id")["corpus-id"]
                .nunique()
                .reindex(query_ids, fill_value=0)
            )

            query_coverage = (
                observed_documents / pool_sizes
            ).to_numpy()

            assert (query_coverage > 0).all()
            assert (query_coverage <= 1).all()

            coverage[
                design_index,
                replicate
            ] = query_coverage

            try:
                contrasts, fits = fit_and_score(
                    sampled,
                    candidates,
                    rerankers,
                    gamma,
                    beta,
                    query_ids
                )

            except RuntimeError as error:
                raise RuntimeError(
                    f"{task}, {design}, "
                    f"replicate={replicate}, "
                    f"seed={seed}: {error}"
                ) from error

            pd.testing.assert_index_equal(
                contrasts.index,
                reference_frames[design_index].index
            )

            pd.testing.assert_index_equal(
                contrasts.columns,
                reference_frames[design_index].columns
            )

            draws[
                design_index,
                replicate
            ] = contrasts.to_numpy()

            gradients[
                design_index,
                replicate
            ] = fits["gradient_norm"].to_numpy()

            boundary_flags[
                design_index,
                replicate
            ] = fits["at_bound"].to_numpy(dtype=bool)

            runtimes[
                design_index,
                replicate
            ] = perf_counter() - replicate_start

            if (replicate + 1) % 20 == 0:
                print(
                    f"{design}: "
                    f"{replicate + 1}/{REPLICATES}",
                    flush=True
                )

        summary = summarize_design(
            design,
            draws[design_index],
            references[design_index],
            model_pairs
        )

        summary.insert(0, "task", task)

        summaries.append(summary)

        print(f"\n{design} results")

        print(
            "Median absolute bias (pp):",
            100 * summary["bias"].abs().median()
        )

        print(
            "Maximum absolute bias (pp):",
            100 * summary["bias"].abs().max()
        )

        print(
            "Median empirical SD (pp):",
            100 * summary["evidence_sd"].median()
        )

        print(
            "Median independent-query SD (pp):",
            100 * summary["independent_query_sd"].median()
        )

        print(
            "Median RMSE (pp):",
            100 * summary["rmse"].median()
        )

        print(
            "Median bias MCSE (pp):",
            100 * summary["bias_mcse"].median()
        )

        print(
            "Mean candidate coverage:",
            coverage[design_index].mean()
        )

        print(
            "Minimum candidate coverage:",
            coverage[design_index].min()
        )

        print(
            "Maximum reversal frequency:",
            summary["reversal_rate"].max()
        )

        print(
            "Maximum projected gradient:",
            gradients[design_index].max()
        )

        print(
            "Boundary fits:",
            boundary_flags[design_index].sum()
        )

        print(
            "Median replicate runtime:",
            np.median(runtimes[design_index])
        )

        print("Bias-variance decomposition passed.")

    assert np.isfinite(draws).all()

    assert np.isfinite(gradients).all()

    assert gradients.max() <= GRADIENT_TOLERANCE

    summary = pd.concat(
        summaries,
        ignore_index=True
    )

    assert len(summary) == 182

    elapsed = perf_counter() - start

    prefix = (
        f"results/development/"
        f"{short_name}_uniform_thinning"
    )

    # Exclusive creation prevents silent overwriting.
    with open(f"{prefix}.npz", "xb") as file:

        np.savez_compressed(
            file,
            task=task,
            revision=REVISION,
            master_seed=SEED,
            replicate_seeds=seeds,
            designs=np.array([
                design[0] for design in DESIGNS
            ], dtype=str),
            phase_fractions=np.array([
                design[1:] for design in DESIGNS
            ]),
            query_ids=np.array(query_ids, dtype=str),
            model_pairs=np.array(model_pairs, dtype=str),
            gamma=gamma,
            beta=beta,
            references=references,
            reference_gradients=np.array(
                reference_gradients
            ),
            reference_boundaries=np.array(
                reference_boundaries
            ),
            draws=draws,
            window_query_ids=window_table[
                "query-id"
            ].to_numpy(dtype=str),
            window_call_indices=window_table[
                "call_index"
            ].to_numpy(dtype=int),
            original_counts=original_counts,
            retained_masks=retained_masks,
            retained_counts=retained_counts,
            coverage=coverage,
            gradients=gradients,
            boundary_flags=boundary_flags,
            runtimes=runtimes,
            elapsed_seconds=elapsed
        )

    summary.to_csv(
        f"{prefix}_summary.csv",
        index=False,
        mode="x"
    )

    print("\nCompleted:", task)
    print("Elapsed seconds:", elapsed)
    print("Saved:", prefix + ".npz")
    print("Saved:", prefix + "_summary.csv")


if __name__ == "__main__":

    start = perf_counter()

    rng = np.random.default_rng(SEED)

    task_seeds = rng.integers(
        0,
        2**32,
        size=(len(TASKS), REPLICATES),
        dtype=np.uint64
    )

    assert len(np.unique(task_seeds)) == task_seeds.size

    for (task, short_name), seeds in zip(
        TASKS,
        task_seeds,
        strict=True
    ):
        run_task(
            task,
            short_name,
            seeds
        )

    print("\nAll development thinning experiments completed.")
    print("Total elapsed seconds:", perf_counter() - start)
