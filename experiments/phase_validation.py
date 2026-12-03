from time import perf_counter

import numpy as np
import pandas as pd

from rcp.judging.schedule import RubricSchedule

from src.pipeline import load_task, evaluate
from src.uncertainty import paired_contrasts


SEED = 20261128
REPLICATES = 200
MC_REPLICATES = 500
MIN_VARIANCE = 1e-12

DESIGNS = [
    "p1_thin",
    "p1_boot_half",
    "p1_boot_full",
    "p2_thin",
    "p2_boot_half",
    "p2_boot_full",
    "mixed"
]


def conditional_variance(draws):
    number_of_queries = draws.shape[1]

    return (
        draws.var(axis=0, ddof=1).sum(axis=0)
        / number_of_queries**2
    )


def sample_phase_designs(phases, seed):
    rng = np.random.default_rng(seed)

    selected = {
        design: [] for design in DESIGNS
    }

    for phase_one, phase_two in phases:
        count_one = len(phase_one)
        count_two = len(phase_two)

        half_one = max(1, round(count_one * 0.5))
        half_two = max(1, round(count_two * 0.5))

        thin_one = rng.permutation(count_one)[:half_one]
        thin_two = rng.permutation(count_two)[:half_two]

        boot_one = rng.integers(
            0, count_one, size=count_one
        )

        boot_two = rng.integers(
            0, count_two, size=count_two
        )

        selected["p1_thin"].extend(
            phase_one[index] for index in thin_one
        )

        selected["p1_boot_half"].extend(
            phase_one[index] for index in boot_one[:half_one]
        )

        selected["p1_boot_full"].extend(
            phase_one[index] for index in boot_one
        )

        selected["p2_thin"].extend(phase_one)
        selected["p2_boot_half"].extend(phase_one)
        selected["p2_boot_full"].extend(phase_one)

        selected["p2_thin"].extend(
            phase_two[index] for index in thin_two
        )

        selected["p2_boot_half"].extend(
            phase_two[index] for index in boot_two[:half_two]
        )

        selected["p2_boot_full"].extend(
            phase_two[index] for index in boot_two
        )

        # Match the exact Phase 1-only budget for each query.
        all_windows = phase_one + phase_two

        mixed_indices = rng.permutation(
            len(all_windows)
        )[:count_one]

        selected["mixed"].extend(
            all_windows[index] for index in mixed_indices
        )

    return selected


if __name__ == "__main__":
    start = perf_counter()
    rng = np.random.default_rng(SEED)

    observations, candidates, rerankers, gamma, beta = load_task(
        "NanoFiQA2018Retrieval"
    )

    pool_sizes = candidates.groupby("query-id").size()

    schedule = RubricSchedule()

    windows = observations.groupby(
        ["query-id", "call_index"]
    ).indices

    phases = []
    phase_one_rows = []
    window_counts = []

    for query_id in pool_sizes.index:
        phase_one_count, phase_two_count = schedule.windows_for(
            pool_sizes[query_id]
        )

        available = sorted(
            (call_index, indices)
            for (window_query, call_index), indices in windows.items()
            if window_query == query_id
        )

        if any(
            call_index < 0
            or call_index >= phase_one_count + phase_two_count
            for call_index, _ in available
        ):
            raise ValueError(f"Invalid call index for {query_id}")

        phase_one = [
            indices
            for call_index, indices in available
            if call_index < phase_one_count
        ]

        phase_two = [
            indices
            for call_index, indices in available
            if call_index >= phase_one_count
        ]

        if not phase_one or not phase_two:
            raise ValueError(f"Missing phase for {query_id}")

        phases.append((phase_one, phase_two))
        phase_one_rows.extend(phase_one)

        window_counts.append([
            len(phase_one),
            len(phase_two)
        ])

    print("Calibrating reference evidence...")

    full_results, full_fits = evaluate(
        observations,
        candidates,
        rerankers,
        gamma,
        beta
    )

    phase_one_results, phase_one_fits = evaluate(
        observations.iloc[np.concatenate(phase_one_rows)],
        candidates,
        rerankers,
        gamma,
        beta
    )

    full_contrasts = paired_contrasts(full_results)
    phase_one_contrasts = paired_contrasts(phase_one_results)

    assert full_contrasts.shape == (50, 91)
    assert phase_one_contrasts.index.equals(full_contrasts.index)
    assert phase_one_contrasts.columns.equals(full_contrasts.columns)

    full_reference = full_contrasts.to_numpy()
    phase_one_reference = phase_one_contrasts.to_numpy()

    seeds = rng.integers(
        0, 2**32, size=REPLICATES
    )

    draws = {
        design: [] for design in DESIGNS
    }

    diagnostics = {
        design: [] for design in DESIGNS
    }

    print("Running phase-specific validation...")

    for replicate, seed in enumerate(seeds):
        samples = sample_phase_designs(
            phases, int(seed)
        )

        for design, selected_windows in samples.items():
            selected_rows = np.concatenate(selected_windows)

            evidence = observations.iloc[selected_rows]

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
                    f"{design}, replicate {replicate}, "
                    f"seed {seed}: {error}"
                ) from error

            contrasts = paired_contrasts(results)

            assert contrasts.index.equals(full_contrasts.index)
            assert contrasts.columns.equals(full_contrasts.columns)
            assert fits["converged"].all()

            draws[design].append(contrasts.to_numpy())

            covered_pairs = evidence[
                ["query-id", "corpus-id"]
            ].drop_duplicates().shape[0]

            diagnostics[design].append([
                fits["gradient_norm"].max(),
                fits["at_bound"].sum(),
                len(selected_windows),
                len(evidence),
                covered_pairs / len(candidates)
            ])

        if (replicate + 1) % 10 == 0:
            print(
                f"Completed {replicate + 1}/{REPLICATES}",
                flush=True
            )

    for design in DESIGNS:
        draws[design] = np.array(draws[design])
        diagnostics[design] = np.array(diagnostics[design])

    summary_tables = []

    # Resample whole replicate indices together.
    # This preserves the matched half/full bootstrap draws.
    mc_indices = rng.integers(
        0,
        REPLICATES,
        size=(MC_REPLICATES, REPLICATES)
    )

    mc_ratios = {}

    for phase, reference in [
        ("p1", phase_one_reference),
        ("p2", full_reference)
    ]:
        thin = draws[f"{phase}_thin"]
        boot_half = draws[f"{phase}_boot_half"]
        boot_full = draws[f"{phase}_boot_full"]

        empirical = conditional_variance(thin)

        predicted = (
            conditional_variance(boot_half)
            - conditional_variance(boot_full)
        )

        valid = predicted > MIN_VARIANCE

        ratios = np.full(len(predicted), np.nan)
        ratios[valid] = empirical[valid] / predicted[valid]

        batch_ratios = []

        for indices in mc_indices:
            empirical_batch = conditional_variance(
                thin[indices]
            )

            predicted_batch = (
                conditional_variance(boot_half[indices])
                - conditional_variance(boot_full[indices])
            )

            # Keep the original eligible pair set fixed.
            if (
                valid.any()
                and (predicted_batch[valid] > MIN_VARIANCE).all()
            ):
                batch_ratios.append(
                    np.median(
                        empirical_batch[valid]
                        / predicted_batch[valid]
                    )
                )

            else:
                batch_ratios.append(np.nan)

        batch_ratios = np.array(batch_ratios)
        mc_ratios[phase] = batch_ratios

        available = batch_ratios[np.isfinite(batch_ratios)]

        if available.size == MC_REPLICATES:
            lower, upper = np.quantile(
                available, [0.025, 0.975]
            )

        else:
            lower, upper = np.nan, np.nan

        median_ratio = (
            np.median(ratios[valid])
            if valid.any()
            else np.nan
        )

        print(f"\n{phase.upper()} thinning validation")
        print("Usable model pairs:", valid.sum())
        print("Median empirical/predicted ratio:", median_ratio)
        print("95% Monte Carlo interval:", lower, upper)
        print("Available MC replicates:", available.size)

        replicate_means = thin.mean(axis=1)
        reference_mean = reference.mean(axis=0)

        differences = replicate_means - reference_mean

        summary_tables.append(pd.DataFrame({
            "phase": phase,
            "model_a": [pair[0] for pair in full_contrasts.columns],
            "model_b": [pair[1] for pair in full_contrasts.columns],
            "reference_contrast": reference_mean,
            "empirical_thinning_variance": empirical,
            "predicted_thinning_variance": predicted,
            "variance_ratio": ratios,
            "bias": differences.mean(axis=0),
            "empirical_mean_variance": replicate_means.var(
                axis=0, ddof=1
            ),
            "mse": (differences**2).mean(axis=0)
        }))

    # H2d: mixed thinning versus all Phase 1 evidence,
    # at the same per-query number of retained windows.
    mixed_means = draws["mixed"].mean(axis=1)

    phase_one_mean = phase_one_reference.mean(axis=0)

    mixed_difference = (
        mixed_means.mean(axis=0) - phase_one_mean
    )

    mixed_mc_se = (
        mixed_means.std(axis=0, ddof=1)
        / np.sqrt(REPLICATES)
    )

    print("\nMatched-budget design comparison")
    print(
        "Median absolute difference (pp):",
        np.median(np.abs(mixed_difference)) * 100
    )
    print(
        "Maximum absolute difference (pp):",
        np.max(np.abs(mixed_difference)) * 100
    )
    print(
        "Pairs differing by more than one MC SE:",
        (np.abs(mixed_difference) > mixed_mc_se).sum()
    )
    print(
        "Pairs differing by more than two MC SE:",
        (np.abs(mixed_difference) > 2 * mixed_mc_se).sum()
    )

    for design in DESIGNS:
        records = diagnostics[design]

        print(f"\n{design}")
        print("Maximum gradient norm:", records[:, 0].max())
        print("Boundary fits:", int(records[:, 1].sum()))
        print("Mean retained windows:", records[:, 2].mean())
        print("Mean document coverage:", records[:, 4].mean())

    pd.concat(
        summary_tables,
        ignore_index=True
    ).to_csv(
        "results/fiqa/phase_summary.csv",
        index=False,
        mode="x"
    )

    open("results/fiqa/phase_validation.npz", "x").close()  # refuse to overwrite an archived result

    np.savez_compressed(
        "results/fiqa/phase_validation.npz",
        seed=SEED,
        seeds=seeds,
        mc_indices=mc_indices,
        query_ids=full_contrasts.index.to_numpy(dtype=str),
        model_pairs=np.array(
            list(full_contrasts.columns), dtype=str
        ),
        window_counts=np.array(window_counts),
        gamma=gamma,
        beta=beta,
        full_reference=full_reference,
        phase_one_reference=phase_one_reference,
        full_gradient_norms=full_fits["gradient_norm"].to_numpy(),
        phase_one_gradient_norms=phase_one_fits[
            "gradient_norm"
        ].to_numpy(),
        mixed_difference=mixed_difference,
        mixed_mc_se=mixed_mc_se,
        p1_mc_ratios=mc_ratios["p1"],
        p2_mc_ratios=mc_ratios["p2"],
        **draws,
        **{
            f"{design}_diagnostics": records
            for design, records in diagnostics.items()
        }
    )

    print("\nPhase validation completed.")
    print("Elapsed seconds:", perf_counter() - start)