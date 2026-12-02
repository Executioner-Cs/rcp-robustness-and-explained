from time import perf_counter

import numpy as np
import pandas as pd

from src.pipeline import (
    REVISION,
    DEVELOPMENT_TASKS,
    CRITERION_COLUMNS,
    load_task,
    evaluate,
    score_queries
)

from src.joint_calibration import (
    fit_joint_calibration,
    GRADIENT_TOLERANCE
)

from src.uncertainty import paired_contrasts

from experiments.synthetic_coverage import (
    group_clusters,
    sample_clusters
)


SEED = 20261129
REPLICATES = 30
COLD_START_CHECKS = 3
MIN_VARIANCE = 1e-12

OUTPUT = "results/development/pooled_joint_bootstrap_pilot"


def load_development_pool():

    pooled = [[], [], []]
    query_ids = []
    original_query_ids = []

    published_gamma = None
    published_beta = None
    models = None

    for task in DEVELOPMENT_TASKS:

        observations, candidates, rerankers, gamma, beta = (
            load_task(task)
        )

        task_ids = sorted(
            candidates["query-id"].unique()
        )

        task_models = sorted(
            rerankers["model"].unique()
        )

        assert len(task_ids) == 50
        assert len(task_models) == 14

        if published_gamma is None:

            published_gamma = gamma.copy()
            published_beta = beta.copy()
            models = task_models

        else:

            np.testing.assert_array_equal(
                gamma, published_gamma
            )

            np.testing.assert_array_equal(
                beta, published_beta
            )

            assert task_models == models

        mapping = {
            query_id: f"{task}:{query_id}"
            for query_id in task_ids
        }

        original_query_ids.extend(task_ids)

        query_ids.extend([
            mapping[query_id]
            for query_id in task_ids
        ])

        for index, frame in enumerate([
            observations,
            candidates,
            rerankers
        ]):

            renamed = frame.assign(
                **{
                    "query-id":
                        frame["query-id"].map(mapping)
                }
            )

            assert renamed["query-id"].notna().all()

            pooled[index].append(renamed)

    observations, candidates, rerankers = [
        pd.concat(frames, ignore_index=True)
        for frames in pooled
    ]

    assert len(query_ids) == 150
    assert len(set(query_ids)) == 150
    assert len(candidates) == 22500
    assert len(rerankers) == 315000

    assert observations[
        CRITERION_COLUMNS
    ].size == 749050

    return (
        observations,
        candidates,
        rerankers,
        published_gamma,
        published_beta,
        np.array(query_ids, dtype=str),
        np.array(original_query_ids, dtype=str)
    )


def fit_and_score(
    observations,
    candidates,
    rerankers,
    query_ids,
    initial_parameters=None,
    newton_first=False
):

    mapping = {
        query_id: index
        for index, query_id in enumerate(query_ids)
    }

    query_indices = observations[
        "query-id"
    ].map(mapping).to_numpy(dtype=int)

    fit = fit_joint_calibration(
        observations["tournament_score"].to_numpy(
            dtype=float
        ),
        observations[CRITERION_COLUMNS].to_numpy(
            dtype=float
        ),
        query_indices,
        len(query_ids),
        initial_parameters=initial_parameters,
        newton_first=newton_first
    )

    if not fit["converged"]:
        raise RuntimeError(
            f"Joint fit failed: {fit['gradient_norm']}"
        )

    assert fit["gradient_norm"] <= GRADIENT_TOLERANCE
    assert np.isfinite(fit["parameters"]).all()
    assert (fit["tau"] > 0).all()
    assert (fit["gamma"] > 0).all()

    np.testing.assert_allclose(
        fit["gamma"].sum(),
        len(CRITERION_COLUMNS),
        atol=1e-12,
        rtol=0
    )

    np.testing.assert_allclose(
        fit["beta"].sum(),
        0,
        atol=1e-12,
        rtol=0
    )

    parameters = pd.DataFrame({
        "query-id": query_ids,
        "tau": fit["tau"],
        "alpha": fit["alpha"]
    })

    scores = score_queries(
        parameters,
        candidates,
        rerankers,
        fit["gamma"],
        fit["beta"],
        k=10
    )

    contrasts = paired_contrasts(scores).loc[query_ids]

    assert contrasts.shape == (len(query_ids), 91)
    assert np.isfinite(contrasts.to_numpy()).all()

    return fit, contrasts


def verify_equivalence(
    first_fit,
    first_scores,
    second_fit,
    second_scores
):

    pd.testing.assert_index_equal(
        first_scores.index,
        second_scores.index
    )

    pd.testing.assert_index_equal(
        first_scores.columns,
        second_scores.columns
    )

    loss_gap = abs(
        first_fit["loss"] - second_fit["loss"]
    )

    contrast_gap = np.abs(
        first_scores.to_numpy()
        - second_scores.to_numpy()
    ).max()

    assert loss_gap <= 1e-7
    assert contrast_gap <= 1e-7

    np.testing.assert_array_equal(
        first_fit["at_bound"],
        second_fit["at_bound"]
    )

    return loss_gap, contrast_gap


def scope_means(contrasts):

    task_means = contrasts.reshape(
        3, 50, 91
    ).mean(axis=1)

    return np.vstack([
        task_means,
        task_means.mean(axis=0)
    ])


if __name__ == "__main__":

    start = perf_counter()

    (
        observations,
        candidates,
        rerankers,
        published_gamma,
        published_beta,
        query_ids,
        original_query_ids
    ) = load_development_pool()

    scopes = [
        *DEVELOPMENT_TASKS,
        "development_equal_weight"
    ]

    print("Queries:", len(query_ids))
    print("Candidate pairs:", len(candidates))
    print("Binary responses:",
          observations[CRITERION_COLUMNS].size)

    print("\nFitting pooled reference...")

    reference_fit, reference_contrasts = fit_and_score(
        observations,
        candidates,
        rerankers,
        query_ids
    )

    print("Reference loss:", reference_fit["loss"])
    print("Reference gradient:",
          reference_fit["gradient_norm"])
    print("Reference gamma:", reference_fit["gamma"])
    print("Reference beta:", reference_fit["beta"])
    print("Reference boundaries:",
          reference_fit["at_bound"].sum())

    # Independent reference initialization.
    _, conditional_fits = evaluate(
        observations,
        candidates,
        rerankers,
        published_gamma,
        published_beta
    )

    conditional_fits = conditional_fits.set_index(
        "query-id"
    ).loc[query_ids]

    gamma_raw = np.log(published_gamma)
    gamma_raw -= gamma_raw.mean()

    initialization = np.concatenate([
        conditional_fits["tau"].to_numpy(),
        conditional_fits["alpha"].to_numpy(),
        gamma_raw,
        published_beta - published_beta.mean()
    ])

    alternative_fit, alternative_contrasts = (
        fit_and_score(
            observations,
            candidates,
            rerankers,
            query_ids,
            initial_parameters=initialization
        )
    )

    reference_check = verify_equivalence(
        reference_fit,
        reference_contrasts,
        alternative_fit,
        alternative_contrasts
    )

    print("Reference initialization check:",
          reference_check)

    reference = reference_contrasts.to_numpy()

    reference_means = scope_means(reference)

    model_pairs = np.array(
        reference_contrasts.columns.tolist(),
        dtype=str
    )

    groups = group_clusters(
        observations,
        candidates,
        rerankers
    )

    rng = np.random.default_rng(SEED)

    # Draw independently within each task.
    query_draws = rng.integers(
        0, 50, size=(REPLICATES, 3, 50)
    )

    query_draws += (
        np.arange(3)[None, :, None] * 50
    )

    bootstrap_ids = [
        f"{index:04d}"
        for index in range(150)
    ]

    fixed_draws = np.empty((REPLICATES, 4, 91))
    refit_draws = np.empty_like(fixed_draws)

    refit_query_contrasts = np.empty(
        (REPLICATES, 150, 91)
    )

    parameters = []
    gamma_draws = []
    beta_draws = []
    gradients = []
    losses = []
    boundaries = []
    optimizer_paths = []
    runtimes = []
    cold_checks = []

    item_parameters = reference_fit["parameters"][300:]

    for replicate, stratified_draw in enumerate(query_draws):

        replicate_start = perf_counter()

        draw = stratified_draw.ravel()

        fixed_draws[replicate] = scope_means(
            reference[draw]
        )

        sampled = sample_clusters(
            groups,
            query_ids[draw],
            bootstrap_ids
        )

        initialization = np.concatenate([
            reference_fit["tau"][draw],
            reference_fit["alpha"][draw],
            item_parameters
        ])

        try:

            fit, contrasts = fit_and_score(
                *sampled,
                bootstrap_ids,
                initial_parameters=initialization,
                newton_first=True
            )

        except RuntimeError as error:

            raise RuntimeError(
                f"Replicate {replicate}: {error}"
            ) from error

        pd.testing.assert_index_equal(
            contrasts.columns,
            reference_contrasts.columns
        )

        refit_query_contrasts[replicate] = (
            contrasts.to_numpy()
        )

        refit_draws[replicate] = scope_means(
            contrasts.to_numpy()
        )

        if replicate < COLD_START_CHECKS:

            cold_fit, cold_contrasts = fit_and_score(
                *sampled,
                bootstrap_ids
            )

            loss_gap, contrast_gap = verify_equivalence(
                fit,
                contrasts,
                cold_fit,
                cold_contrasts
            )

            cold_checks.append([
                replicate,
                loss_gap,
                contrast_gap,
                cold_fit["gradient_norm"]
            ])

            print(
                "Cold-start verification:",
                replicate + 1,
                loss_gap,
                contrast_gap
            )

        parameters.append(fit["parameters"].copy())
        gamma_draws.append(fit["gamma"].copy())
        beta_draws.append(fit["beta"].copy())
        gradients.append(fit["gradient_norm"])
        losses.append(fit["loss"])
        boundaries.append(fit["at_bound"].copy())
        optimizer_paths.append(fit["optimizer_path"])

        runtime = perf_counter() - replicate_start
        runtimes.append(runtime)

        print(
            f"Replicate {replicate + 1}/{REPLICATES}",
            "| gradient:", fit["gradient_norm"],
            "| optimizer:", fit["optimizer_path"],
            "| boundaries:", fit["at_bound"].sum(),
            "| seconds:", round(runtime, 3),
            flush=True
        )

    assert np.isfinite(fixed_draws).all()
    assert np.isfinite(refit_draws).all()

    shifts = refit_draws - fixed_draws

    fixed_variance = fixed_draws.var(axis=0, ddof=1)
    refit_variance = refit_draws.var(axis=0, ddof=1)
    shift_variance = shifts.var(axis=0, ddof=1)

    covariance = (
        (fixed_draws - fixed_draws.mean(axis=0))
        * (shifts - shifts.mean(axis=0))
    ).sum(axis=0) / (REPLICATES - 1)

    np.testing.assert_allclose(
        refit_variance,
        fixed_variance + shift_variance + 2 * covariance,
        atol=1e-15,
        rtol=1e-10
    )

    valid = fixed_variance > MIN_VARIANCE

    kappa = np.divide(
        refit_variance,
        fixed_variance,
        out=np.full_like(fixed_variance, np.nan),
        where=valid
    )

    normalized_shift = np.divide(
        shift_variance,
        fixed_variance,
        out=np.full_like(fixed_variance, np.nan),
        where=valid
    )

    normalized_covariance = np.divide(
        2 * covariance,
        fixed_variance,
        out=np.full_like(fixed_variance, np.nan),
        where=valid
    )

    np.testing.assert_allclose(
        kappa[valid],
        (1 + normalized_shift + normalized_covariance)[valid],
        atol=1e-10,
        rtol=1e-10
    )

    summaries = []

    for index, scope in enumerate(scopes):

        usable = kappa[index, valid[index]]

        assert len(usable) > 0

        summary = pd.DataFrame({
            "scope": scope,
            "model_a": model_pairs[:, 0],
            "model_b": model_pairs[:, 1],
            "reference_contrast": reference_means[index],
            "fixed_variance": fixed_variance[index],
            "refit_variance": refit_variance[index],
            "shift_variance": shift_variance[index],
            "covariance": covariance[index],
            "kappa": kappa[index],
            "sd_ratio": np.sqrt(kappa[index]),
            "normalized_shift_variance":
                normalized_shift[index],
            "normalized_covariance_contribution":
                normalized_covariance[index],
            "mean_refit_shift": shifts[:, index].mean(axis=0)
        })

        summaries.append(summary)

        print("\nScope:", scope)
        print("Usable pairs:", len(usable))
        print("Mean kappa:", usable.mean())
        print("Median kappa:", np.median(usable))
        print("Minimum kappa:", usable.min())
        print("Maximum kappa:", usable.max())
        print("Pairs above 1:", (usable > 1).sum())
        print("Pairs below 1:", (usable < 1).sum())
        print("Median normalized shift variance:",
              np.nanmedian(normalized_shift[index]))
        print("Median normalized covariance:",
              np.nanmedian(normalized_covariance[index]))

    summary = pd.concat(summaries, ignore_index=True)

    assert len(summary) == 364

    elapsed = perf_counter() - start

    with open(f"{OUTPUT}.npz", "xb") as file:

        np.savez_compressed(
            file,
            revision=REVISION,
            seed=SEED,
            minimum_variance=MIN_VARIANCE,
            tasks=np.array(DEVELOPMENT_TASKS, dtype=str),
            scopes=np.array(scopes, dtype=str),
            query_ids=query_ids,
            original_query_ids=original_query_ids,
            model_pairs=model_pairs,
            query_draws=query_draws,
            reference=reference,
            reference_means=reference_means,
            reference_parameters=reference_fit["parameters"],
            reference_gamma=reference_fit["gamma"],
            reference_beta=reference_fit["beta"],
            reference_loss=reference_fit["loss"],
            reference_gradient=reference_fit["gradient_norm"],
            reference_boundary_flags=reference_fit["at_bound"],
            alternative_reference_parameters=
                alternative_fit["parameters"],
            alternative_reference_gradient=
                alternative_fit["gradient_norm"],
            reference_check=np.array(reference_check),
            fixed_draws=fixed_draws,
            refit_draws=refit_draws,
            refit_query_contrasts=refit_query_contrasts,
            fixed_variance=fixed_variance,
            refit_variance=refit_variance,
            shift_variance=shift_variance,
            covariance=covariance,
            kappa=kappa,
            parameters=np.array(parameters),
            gamma_draws=np.array(gamma_draws),
            beta_draws=np.array(beta_draws),
            gradients=np.array(gradients),
            losses=np.array(losses),
            boundary_flags=np.array(boundaries),
            optimizer_paths=np.array(optimizer_paths),
            cold_checks=np.array(cold_checks),
            runtimes=np.array(runtimes),
            elapsed_seconds=elapsed
        )

    summary.to_csv(
        f"{OUTPUT}_summary.csv",
        index=False,
        mode="x"
    )

    print("\nMatched variance decomposition passed.")
    print("Maximum gradient:", max(gradients))
    print("Bootstrap boundary fits:", np.sum(boundaries))
    print("Median replicate runtime:", np.median(runtimes))
    print("Total elapsed seconds:", elapsed)
    print("Pooled development bootstrap completed.")
