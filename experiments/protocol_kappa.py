from time import perf_counter

import numpy as np
import pandas as pd

from src.pipeline import REVISION, CRITERION_COLUMNS, load_task, evaluate

from experiments.synthetic_coverage import group_clusters, sample_clusters
from experiments.pooled_joint_bootstrap import (
    fit_and_score,
    verify_equivalence,
    COLD_START_CHECKS,
    MIN_VARIANCE
)


# Regime-R variance ratio kappa (research_design.md E-C) for any list of
# tasks. Generalises experiments/pooled_joint_bootstrap.py: with the three
# development tasks, its seed and 30 replicates, run() reproduces that
# pilot exactly (scripts/verify_protocol_equivalence.py). nested_interval() adds the
# statistical interval for sqrt(kappa) that PROTOCOL.md requires.

MODELS = 14


def load_pool(tasks):
    pooled = [[], [], []]
    query_ids = []
    original_query_ids = []
    published = None
    models = None
    sizes = []

    for task in tasks:
        observations, candidates, rerankers, gamma, beta = load_task(task)

        task_ids = sorted(candidates["query-id"].unique())
        task_models = sorted(rerankers["model"].unique())

        # Task sizes differ (NanoTouche2020Retrieval has 49 queries).
        assert len(task_ids) > 1
        assert len(task_models) == MODELS
        sizes.append(len(task_ids))

        if published is None:
            published = (gamma.copy(), beta.copy())
            models = task_models
        else:
            np.testing.assert_array_equal(gamma, published[0])
            np.testing.assert_array_equal(beta, published[1])
            assert task_models == models

        mapping = {query_id: f"{task}:{query_id}" for query_id in task_ids}
        original_query_ids.extend(task_ids)
        query_ids.extend(mapping[query_id] for query_id in task_ids)

        for index, frame in enumerate([observations, candidates, rerankers]):
            renamed = frame.assign(**{"query-id": frame["query-id"].map(mapping)})
            assert renamed["query-id"].notna().all()
            pooled[index].append(renamed)

    observations, candidates, rerankers = [
        pd.concat(frames, ignore_index=True) for frames in pooled
    ]

    assert len(set(query_ids)) == sum(sizes)

    return (
        observations, candidates, rerankers, published[0], published[1],
        np.array(query_ids, dtype=str), np.array(original_query_ids, dtype=str),
        np.array(sizes)
    )


def scope_means(contrasts, sizes):
    # Per-task means, then the equal-weight mean over tasks.
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    task_means = np.array([
        contrasts[bounds[t]:bounds[t + 1]].mean(axis=0) for t in range(len(sizes))
    ])
    return np.vstack([task_means, task_means.mean(axis=0)])


def stratified_draws(rng, replicates, sizes):
    # Query draws within each task, flattened to suite positions. With equal
    # task sizes this is the pilot's rng.integers(0, 50, (R, T, 50)) exactly.
    sizes = np.asarray(sizes)
    raw = rng.integers(0, sizes[None, :, None], size=(replicates, len(sizes), sizes.max()))
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    flat = np.array([
        np.concatenate([offsets[t] + raw[r, t, :sizes[t]] for t in range(len(sizes))])
        for r in range(replicates)
    ])
    return raw, flat


def variance_ratio(fixed_draws, refit_draws):
    fixed_variance = fixed_draws.var(axis=0, ddof=1)
    refit_variance = refit_draws.var(axis=0, ddof=1)
    valid = fixed_variance > MIN_VARIANCE

    kappa = np.divide(
        refit_variance, fixed_variance,
        out=np.full_like(fixed_variance, np.nan), where=valid
    )
    return fixed_variance, refit_variance, kappa


def matched_bootstrap(groups, query_ids, reference_fit, reference, draws,
                      sizes, columns, cold_checks=0, label=""):
    # One matched query-cluster bootstrap: the same draws feed the fixed-gain
    # and the joint-refit branches (research_design.md 6.3).
    replicates = len(draws)
    number_of_queries = len(query_ids)
    bootstrap_ids = [f"{index:04d}" for index in range(number_of_queries)]
    item_parameters = reference_fit["parameters"][2 * number_of_queries:]

    scopes = len(sizes) + 1
    fixed_draws = np.empty((replicates, scopes, reference.shape[1]))
    refit_draws = np.empty_like(fixed_draws)
    query_contrasts = np.empty((replicates, number_of_queries, reference.shape[1]))

    record = {key: [] for key in [
        "parameters", "gamma", "beta", "gradients", "losses",
        "boundaries", "paths", "runtimes", "cold_checks"
    ]}

    for replicate, draw in enumerate(draws):
        replicate_start = perf_counter()

        fixed_draws[replicate] = scope_means(reference[draw], sizes)

        sampled = sample_clusters(groups, query_ids[draw], bootstrap_ids)

        initialization = np.concatenate([
            reference_fit["tau"][draw],
            reference_fit["alpha"][draw],
            item_parameters
        ])

        try:
            fit, contrasts = fit_and_score(
                *sampled, bootstrap_ids,
                initial_parameters=initialization, newton_first=True
            )
        except RuntimeError as error:
            raise RuntimeError(f"{label} replicate {replicate}: {error}") from error

        pd.testing.assert_index_equal(contrasts.columns, columns)

        query_contrasts[replicate] = contrasts.to_numpy()
        refit_draws[replicate] = scope_means(contrasts.to_numpy(), sizes)

        if replicate < cold_checks:
            cold_fit, cold_contrasts = fit_and_score(*sampled, bootstrap_ids)
            loss_gap, contrast_gap = verify_equivalence(fit, contrasts, cold_fit, cold_contrasts)
            record["cold_checks"].append([replicate, loss_gap, contrast_gap, cold_fit["gradient_norm"]])

        record["parameters"].append(fit["parameters"].copy())
        record["gamma"].append(fit["gamma"].copy())
        record["beta"].append(fit["beta"].copy())
        record["gradients"].append(fit["gradient_norm"])
        record["losses"].append(fit["loss"])
        record["boundaries"].append(fit["at_bound"].copy())
        record["paths"].append(fit["optimizer_path"])
        record["runtimes"].append(perf_counter() - replicate_start)

        print(f"{label} replicate {replicate + 1}/{replicates} "
              f"seconds {record['runtimes'][-1]:.2f}", flush=True)

    return fixed_draws, refit_draws, query_contrasts, record


def fit_reference(observations, candidates, rerankers, gamma, beta, query_ids):
    reference_fit, reference_contrasts = fit_and_score(
        observations, candidates, rerankers, query_ids
    )

    # Independent initialization from conditional per-query fits.
    _, conditional = evaluate(observations, candidates, rerankers, gamma, beta)
    conditional = conditional.set_index("query-id").loc[query_ids]

    gamma_raw = np.log(gamma)
    gamma_raw -= gamma_raw.mean()

    initialization = np.concatenate([
        conditional["tau"].to_numpy(),
        conditional["alpha"].to_numpy(),
        gamma_raw,
        beta - beta.mean()
    ])

    alternative_fit, alternative_contrasts = fit_and_score(
        observations, candidates, rerankers, query_ids,
        initial_parameters=initialization
    )

    check = verify_equivalence(
        reference_fit, reference_contrasts, alternative_fit, alternative_contrasts
    )

    return reference_fit, reference_contrasts, alternative_fit, check


def run(tasks, seed, replicates, output, save_query_contrasts=True):
    start = perf_counter()

    observations, candidates, rerankers, gamma, beta, query_ids, original_query_ids, sizes = (
        load_pool(tasks)
    )

    reference_fit, reference_contrasts, alternative_fit, reference_check = fit_reference(
        observations, candidates, rerankers, gamma, beta, query_ids
    )

    reference = reference_contrasts.to_numpy()
    reference_means = scope_means(reference, sizes)
    model_pairs = np.array(reference_contrasts.columns.tolist(), dtype=str)
    groups = group_clusters(observations, candidates, rerankers)

    # Draw independently within each task; same call order as the pilot.
    rng = np.random.default_rng(seed)
    raw_draws, query_draws = stratified_draws(rng, replicates, sizes)

    fixed_draws, refit_draws, query_contrasts, record = matched_bootstrap(
        groups, query_ids, reference_fit, reference, query_draws,
        sizes, reference_contrasts.columns,
        cold_checks=COLD_START_CHECKS, label="main"
    )

    fixed_variance, refit_variance, kappa = variance_ratio(fixed_draws, refit_draws)

    arrays = dict(
        revision=REVISION,
        seed=seed,
        minimum_variance=MIN_VARIANCE,
        tasks=np.array(tasks, dtype=str),
        task_sizes=sizes,
        raw_query_draws=raw_draws,
        scopes=np.array([*tasks, "equal_weight"], dtype=str),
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
        alternative_reference_parameters=alternative_fit["parameters"],
        alternative_reference_gradient=alternative_fit["gradient_norm"],
        reference_check=np.array(reference_check),
        fixed_draws=fixed_draws,
        refit_draws=refit_draws,
        fixed_variance=fixed_variance,
        refit_variance=refit_variance,
        kappa=kappa,
        parameters=np.array(record["parameters"]),
        gamma_draws=np.array(record["gamma"]),
        beta_draws=np.array(record["beta"]),
        gradients=np.array(record["gradients"]),
        losses=np.array(record["losses"]),
        boundary_flags=np.array(record["boundaries"]),
        optimizer_paths=np.array(record["paths"]),
        cold_checks=np.array(record["cold_checks"]),
        runtimes=np.array(record["runtimes"]),
        elapsed_seconds=perf_counter() - start
    )

    if save_query_contrasts:
        arrays["refit_query_contrasts"] = query_contrasts

    with open(f"{output}.npz", "xb") as file:
        np.savez_compressed(file, **arrays)

    return arrays


def batch_mc_se(fixed_draws, refit_draws, batches):
    # Monte Carlo SE of sqrt(kappa) from equal batches of replicates.
    size = len(fixed_draws) // batches
    values = []

    for batch in range(batches):
        part = slice(batch * size, (batch + 1) * size)
        _, _, kappa = variance_ratio(fixed_draws[part], refit_draws[part])
        values.append(np.sqrt(kappa))

    values = np.array(values)
    return values.std(axis=0, ddof=1) / np.sqrt(batches)


def nested_interval(tasks, seed, outer, inner, output):
    # Statistical interval for sqrt(kappa): resample queries (outer), and
    # in each outer sample run a matched inner bootstrap with joint refits.
    start = perf_counter()

    observations, candidates, rerankers, gamma, beta, query_ids, _, sizes = load_pool(tasks)
    groups = group_clusters(observations, candidates, rerankers)
    number_of_queries = len(query_ids)
    outer_ids = np.array([f"o{index:04d}" for index in range(number_of_queries)], dtype=str)

    rng = np.random.default_rng(seed)
    _, outer_draws = stratified_draws(rng, outer, sizes)
    inner_draws = np.array([stratified_draws(rng, inner, sizes)[1] for _ in range(outer)])

    sqrt_kappa = []
    gradients = []
    runtimes = []

    for index in range(outer):
        outer_start = perf_counter()
        draw = outer_draws[index]

        sample = sample_clusters(groups, query_ids[draw], list(outer_ids))
        sample_fit, sample_contrasts = fit_and_score(*sample, list(outer_ids))

        sample_groups = group_clusters(*sample)
        fixed_draws, refit_draws, _, record = matched_bootstrap(
            sample_groups, outer_ids, sample_fit, sample_contrasts.to_numpy(),
            inner_draws[index], sizes, sample_contrasts.columns,
            label=f"outer {index + 1}/{outer}"
        )

        _, _, kappa = variance_ratio(fixed_draws, refit_draws)
        sqrt_kappa.append(np.sqrt(kappa))
        gradients.append(max(record["gradients"] + [sample_fit["gradient_norm"]]))
        runtimes.append(perf_counter() - outer_start)

    sqrt_kappa = np.array(sqrt_kappa)

    with open(f"{output}.npz", "xb") as file:
        np.savez_compressed(
            file,
            seed=seed,
            tasks=np.array(tasks, dtype=str),
            outer_draws=outer_draws,
            inner_draws=inner_draws,
            sqrt_kappa=sqrt_kappa,
            lower=np.nanpercentile(sqrt_kappa, 2.5, axis=0),
            upper=np.nanpercentile(sqrt_kappa, 97.5, axis=0),
            gradients=np.array(gradients),
            runtimes=np.array(runtimes),
            elapsed_seconds=perf_counter() - start
        )

    return sqrt_kappa


# Execution in parts: the same draws are generated in full in every part and
# only a slice of replicates is fitted, so merged parts equal a single run.

def run_part(tasks, seed, replicates, start, stop, output):
    observations, candidates, rerankers, gamma, beta, query_ids, _, sizes = load_pool(tasks)

    reference_fit, reference_contrasts, _, _ = fit_reference(
        observations, candidates, rerankers, gamma, beta, query_ids
    )
    reference = reference_contrasts.to_numpy()
    groups = group_clusters(observations, candidates, rerankers)

    rng = np.random.default_rng(seed)
    _, query_draws = stratified_draws(rng, replicates, sizes)

    fixed_draws, refit_draws, _, record = matched_bootstrap(
        groups, query_ids, reference_fit, reference, query_draws[start:stop],
        sizes, reference_contrasts.columns,
        cold_checks=max(0, min(COLD_START_CHECKS, stop) - start), label=f"part {start}"
    )

    with open(f"{output}_part_{start:04d}_{stop:04d}.npz", "xb") as file:
        np.savez_compressed(
            file, start=start, stop=stop, fixed_draws=fixed_draws, refit_draws=refit_draws,
            reference=reference, reference_parameters=reference_fit["parameters"],
            parameters=np.array(record["parameters"]), gamma_draws=np.array(record["gamma"]),
            beta_draws=np.array(record["beta"]), gradients=np.array(record["gradients"]),
            losses=np.array(record["losses"]), boundary_flags=np.array(record["boundaries"]),
            optimizer_paths=np.array(record["paths"]), runtimes=np.array(record["runtimes"])
        )


def merge_run(tasks, seed, replicates, part_files, output):
    parts = sorted((dict(np.load(path)) for path in part_files), key=lambda part: int(part["start"]))

    covered = np.concatenate([np.arange(int(p["start"]), int(p["stop"])) for p in parts])

    if not np.array_equal(covered, np.arange(replicates)):
        raise ValueError("Parts must cover every replicate exactly once")

    for part in parts[1:]:
        assert np.array_equal(part["reference"], parts[0]["reference"])
        assert np.array_equal(part["reference_parameters"], parts[0]["reference_parameters"])

    def stack(key):
        return np.concatenate([part[key] for part in parts])

    _, _, _, _, _, query_ids, original_query_ids, sizes = load_pool(tasks)
    rng = np.random.default_rng(seed)
    raw_draws, query_draws = stratified_draws(rng, replicates, sizes)

    fixed_draws, refit_draws = stack("fixed_draws"), stack("refit_draws")
    fixed_variance, refit_variance, kappa = variance_ratio(fixed_draws, refit_draws)

    with open(f"{output}.npz", "xb") as file:
        np.savez_compressed(
            file, revision=REVISION, seed=seed, tasks=np.array(tasks, dtype=str),
            task_sizes=sizes, raw_query_draws=raw_draws, query_draws=query_draws,
            scopes=np.array([*tasks, "equal_weight"], dtype=str),
            query_ids=query_ids, original_query_ids=original_query_ids,
            reference=parts[0]["reference"], reference_means=scope_means(parts[0]["reference"], sizes),
            reference_parameters=parts[0]["reference_parameters"],
            fixed_draws=fixed_draws, refit_draws=refit_draws, fixed_variance=fixed_variance,
            refit_variance=refit_variance, kappa=kappa, parameters=stack("parameters"),
            gamma_draws=stack("gamma_draws"), beta_draws=stack("beta_draws"),
            gradients=stack("gradients"), losses=stack("losses"),
            boundary_flags=stack("boundary_flags"), optimizer_paths=stack("optimizer_paths"),
            runtimes=stack("runtimes")
        )


def nested_part(tasks, seed, outer, inner, start, stop, output):
    observations, candidates, rerankers, gamma, beta, query_ids, _, sizes = load_pool(tasks)
    groups = group_clusters(observations, candidates, rerankers)
    outer_ids = np.array([f"o{index:04d}" for index in range(len(query_ids))], dtype=str)

    rng = np.random.default_rng(seed)
    _, outer_draws = stratified_draws(rng, outer, sizes)
    inner_draws = np.array([stratified_draws(rng, inner, sizes)[1] for _ in range(outer)])

    sqrt_kappa, gradients = [], []

    for index in range(start, stop):
        sample = sample_clusters(groups, query_ids[outer_draws[index]], list(outer_ids))
        sample_fit, sample_contrasts = fit_and_score(*sample, list(outer_ids))

        fixed_draws, refit_draws, _, record = matched_bootstrap(
            group_clusters(*sample), outer_ids, sample_fit, sample_contrasts.to_numpy(),
            inner_draws[index], sizes, sample_contrasts.columns, label=f"outer {index + 1}/{outer}"
        )

        _, _, kappa = variance_ratio(fixed_draws, refit_draws)
        sqrt_kappa.append(np.sqrt(kappa))
        gradients.append(max(record["gradients"] + [sample_fit["gradient_norm"]]))

    with open(f"{output}_part_{start:03d}_{stop:03d}.npz", "xb") as file:
        np.savez_compressed(file, start=start, stop=stop,
                            sqrt_kappa=np.array(sqrt_kappa), gradients=np.array(gradients))


def merge_nested(tasks, seed, outer, part_files, output):
    parts = sorted((dict(np.load(path)) for path in part_files), key=lambda part: int(part["start"]))
    covered = np.concatenate([np.arange(int(p["start"]), int(p["stop"])) for p in parts])

    if not np.array_equal(covered, np.arange(outer)):
        raise ValueError("Nested parts must cover every outer sample exactly once")

    sqrt_kappa = np.concatenate([part["sqrt_kappa"] for part in parts])

    with open(f"{output}.npz", "xb") as file:
        np.savez_compressed(
            file, seed=seed, tasks=np.array(tasks, dtype=str), sqrt_kappa=sqrt_kappa,
            lower=np.nanpercentile(sqrt_kappa, 2.5, axis=0),
            upper=np.nanpercentile(sqrt_kappa, 97.5, axis=0),
            gradients=np.concatenate([part["gradients"] for part in parts])
        )
