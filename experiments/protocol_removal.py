from time import perf_counter

import numpy as np

from src.pipeline import load_task, evaluate, judged_pool_sizes, CRITERION_COLUMNS
from src.calibration import calibration_hessian
from src.sampling import sample_phase_calls, sample_phase_calls_weighted
from src.endpoints import decision_endpoints
from src.uncertainty import paired_contrasts

GRADIENT_TOLERANCE = 1e-8


def fit_and_score(observations, candidates, rerankers, gamma, beta, query_ids):
    # As experiments/development_thinning.fit_and_score, for any query count
    # (NanoTouche2020Retrieval has 49 queries).
    results, fits = evaluate(observations, candidates, rerankers, gamma, beta, k=10)
    fits = fits.set_index("query-id").loc[query_ids]

    assert len(fits) == len(query_ids)
    assert fits["converged"].all()
    assert fits["gradient_norm"].max() <= GRADIENT_TOLERANCE

    contrasts = paired_contrasts(results).loc[query_ids]

    assert contrasts.shape == (len(query_ids), 91)
    assert np.isfinite(contrasts.to_numpy()).all()

    return contrasts, fits


# RQ2 for any task (research_design.md section 7, E-D, H2a-H2c): removal
# mechanisms at matched budget. Every mechanism uses the same replicate
# seeds, so mechanism differences are paired (section 6.3).


def information(evidence, fits, gamma, beta):
    # Data part of the per-query Fisher information for (tau, alpha):
    # log-determinant of the Hessian without the prior terms.
    values = {}

    for query_id, group in evidence.groupby("query-id"):
        fit = fits.loc[query_id]
        hessian = calibration_hessian(
            [fit["tau"], fit["alpha"]],
            group["tournament_score"].to_numpy(dtype=float),
            group[CRITERION_COLUMNS].to_numpy(dtype=float),
            gamma, beta
        ) - np.diag([1.0, 0.25])
        sign, logdet = np.linalg.slogdet(hessian)
        values[query_id] = logdet if sign > 0 else np.nan

    return values


def document_gap(sampled, candidates):
    pool = candidates.groupby("query-id")["corpus-id"].nunique()
    seen = sampled.groupby("query-id")["corpus-id"].nunique().reindex(pool.index, fill_value=0)
    return float((1 - seen / pool).mean())


def removal_run(task, seed, replicates, designs, mechanisms, output):
    start = perf_counter()
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**32, size=replicates)

    observations, candidates, rerankers, gamma, beta = load_task(task)
    query_ids = sorted(candidates["query-id"].unique())
    pool_sizes = judged_pool_sizes(task).loc[query_ids]

    arrays = dict(task=task, seed=seed, replicate_seeds=seeds,
                  designs=np.array([d[0] for d in designs], dtype=str),
                  mechanisms=np.array([m[0] for m in mechanisms], dtype=str),
                  strengths=np.array([m[2] for m in mechanisms], dtype=float),
                  covariates=np.array([m[1] for m in mechanisms], dtype=str))

    for design, phase_one, phase_two in designs:
        # Same-design full-evidence reference (research_design.md 5.3).
        reference_evidence = (
            sample_phase_calls(observations, pool_sizes, 1.0, 0.0, seed=seed)
            if phase_two == 0 else observations
        )
        reference_frame, reference_fits = fit_and_score(
            reference_evidence, candidates, rerankers, gamma, beta, query_ids
        )
        reference = reference_frame.to_numpy()
        reference_information = information(reference_evidence, reference_fits, gamma, beta)

        arrays[f"{design}|reference"] = reference

        for mechanism, covariate, strength in mechanisms:
            replicate_means = np.empty((replicates, reference.shape[1]))
            endpoints = []
            gaps = np.empty(replicates)
            info_ratio = np.empty(replicates)
            gradients = np.empty(replicates)

            for replicate, replicate_seed in enumerate(seeds):
                sampled = sample_phase_calls_weighted(
                    observations, pool_sizes, phase_one, phase_two,
                    seed=int(replicate_seed), covariate=covariate, strength=strength
                )
                contrasts, fits = fit_and_score(
                    sampled, candidates, rerankers, gamma, beta, query_ids
                )
                contrasts = contrasts.to_numpy()

                replicate_means[replicate] = contrasts.mean(axis=0)
                endpoints.append(decision_endpoints(reference, contrasts))
                gaps[replicate] = document_gap(sampled, candidates)
                gradients[replicate] = fits["gradient_norm"].max()

                retained = information(sampled, fits, gamma, beta)
                info_ratio[replicate] = np.nanmean([
                    retained[q] - reference_information[q] for q in query_ids
                ])

            prefix = f"{design}|{mechanism}"
            arrays[f"{prefix}|replicate_means"] = replicate_means
            arrays[f"{prefix}|document_gap"] = gaps
            arrays[f"{prefix}|log_information_change"] = info_ratio
            arrays[f"{prefix}|gradients"] = gradients

            for key in ["strict_reversals", "separated_reversals_holm",
                        "separation_flips_holm", "tie_changes"]:
                arrays[f"{prefix}|{key}"] = np.array([row[key] for row in endpoints])

            print(f"{task} {design} {mechanism} done", flush=True)

    arrays["elapsed_seconds"] = perf_counter() - start

    with open(f"{output}.npz", "xb") as file:
        np.savez_compressed(file, **arrays)

    return arrays


def removal_summary(arrays, design, mechanism, baseline="M0"):
    # E-D quantities against the same-design reference, plus the paired
    # difference from uniform removal (H2a, H2c).
    reference_mean = arrays[f"{design}|reference"].mean(axis=0)
    means = arrays[f"{design}|{mechanism}|replicate_means"]
    replicates = len(means)

    errors = means - reference_mean
    bias = errors.mean(axis=0)
    variance = errors.var(axis=0, ddof=1)

    difference = means - arrays[f"{design}|{baseline}|replicate_means"]
    difference_mcse = difference.std(axis=0, ddof=1) / np.sqrt(replicates)

    with np.errstate(divide="ignore", invalid="ignore"):
        standardized = np.where(difference_mcse > 0, difference.mean(axis=0) / difference_mcse, 0.0)

    return {
        "bias": bias,
        "variance": variance,
        "rmse": np.sqrt(bias**2 + variance),
        "bias_mcse": np.sqrt(variance / replicates),
        "difference_from_baseline": difference.mean(axis=0),
        "difference_mcse": difference_mcse,
        "difference_z": standardized
    }
