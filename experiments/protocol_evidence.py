from time import perf_counter

import numpy as np

from src.pipeline import load_task, evaluate, judged_pool_sizes
from src.uncertainty import paired_contrasts, bootstrap_phase_calls, simulate_judgments
from src.endpoints import separated

from experiments.fiqa_uncertainty import safe_ratio


# RQ1 for any task (research_design.md E-A, E-B, H1a, H1b). Generalises
# experiments/fiqa_uncertainty.py: for NanoFiQA2018Retrieval with its seed,
# evidence_run() reproduces that experiment's V1/V2 draws and lambda
# intervals exactly (scripts/verify_protocol_equivalence.py).

QUERY_BOOTSTRAP_REPLICATES = 1000


def replicate_contrasts(evidence, candidates, rerankers, gamma, beta, reference_frame):
    results, fits = evaluate(evidence, candidates, rerankers, gamma, beta)
    contrasts = paired_contrasts(results)

    assert contrasts.index.equals(reference_frame.index)
    assert contrasts.columns.equals(reference_frame.columns)
    assert fits["converged"].all()

    return contrasts.to_numpy(), fits["gradient_norm"].max(), int(fits["at_bound"].sum())


def evidence_run(task, seed, replicates, output, budgets=()):
    start = perf_counter()
    rng = np.random.default_rng(seed)

    observations, candidates, rerankers, gamma, beta = load_task(task)
    pool_sizes = judged_pool_sizes(task)

    full_results, full_fits = evaluate(observations, candidates, rerankers, gamma, beta)
    full_frame = paired_contrasts(full_results)
    reference = full_frame.to_numpy()
    number_of_queries, number_of_pairs = reference.shape

    reference_mean = reference.mean(axis=0)
    observed_query_variance = reference.var(axis=0, ddof=1)

    # Same call order as fiqa_uncertainty: replicate seeds, then query draws.
    seeds = rng.integers(0, 2**32, size=(2, replicates))

    draws = {}
    diagnostics = {}

    for method_index, method in enumerate(["V1", "V2"]):
        rows, gradients, boundaries = [], [], []

        for replicate in range(replicates):
            replicate_seed = int(seeds[method_index, replicate])

            if method == "V1":
                evidence = bootstrap_phase_calls(observations, pool_sizes, seed=replicate_seed)
            else:
                evidence = simulate_judgments(observations, full_fits, gamma, beta, seed=replicate_seed)

            contrasts, gradient, boundary = replicate_contrasts(
                evidence, candidates, rerankers, gamma, beta, full_frame
            )
            rows.append(contrasts)
            gradients.append(gradient)
            boundaries.append(boundary)

        draws[method] = np.array(rows)
        diagnostics[method] = np.column_stack([gradients, boundaries])
        print(f"{task} {method} done", flush=True)

    query_draws = rng.integers(
        0, number_of_queries, size=(QUERY_BOOTSTRAP_REPLICATES, number_of_queries)
    )

    arrays = dict(
        task=task,
        seed=seed,
        seeds=seeds,
        query_draws=query_draws,
        query_ids=full_frame.index.to_numpy(dtype=str),
        model_pairs=np.array(list(full_frame.columns), dtype=str),
        gamma=gamma,
        beta=beta,
        reference=reference,
        full_gradient_norms=full_fits["gradient_norm"].to_numpy(),
        full_boundary_flags=full_fits["at_bound"].to_numpy()
    )

    for method in ["V1", "V2"]:
        variances = draws[method].var(axis=0, ddof=1)

        lambda_draws = np.array([
            safe_ratio(variances[indices].mean(axis=0), reference[indices].var(axis=0, ddof=1))
            for indices in query_draws
        ])
        lower, upper = np.quantile(lambda_draws, [0.025, 0.975], axis=0)

        replicate_means = draws[method].mean(axis=1)

        # P_flip (E-A): sign change, and change of Holm-adjusted separation.
        reference_separated = separated(reference, adjust=True)
        status_flips = np.array([
            separated(draw, adjust=True) != reference_separated for draw in draws[method]
        ])

        key = method.lower()
        arrays[f"{key}_draws"] = draws[method]
        arrays[f"{key}_variances"] = variances
        arrays[f"{key}_lambda_intervals"] = np.stack([lower, upper])
        arrays[f"{key}_diagnostics"] = diagnostics[method]
        arrays[f"{key}_evidence_sd"] = np.sqrt(variances.sum(axis=0) / number_of_queries**2)
        arrays[f"{key}_lambda"] = safe_ratio(variances.mean(axis=0), observed_query_variance)
        arrays[f"{key}_sign_flip"] = (replicate_means * reference_mean < 0).mean(axis=0)
        arrays[f"{key}_status_flip"] = status_flips.mean(axis=0)
        arrays[f"{key}_any_flip"] = (
            (replicate_means * reference_mean < 0) | status_flips
        ).mean(axis=0)

    # Budget curves (H1a): V1 with a fraction of each phase's windows.
    if budgets:
        budget_seeds = rng.integers(0, 2**32, size=(len(budgets), replicates))
        budget_variances = []

        for budget_index, fraction in enumerate(budgets):
            rows = []
            for replicate in range(replicates):
                evidence = bootstrap_phase_calls(
                    observations, pool_sizes,
                    seed=int(budget_seeds[budget_index, replicate]), fraction=fraction
                )
                contrasts, _, _ = replicate_contrasts(
                    evidence, candidates, rerankers, gamma, beta, full_frame
                )
                rows.append(contrasts)

            budget_variances.append(np.array(rows).var(axis=0, ddof=1))
            print(f"{task} budget {fraction} done", flush=True)

        arrays["budgets"] = np.array(budgets, dtype=float)
        arrays["budget_seeds"] = budget_seeds
        arrays["budget_variances"] = np.array(budget_variances)

    arrays["elapsed_seconds"] = perf_counter() - start

    with open(f"{output}.npz", "xb") as file:
        np.savez_compressed(file, **arrays)

    return arrays


def budget_slope(budgets, query_variances, query_draws):
    # H1a: slope of log evidence variance on log budget, per pair, with a
    # query-bootstrap interval. Under F the expected slope is -1.
    log_budget = np.log(np.asarray(budgets, dtype=float))
    centred = log_budget - log_budget.mean()

    def slope(variances):
        totals = variances.sum(axis=1)  # budgets x pairs
        with np.errstate(divide="ignore"):
            log_total = np.log(totals)
        return (centred[:, None] * (log_total - log_total.mean(axis=0))).sum(axis=0) / (centred**2).sum()

    estimate = slope(query_variances)
    draws = np.array([slope(query_variances[:, indices]) for indices in query_draws])
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)

    return estimate, lower, upper
