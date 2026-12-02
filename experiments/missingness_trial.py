from time import perf_counter

import numpy as np
import pandas as pd

from src.pipeline import load_task
from src.sampling import sample_phase_calls, sample_phase_calls_weighted
from src.endpoints import decision_endpoints

from experiments.development_thinning import fit_and_score


# Development-only trial of removal mechanisms M0/M1/M2 (research_design.md
# section 7). Checks the code, the direction of any bias and the run time
# before the mechanisms are fixed in PROTOCOL.md. Not a confirmatory run.
SEED = 20261202
REPLICATES = 20

TASKS = ("NanoFEVERRetrieval", "NanoNFCorpusRetrieval")

# (name, phase one fraction, phase two fraction); same as development_thinning.
DESIGNS = (("p1_thin", 0.5, 0.0), ("p2_thin", 1.0, 0.5))

# (name, window covariate, strength); strength 0 is uniform removal.
MECHANISMS = (
    ("M0", "score", 0.0),
    ("M1_s1", "score", 1.0),
    ("M1_s2", "score", 2.0),
    ("M2_s1", "outcome", 1.0),
    ("M2_s2", "outcome", 2.0)
)

OUTPUT = "results/development/missingness_trial"


def document_gap(sampled, candidates):
    # Share of pool documents with no retained placement.
    pool = candidates.groupby("query-id")["corpus-id"].nunique()
    seen = sampled.groupby("query-id")["corpus-id"].nunique().reindex(pool.index, fill_value=0)
    return float((1 - seen / pool).mean())


if __name__ == "__main__":
    start = perf_counter()
    rng = np.random.default_rng(SEED)
    seeds = rng.integers(0, 2**32, size=REPLICATES)

    rows = []
    draws = {}

    for task in TASKS:
        observations, candidates, rerankers, gamma, beta = load_task(task)
        query_ids = sorted(candidates["query-id"].unique())
        pool_sizes = candidates.groupby("query-id").size().loc[query_ids]

        for design, phase_one, phase_two in DESIGNS:
            # Same-design full-evidence reference, as in development_thinning.
            reference_evidence = (
                sample_phase_calls(observations, pool_sizes, 1.0, 0.0, seed=SEED)
                if phase_two == 0 else observations
            )
            reference, _ = fit_and_score(
                reference_evidence, candidates, rerankers, gamma, beta, query_ids
            )
            reference = reference.to_numpy()
            reference_mean = reference.mean(axis=0)

            for mechanism, covariate, strength in MECHANISMS:
                replicate_means = np.empty((REPLICATES, reference.shape[1]))
                endpoint_rows = []
                gaps = []
                timer = perf_counter()

                for replicate, seed in enumerate(seeds):
                    sampled = sample_phase_calls_weighted(
                        observations, pool_sizes, phase_one, phase_two,
                        seed=int(seed), covariate=covariate, strength=strength
                    )
                    contrasts, _ = fit_and_score(
                        sampled, candidates, rerankers, gamma, beta, query_ids
                    )
                    contrasts = contrasts.to_numpy()

                    replicate_means[replicate] = contrasts.mean(axis=0)
                    endpoint_rows.append(decision_endpoints(reference, contrasts))
                    gaps.append(document_gap(sampled, candidates))

                errors = replicate_means - reference_mean
                bias = 100 * errors.mean(axis=0)
                sd = 100 * errors.std(axis=0, ddof=1)
                endpoints = pd.DataFrame(endpoint_rows)

                rows.append({
                    "task": task,
                    "design": design,
                    "mechanism": mechanism,
                    "median_abs_bias_pp": float(np.median(np.abs(bias))),
                    "max_abs_bias_pp": float(np.abs(bias).max()),
                    "median_sd_pp": float(np.median(sd)),
                    "median_bias_over_mcse": float(np.median(np.abs(bias) / (sd / np.sqrt(REPLICATES)))),
                    "mean_strict_reversals": float(endpoints["strict_reversals"].mean()),
                    "mean_separated_reversals_holm": float(endpoints["separated_reversals_holm"].mean()),
                    "mean_separation_flips_holm": float(endpoints["separation_flips_holm"].mean()),
                    "mean_document_gap": float(np.mean(gaps)),
                    "seconds_per_replicate": (perf_counter() - timer) / REPLICATES
                })
                draws[f"{task}|{design}|{mechanism}"] = replicate_means

                print(rows[-1], flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(f"{OUTPUT}_summary.csv", index=False, mode="x")

    with open(f"{OUTPUT}.npz", "xb") as file:
        np.savez_compressed(
            file,
            seed=SEED,
            replicate_seeds=seeds,
            keys=np.asarray(list(draws), dtype=str),
            replicate_means=np.stack(list(draws.values()))
        )

    print(summary.to_string(index=False))
    print("Elapsed seconds:", perf_counter() - start)
