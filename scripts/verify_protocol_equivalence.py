import numpy as np

from src.pipeline import check, DEVELOPMENT_TASKS

from experiments.protocol_kappa import run as kappa_run
from experiments.protocol_evidence import evidence_run


# The protocol modules generalise the development experiments. Run with the
# development settings, they must reproduce the archived development
# results exactly. Run from the repository root after unpacking the results
# archive; outputs go to results/equivalence/ (create it first).

OUTPUT = "results/equivalence"


def compare(label, new, old, keys):
    failures = 0

    for key in keys:
        a, b = np.asarray(new[key]), np.asarray(old[key])
        same = np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
        failures += not same
        print(label, key, "identical" if same else "DIFFERENT", flush=True)

    return failures


if __name__ == "__main__":
    failures = 0

    pilot = np.load("results/development/pooled_joint_bootstrap_pilot.npz")
    kappa = kappa_run(list(DEVELOPMENT_TASKS), int(pilot["seed"]), 30, f"{OUTPUT}/kappa")

    # The pilot stored task-shaped draws with suite offsets; the module
    # stores the same draws flattened per replicate.
    check(np.array_equal(kappa["query_draws"], pilot["query_draws"].reshape(30, -1)), "query draws differ from the pilot")

    failures += compare("kappa", kappa, pilot, [
        "query_ids", "original_query_ids", "model_pairs", "reference", "reference_means",
        "reference_parameters", "alternative_reference_parameters", "fixed_draws",
        "refit_draws", "refit_query_contrasts", "fixed_variance", "refit_variance",
        "kappa", "parameters", "gamma_draws", "beta_draws", "gradients", "losses",
        "boundary_flags", "optimizer_paths", "cold_checks"
    ])

    fiqa = np.load("results/fiqa/evidence.npz")
    evidence = evidence_run("NanoFiQA2018Retrieval", int(fiqa["seed"]), 200, f"{OUTPUT}/evidence")

    failures += compare("evidence", evidence, fiqa, [
        "seeds", "query_draws", "query_ids", "model_pairs", "reference", "v1_draws",
        "v2_draws", "v1_variances", "v2_variances", "v1_lambda_intervals",
        "v2_lambda_intervals", "v1_diagnostics", "v2_diagnostics",
        "full_gradient_norms", "full_boundary_flags"
    ])

    if failures:
        raise SystemExit(f"{failures} arrays differ from the development results")

    print("All protocol modules reproduce the development results exactly.")
