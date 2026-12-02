
"""
Regression tests for optional Newton-first joint calibration.

Validates:
- Numerical equivalence against saved real-FiQA bootstrap fits.
- Backward compatibility of the original optimizer.
- Forced fallback when the curvature check fails.
- Boundary-solution fallback.
- Preservation of the original cold-start procedure.
"""

from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd

import src.joint_calibration as jc

from src.pipeline import (
    load_task,
    score_queries,
    CRITERION_COLUMNS
)

from src.uncertainty import paired_contrasts

from experiments.synthetic_coverage import (
    group_clusters,
    sample_clusters
)


LOSS_TOLERANCE = 1e-7
CONTRAST_TOLERANCE = 1e-7


def check_convergence(fit):

    assert fit["converged"]

    assert np.isfinite(fit["parameters"]).all()
    assert np.isfinite(fit["loss"])
    assert np.isfinite(fit["gradient_norm"])

    assert (
        fit["gradient_norm"]
        <= jc.GRADIENT_TOLERANCE
    )

    assert np.all(fit["tau"] >= jc.TAU_LOWER)
    assert np.all(fit["gamma"] > 0)

    np.testing.assert_allclose(
        fit["gamma"].sum(),
        len(fit["gamma"]),
        atol=1e-12,
        rtol=0
    )

    np.testing.assert_allclose(
        fit["beta"].sum(),
        0,
        atol=1e-12,
        rtol=0
    )


def check_equivalence(actual, expected):

    check_convergence(actual)
    check_convergence(expected)

    assert abs(
        actual["loss"] - expected["loss"]
    ) <= LOSS_TOLERANCE

    np.testing.assert_array_equal(
        actual["at_bound"],
        expected["at_bound"]
    )


def calculate_contrasts(fit, candidates, rerankers, query_ids):

    fitted = pd.DataFrame({
        "query-id": query_ids,
        "tau": fit["tau"],
        "alpha": fit["alpha"]
    })

    results = score_queries(
        fitted,
        candidates,
        rerankers,
        fit["gamma"],
        fit["beta"]
    )

    return paired_contrasts(results).loc[query_ids]


def test_real_fiqa():

    try:
        d = np.load(
            "results/fiqa/joint_bootstrap_pilot.npz"
        )

    except FileNotFoundError:
        raise FileNotFoundError(
            "results/ is missing: download and verify the results "
            "archive as described in README.md, then rerun"
        )

    query_ids = d["query_ids"].tolist()
    n = len(query_ids)

    reference = d["reference_parameters"]

    observations, candidates, rerankers, _, _ = (
        load_task("NanoFiQA2018Retrieval")
    )

    groups = group_clusters(
        observations,
        candidates,
        rerankers
    )

    sample_ids = [
        f"{i:04d}" for i in range(n)
    ]

    mapping = {
        qid: i
        for i, qid in enumerate(sample_ids)
    }

    for b in [0, 14, 29]:

        draw = d["query_draws"][b]

        obs, cand, runs = sample_clusters(
            groups,
            [query_ids[i] for i in draw],
            sample_ids
        )

        indices = obs["query-id"].map(
            mapping
        ).to_numpy(dtype=int)

        x = obs["tournament_score"].to_numpy(
            dtype=float
        )

        y = obs[CRITERION_COLUMNS].to_numpy(
            dtype=float
        )

        initialization = np.concatenate([
            reference[:n][draw],
            reference[n:2*n][draw],
            reference[2*n:]
        ])

        args = (x, y, indices, n)

        start = perf_counter()

        fit = jc.fit_joint_calibration(
            *args,
            initial_parameters=initialization,
            newton_first=True
        )

        elapsed = perf_counter() - start

        check_convergence(fit)

        assert (
            fit["optimizer_path"] == "newton-first"
        )

        assert fit["iterations"] == 0
        assert fit["evaluations"] == 0

        contrasts = calculate_contrasts(
            fit,
            cand,
            runs,
            sample_ids
        )

        np.testing.assert_array_equal(
            np.asarray(
                contrasts.columns.tolist(),
                dtype=str
            ),
            d["model_pairs"]
        )

        expected = d["refit_query_contrasts"][b]

        difference = np.max(np.abs(
            contrasts.to_numpy() - expected
        ))

        reference_loss, _ = jc.joint_loss_gradient(
            d["fitted_parameters"][b],
            *args
        )

        loss_difference = abs(
            fit["loss"] - reference_loss
        )

        assert difference <= CONTRAST_TOLERANCE
        assert loss_difference <= LOSS_TOLERANCE

        np.testing.assert_array_equal(
            fit["at_bound"],
            d["fitted_parameters"][b, :n]
            <= jc.TAU_LOWER
        )

        print(f"\nFiQA replicate {b + 1}")
        print("Optimizer path:", fit["optimizer_path"])
        print("Newton steps:", fit["newton_steps"])
        print("Gradient:", fit["gradient_norm"])
        print("Objective difference:", loss_difference)
        print("Contrast difference:", difference)
        print("Calibration runtime:", elapsed)

        if b == 0:

            legacy = jc.fit_joint_calibration(
                *args,
                initial_parameters=initialization
            )

            assert (
                legacy["optimizer_path"] == "lbfgsb"
            )

            check_equivalence(fit, legacy)

            # Artificially reject an otherwise valid
            # Newton solution at the curvature check.
            with patch.object(
                jc.np.linalg,
                "cholesky",
                side_effect=np.linalg.LinAlgError(
                    "Forced curvature rejection"
                )
            ) as mocked_cholesky:

                fallback = jc.fit_joint_calibration(
                    *args,
                    initial_parameters=initialization,
                    newton_first=True
                )

                mocked_cholesky.assert_called_once()

            assert (
                fallback["optimizer_path"]
                == "lbfgsb-fallback"
            )

            check_equivalence(fallback, legacy)

            np.testing.assert_array_equal(
                fallback["parameters"],
                legacy["parameters"]
            )

            print("\nForced fallback passed.")
            print(
                "Fallback reproduced original "
                "parameters bit-identically."
            )

    print("\nReal FiQA Newton-first tests passed.")


def test_boundary_and_cold_start():

    # Construct evidence in which judgments oppose
    # the tournament score ordering, forcing tau
    # toward its lower bound.

    x = np.tile(
        np.array([-1.0, 1.0]),
        20
    )

    y = np.repeat(
        (x < 0).astype(float)[:, None],
        5,
        axis=1
    )

    indices = np.zeros(
        len(x),
        dtype=int
    )

    args = (x, y, indices, 1)

    legacy = jc.fit_joint_calibration(*args)

    check_convergence(legacy)

    assert legacy["at_bound"][0]
    assert legacy["optimizer_path"] == "lbfgsb"

    # Enabling Newton-first without a warm start
    # must preserve the original cold-start path.

    cold = jc.fit_joint_calibration(
        *args,
        newton_first=True
    )

    assert cold["optimizer_path"] == "lbfgsb"

    check_equivalence(cold, legacy)

    np.testing.assert_array_equal(
        cold["parameters"],
        legacy["parameters"]
    )

    print("\nCold-start compatibility passed.")

    # Initialize directly at the fitted boundary.
    # Newton-first must route this solution through
    # the original optimizer.

    initialization = legacy["parameters"].copy()

    warm_legacy = jc.fit_joint_calibration(
        *args,
        initial_parameters=initialization
    )

    boundary = jc.fit_joint_calibration(
        *args,
        initial_parameters=initialization,
        newton_first=True
    )

    assert (
        boundary["optimizer_path"]
        == "lbfgsb-fallback"
    )

    assert boundary["at_bound"][0]

    check_equivalence(boundary, warm_legacy)

    np.testing.assert_array_equal(
        boundary["parameters"],
        warm_legacy["parameters"]
    )

    print("\nBoundary fallback passed.")
    print("Boundary tau:", boundary["tau"][0])
    print("Gradient:", boundary["gradient_norm"])


def main():

    start = perf_counter()

    test_real_fiqa()
    test_boundary_and_cold_start()

    print("\nAll Newton-first regression tests passed.")
    print("Total runtime:", perf_counter() - start)


if __name__ == "__main__":
    main()
