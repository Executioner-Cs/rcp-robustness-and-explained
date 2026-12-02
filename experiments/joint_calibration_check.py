from time import perf_counter

import numpy as np
import pandas as pd

from src.pipeline import (
    load_task,
    evaluate,
    score_queries,
    CRITERION_COLUMNS
)

from src.joint_calibration import (
    fit_joint_calibration,
    joint_loss_gradient,
    joint_hessian,
    GRADIENT_TOLERANCE
)

from src.uncertainty import paired_contrasts


if __name__ == "__main__":
    observations, candidates, rerankers, gamma, beta = load_task(
        "NanoFiQA2018Retrieval"
    )

    query_ids = sorted(
        observations["query-id"].unique()
    )

    number_of_queries = len(query_ids)

    query_indices = observations["query-id"].map({
        query_id: index
        for index, query_id in enumerate(query_ids)
    }).to_numpy()

    bt_scores = observations[
        "tournament_score"
    ].to_numpy(dtype=float)

    judgments = observations[
        CRITERION_COLUMNS
    ].to_numpy(dtype=float)

    print("Queries:", number_of_queries)
    print("Binary responses:", judgments.size)
    print("Gradient tolerance:", GRADIENT_TOLERANCE)

    # Fixed-item calibration reference.
    fixed_results, fixed_fits = evaluate(
        observations,
        candidates,
        rerankers,
        gamma,
        beta
    )

    fixed_fits = fixed_fits.set_index(
        "query-id"
    ).loc[query_ids]

    gamma_raw = np.log(gamma)
    gamma_raw -= gamma_raw.mean()

    # Initialization using published item parameters
    # and optimized fixed-item query parameters.
    published_initialization = np.concatenate([
        fixed_fits["tau"].to_numpy(),
        fixed_fits["alpha"].to_numpy(),
        gamma_raw,
        beta - beta.mean()
    ])

    neutral_initialization = np.concatenate([
        np.ones(number_of_queries),
        np.zeros(number_of_queries),
        np.zeros(len(gamma)),
        np.zeros(len(beta))
    ])

    fitted = {}
    joint_contrasts = {}

    for name, initialization in [
        ("neutral", neutral_initialization),
        ("published", published_initialization)
    ]:
        print(f"\nFitting from {name} initialization...")

        initial_loss, _ = joint_loss_gradient(
            initialization,
            bt_scores,
            judgments,
            query_indices,
            number_of_queries
        )

        print("Initial loss:", initial_loss)

        start = perf_counter()

        result = fit_joint_calibration(
            bt_scores,
            judgments,
            query_indices,
            number_of_queries,
            initial_parameters=initialization
        )

        fit_time = perf_counter() - start

        fitted[name] = result

        print("Optimizer success:", result["success"])
        print("Optimizer message:", result["message"])

        print("Final loss:", result["loss"])
        print("Loss improvement:", initial_loss - result["loss"])

        print(
            "Projected gradient norm:",
            result["gradient_norm"]
        )

        print(
            "Query gradient norm:",
            result["query_gradient_norm"]
        )

        print(
            "Item gradient norm:",
            result["item_gradient_norm"]
        )

        print("Iterations:", result["iterations"])
        print("Function evaluations:", result["evaluations"])
        print("Newton steps:", result["newton_steps"])

        print("Original rows:", result["placement_rows"])

        print("Optimization rows:", result["optimization_rows"])

        print(
            "Compression factor:",
            result["placement_rows"] / result["optimization_rows"]
        )

        print("Strict convergence:", result["converged"])
        print("Boundary fits:", result["at_bound"].sum())

        print("Gamma:", result["gamma"])
        print("Beta:", result["beta"])

        print("Gamma sum:", result["gamma"].sum())
        print("Beta sum:", result["beta"].sum())

        print("Minimum tau:", result["tau"].min())
        print("Maximum tau:", result["tau"].max())

        print(
            "Maximum raw gamma:",
            result["parameters"][
                2 * number_of_queries:
                2 * number_of_queries + len(gamma)
            ].max()
        )

        # Verify normalization and parameter constraints.
        np.testing.assert_allclose(
            result["gamma"].sum(),
            len(gamma),
            atol=1e-12,
            rtol=0
        )

        np.testing.assert_allclose(
            result["beta"].sum(),
            0,
            atol=1e-12,
            rtol=0
        )

        assert np.isfinite(result["parameters"]).all()
        assert (result["gamma"] > 0).all()
        assert (result["tau"] > 0).all()

        assert result["loss"] <= (
            initial_loss + 8 * np.spacing(abs(initial_loss))
        )

        if not result["converged"]:
            raise RuntimeError(
                f"{name} initialization failed strict convergence. "
                f"Gradient norm: {result['gradient_norm']}"
            )

        assert (
            result["gradient_norm"]
            <= GRADIENT_TOLERANCE
        )

        # Verify that the reported loss corresponds to the
        # final polished parameters.
        verified_loss, _ = joint_loss_gradient(
            result["parameters"],
            bt_scores,
            judgments,
            query_indices,
            number_of_queries
        )

        np.testing.assert_allclose(
            result["loss"],
            verified_loss,
            atol=1e-10,
            rtol=0
        )

        # Examine local curvature at the fitted solution.
        hessian = joint_hessian(
            result["parameters"],
            bt_scores,
            judgments,
            query_indices,
            number_of_queries
        )

        assert np.isfinite(hessian).all()

        np.testing.assert_allclose(
            hessian,
            hessian.T,
            atol=1e-9,
            rtol=1e-12
        )

        # Remove active query-scale coordinates when checking
        # curvature over the free parameters.
        free_parameters = np.ones(
            len(result["parameters"]),
            dtype=bool
        )

        free_parameters[:number_of_queries] = (
            ~result["at_bound"]
        )

        free_indices = np.flatnonzero(free_parameters)

        free_hessian = hessian[
            np.ix_(free_indices, free_indices)
        ]

        eigenvalues = np.linalg.eigvalsh(free_hessian)

        print(
            "Minimum free-Hessian eigenvalue:",
            eigenvalues.min()
        )

        print(
            "Maximum free-Hessian eigenvalue:",
            eigenvalues.max()
        )

        print(
            "Positive definite free Hessian:",
            bool((eigenvalues > 0).all())
        )

        if (eigenvalues <= 0).any():
            raise RuntimeError(
                f"{name} fit has nonpositive free-Hessian curvature"
            )

        print(
            "Free-Hessian condition number:",
            eigenvalues.max() / eigenvalues.min()
        )

        parameters = pd.DataFrame({
            "query-id": query_ids,
            "tau": result["tau"],
            "alpha": result["alpha"]
        })

        # Recompute retrieval scores using jointly fitted items.
        scores = score_queries(
            parameters,
            candidates,
            rerankers,
            result["gamma"],
            result["beta"]
        )

        contrasts = paired_contrasts(scores)

        assert contrasts.shape == (50, 91)
        assert np.isfinite(contrasts.to_numpy()).all()

        joint_contrasts[name] = contrasts

        print("Calibration seconds:", fit_time)
        print("Total diagnostic seconds:", perf_counter() - start)

    # Compare solutions obtained from the two initializations.
    print("\nInitialization sensitivity")

    loss_difference = abs(
        fitted["neutral"]["loss"]
        - fitted["published"]["loss"]
    )

    print("Absolute loss difference:", loss_difference)

    for parameter in ["tau", "alpha", "gamma", "beta"]:
        difference = np.max(np.abs(
            fitted["neutral"][parameter]
            - fitted["published"][parameter]
        ))

        print(f"Maximum {parameter} difference:", difference)

    assert joint_contrasts["neutral"].index.equals(
        joint_contrasts["published"].index
    )

    assert joint_contrasts["neutral"].columns.equals(
        joint_contrasts["published"].columns
    )

    contrast_difference = (
        joint_contrasts["neutral"]
        - joint_contrasts["published"]
    ).to_numpy()

    maximum_contrast_difference = np.abs(
        contrast_difference
    ).max()

    print(
        "Maximum initialization contrast difference:",
        maximum_contrast_difference
    )

    # Provisional numerical agreement thresholds.
    assert loss_difference <= 1e-7
    assert maximum_contrast_difference <= 1e-7

    print("Initialization agreement: passed")

    # Compare fixed-item and joint-item calibration.
    fixed_contrasts = paired_contrasts(fixed_results)

    assert fixed_contrasts.index.equals(
        joint_contrasts["published"].index
    )

    assert fixed_contrasts.columns.equals(
        joint_contrasts["published"].columns
    )

    fixed_mean = fixed_contrasts.mean(axis=0)
    joint_mean = joint_contrasts["published"].mean(axis=0)

    mean_difference = joint_mean - fixed_mean

    print("\nFixed versus joint calibration")

    print("Published gamma:", gamma)
    print("Joint gamma:", fitted["published"]["gamma"])

    print("Published beta:", beta)
    print("Joint beta:", fitted["published"]["beta"])

    print(
        "Median absolute mean contrast change (pp):",
        np.median(np.abs(mean_difference)) * 100
    )

    print(
        "Maximum absolute mean contrast change (pp):",
        np.max(np.abs(mean_difference)) * 100
    )

    reversals = (
        fixed_mean * joint_mean < 0
    )

    tie_changes = (
        (fixed_mean == 0) != (joint_mean == 0)
    )

    print(
        "Strict pairwise ranking reversals:",
        reversals.sum()
    )

    print(
        "Pairwise tie changes:",
        tie_changes.sum()
    )

    for model_a, model_b in reversals[reversals].index:
        print(
            "Reversed pair:",
            model_a,
            "vs",
            model_b
        )

    print("\nAll joint calibration diagnostics passed.")
