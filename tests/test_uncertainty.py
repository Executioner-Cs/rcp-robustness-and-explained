import numpy as np
import pandas as pd

from src.pipeline import CRITERION_COLUMNS, load_task, evaluate
from src.sampling import sample_phase_calls
from src.calibration import calibration_loss

from src.uncertainty import (
    paired_contrasts,
    bootstrap_phase_calls,
    simulate_judgments,
    delta_variances
)


def test_paired_model_contrasts():
    results = pd.DataFrame({
        "query-id": ["q1", "q1", "q2", "q2"],
        "model": ["a", "b", "a", "b"],
        "rcp_ndcg": [0.8, 0.5, 0.4, 0.6]
    })

    contrasts = paired_contrasts(results)

    np.testing.assert_allclose(
        contrasts[("a", "b")].to_numpy(),
        [0.3, -0.2]
    )

    print("Paired contrast calculation passed.")


def test_bootstrap_preserves_window_multiplicity():
    rows = [
        ("q1", call_index, document_id)
        for call_index in range(40)
        for document_id in ["a", "b"]
    ]

    observations = pd.DataFrame(
        rows,
        columns=["query-id", "call_index", "corpus-id"]
    )

    pool_sizes = {"q1": 60}

    sample = bootstrap_phase_calls(
        observations, pool_sizes, seed=42
    )

    assert len(sample) == len(observations)

    assert len(sample[sample["call_index"] < 20]) == 40
    assert len(sample[sample["call_index"] >= 20]) == 40

    assert sample["call_index"].nunique() < 40

    for call_index, group in sample.groupby("call_index"):
        counts = group["corpus-id"].value_counts()

        assert set(counts.index) == {"a", "b"}
        assert counts["a"] == counts["b"]

    pd.testing.assert_frame_equal(
        sample,
        bootstrap_phase_calls(observations, pool_sizes, seed=42)
    )

    print("Bootstrap multiplicity and phase counts passed.")


def test_simulated_judgment_probabilities():
    observations = pd.DataFrame({
        "query-id": ["q1"] * 10000,
        "tournament_score": np.zeros(10000)
    })

    parameters = pd.DataFrame({
        "query-id": ["q1"],
        "tau": [1.0],
        "alpha": [0.0]
    })

    gamma = np.ones(5)
    beta = np.zeros(5)

    simulated = simulate_judgments(
        observations, parameters, gamma, beta, seed=42
    )

    observed_probabilities = simulated[CRITERION_COLUMNS].mean()

    np.testing.assert_allclose(
        observed_probabilities,
        np.full(5, 0.5),
        atol=0.02,
        rtol=0
    )

    pd.testing.assert_frame_equal(
        simulated,
        simulate_judgments(
            observations, parameters, gamma, beta, seed=42
        )
    )

    print("Simulated judgment probabilities passed.")
    print(observed_probabilities.to_numpy())


def test_binary_judgment_loss():
    bt_scores = np.array([-1.0, 1.0])
    judgments = np.array([[0, 1], [1, 0]])
    gamma = np.array([1.2, 0.8])
    beta = np.array([-0.5, 0.5])

    expected = calibration_loss(
        [1.0, 0.0], bt_scores, judgments, gamma, beta
    )

    for dtype in [np.uint8, bool]:
        actual = calibration_loss(
            [1.0, 0.0],
            bt_scores,
            judgments.astype(dtype),
            gamma,
            beta
        )

        assert actual == expected

    print("Binary judgment loss passed.")


def test_fiqa_uncertainty_integration():
    observations, candidates, rerankers, gamma, beta = load_task(
        "NanoFiQA2018Retrieval"
    )

    pool_sizes = candidates.groupby("query-id").size()

    full_results, full_fits = evaluate(
        observations, candidates, rerankers, gamma, beta
    )

    reduced_observations = sample_phase_calls(
        observations, pool_sizes, 0.5, 0.0, seed=42
    )

    bootstrap_observations = bootstrap_phase_calls(
        observations, pool_sizes, seed=42
    )

    simulated_observations = simulate_judgments(
        observations, full_fits, gamma, beta, seed=42
    )

    reference_contrasts = paired_contrasts(full_results)

    assert reference_contrasts.shape == (50, 91)

    for name, evidence in [
        ("Reduced Phase 1", reduced_observations),
        ("Window bootstrap", bootstrap_observations),
        ("Parametric simulation", simulated_observations)
    ]:
        results, fits = evaluate(
            evidence, candidates, rerankers, gamma, beta
        )

        contrasts = paired_contrasts(results)

        assert len(fits) == 50
        assert fits["converged"].all()
        assert len(results) == 700
        assert contrasts.shape == (50, 91)

        assert contrasts.index.equals(reference_contrasts.index)
        assert contrasts.columns.equals(reference_contrasts.columns)

        print(f"{name}: 50 converged fits, 700 scores, 91 pairs")

def test_delta_variances():
    observations, candidates, rerankers, gamma, beta = load_task(
        "NanoFiQA2018Retrieval"
    )

    results, fits = evaluate(
        observations, candidates, rerankers, gamma, beta
    )

    variances = delta_variances(
        observations,
        candidates,
        rerankers,
        fits,
        gamma,
        beta
    )

    smaller_step_variances = delta_variances(
        observations,
        candidates,
        rerankers,
        fits,
        gamma,
        beta,
        step=5e-5
    )

    assert variances.shape == (50, 91)

    assert variances.index.equals(
        smaller_step_variances.index
    )

    assert variances.columns.equals(
        smaller_step_variances.columns
    )

    np.testing.assert_allclose(
        variances.to_numpy(),
        smaller_step_variances.to_numpy(),
        rtol=1e-4,
        atol=1e-10,
        equal_nan=True
    )

    available = variances.to_numpy()
    available = available[np.isfinite(available)]

    assert available.size > 0
    assert (available >= 0).all()

    print("Delta method dimensions and step-size check passed.")
    print("Available variance estimates:", available.size)
    print("Unavailable estimates:", variances.isna().sum().sum())


if __name__ == "__main__":
    test_paired_model_contrasts()
    test_bootstrap_preserves_window_multiplicity()
    test_simulated_judgment_probabilities()
    test_binary_judgment_loss()
    test_fiqa_uncertainty_integration()
    test_delta_variances()

    print("All uncertainty integration checks passed.")