import json
import numpy as np
import pandas as pd

from src.calibration import (
    calibration_loss,
    calibration_gradient,
    calibration_hessian,
    fit_query_calibration
)


def check_gradient(parameters, bt_scores, judgments, gamma, beta):
    parameters = np.array(parameters, dtype=float)

    analytic = calibration_gradient(
        parameters, bt_scores, judgments, gamma, beta
    )

    numeric = np.zeros(2)

    for i in range(2):
        step = 1e-6 * max(1.0, abs(parameters[i]))

        up = parameters.copy()
        down = parameters.copy()

        up[i] += step
        down[i] -= step

        numeric[i] = (
            calibration_loss(up, bt_scores, judgments, gamma, beta)
            - calibration_loss(down, bt_scores, judgments, gamma, beta)
        ) / (2 * step)

    np.testing.assert_allclose(
        analytic, numeric, rtol=1e-6, atol=1e-7, equal_nan=False
    )

    print(f"{parameters}: error = {np.abs(analytic - numeric)}")


def check_hessian(parameters, bt_scores, judgments, gamma, beta):
    parameters = np.array(parameters, dtype=float)

    analytic = calibration_hessian(
        parameters, bt_scores, judgments, gamma, beta
    )

    numeric = np.zeros((2, 2))

    for i in range(2):
        step = 1e-5 * max(1.0, abs(parameters[i]))

        up = parameters.copy()
        down = parameters.copy()

        up[i] += step
        down[i] -= step

        numeric[:, i] = (
            calibration_gradient(up, bt_scores, judgments, gamma, beta)
            - calibration_gradient(down, bt_scores, judgments, gamma, beta)
        ) / (2 * step)

    np.testing.assert_allclose(
        analytic, numeric, rtol=1e-6, atol=1e-7
    )

    np.testing.assert_allclose(analytic, analytic.T)

    eigenvalues = np.linalg.eigvalsh(analytic)
    assert np.all(eigenvalues > 0)

    print(f"Hessian {parameters}: error = {np.max(np.abs(analytic - numeric))}")
    print(f"Eigenvalues: {eigenvalues}")


def test_synthetic():
    bt_scores = np.array([-2.0, -0.5, 1.0, 2.0])
    judgments = np.array([[0, 0], [1, 0], [1, 1], [1, 1]])
    gamma = np.array([1.2, 0.8])
    beta = np.array([-0.5, 0.5])

    print("Synthetic gradient checks:")

    for parameters in [(1.0, 0.0), (2.3, -1.5), (0.01, 3.0)]:
        check_gradient(parameters, bt_scores, judgments, gamma, beta)
        check_hessian(parameters, bt_scores, judgments, gamma, beta)

def test_real_query():
    revision = "cb6c981c80a70b6a46f8b7ba3a60206a9fab5d8e"

    raw_dir = f"data/raw/nanobeir/{revision}/provenance"
    runs_dir = f"upstream-rcp/experiments/data/rcp-ndcg-nanobeir/{revision}/provenance/runs"

    with open(f"{raw_dir}/item_params.qwen35.json") as file:
        params = json.load(file)

    gamma = np.array(params["gamma"])
    beta = np.array(params["beta"])

    criteria = pd.read_parquet(
        f"{raw_dir}/judge_criteria/NanoFiQA2018Retrieval.parquet"
    )

    runs = pd.read_parquet(
        f"{runs_dir}/NanoFiQA2018Retrieval.parquet"
    )

    tournament = runs[
        runs["is_judge"] & runs["model"].str.contains("tournament")
    ][["query-id", "corpus-id", "score"]]

    query = criteria[criteria["query-id"] == "10246"].merge(
        tournament,
        on=["query-id", "corpus-id"],
        how="left",
        validate="many_to_one"
    )

    assert not query.empty
    assert query["score"].notna().all()

    bt_scores = query["score"].to_numpy()
    judgments = query[["C1", "C2", "C3", "C4", "C5"]].to_numpy()

    print("FiQA gradient checks:")

    for parameters in [(1.0, 0.0), (2.35, -7.32), (0.01, 3.0)]:
        check_gradient(parameters, bt_scores, judgments, gamma, beta)
        check_hessian(parameters, bt_scores, judgments, gamma, beta)

    fit = fit_query_calibration(bt_scores, judgments, gamma, beta)
    assert fit["converged"] and not fit["at_bound"]
    print(f"FiQA 10246 fit: {fit['tau']:.6f}, {fit['alpha']:.6f}, gradient norm {fit['gradient_norm']:.1e}")


def test_fit_at_tau_bound():
    # Responses fall as the BT score rises, so the unconstrained optimum has tau < 0
    bt_scores = np.linspace(-2, 2, 40)
    judgments = np.repeat((bt_scores < 0).astype(float)[:, None], 2, axis=1)
    gamma = np.array([1.2, 0.8])
    beta = np.array([-0.5, 0.5])

    fit = fit_query_calibration(bt_scores, judgments, gamma, beta)
    gradient = calibration_gradient([fit["tau"], fit["alpha"]], bt_scores, judgments, gamma, beta)

    # KKT at the active bound: tau-gradient non-negative, alpha-gradient zero
    assert fit["converged"] and fit["at_bound"]
    assert gradient[0] >= 0 and abs(gradient[1]) <= 1e-8
    print(f"Bound fit: tau {fit['tau']:.1e}, gradient {gradient}")



def test_fit_difficult_cases():
    gamma = np.array([1.2, 0.8])
    beta = np.array([-0.5, 0.5])
    rng = np.random.default_rng(1)

    # One-sided evidence and constant BT scores: identified only through the priors
    for bt_scores, judgments in [
        (rng.normal(0, 2, 200), np.zeros((200, 2))),
        (np.full(200, 0.7), (rng.random((200, 2)) < 0.3).astype(float)),
    ]:
        fit = fit_query_calibration(bt_scores, judgments, gamma, beta)
        assert fit["converged"] and np.isfinite(fit["loss"])

    # Nonfinite input must be reported as a failed fit, not hidden
    with np.errstate(all="ignore"):
        fit = fit_query_calibration(np.array([0.0, np.nan, 1.0]), np.ones((3, 2)), gamma, beta)
    assert not fit["converged"]
    print("Difficult-case fits: converged where defined, NaN input reported as not converged")

if __name__ == "__main__":
    test_synthetic()
    test_real_query()
    test_fit_at_tau_bound()
    test_fit_difficult_cases()

    print("All calibration checks passed.")