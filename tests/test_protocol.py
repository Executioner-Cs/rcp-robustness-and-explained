import numpy as np

from experiments.protocol_evidence import budget_slope
from experiments.protocol_kappa import variance_ratio, batch_mc_se, scope_means, stratified_draws
from scripts.protocol_report import evidence_verdicts, kappa_verdicts


# Checks of the protocol code that turns saved draws into the reported
# verdicts. Reproduction of the development results is checked separately
# by scripts/verify_protocol_equivalence.py.


def test_variance_ratio_direction():
    # kappa is Var(refit) / Var(fixed): planted extra refit spread gives kappa > 1.
    rng = np.random.default_rng(0)
    fixed = rng.normal(size=(4000, 3))
    refit = fixed * np.array([1.0, 1.1, 0.9])
    _, _, kappa = variance_ratio(fixed, refit)
    assert np.allclose(np.sqrt(kappa), [1.0, 1.1, 0.9])

    # Batch Monte Carlo SE is zero when the ratio is exact in every batch.
    assert np.allclose(batch_mc_se(fixed, refit, 10), 0, atol=1e-12)
    print("Variance ratio direction checks passed.")


def test_scope_means_and_draws():
    contrasts = np.arange(10, dtype=float)[:, None]
    means = scope_means(contrasts, [4, 6])
    assert np.allclose(means[:, 0], [1.5, 6.5, 4.0])

    raw, flat = stratified_draws(np.random.default_rng(1), 5, [4, 6])
    assert flat.shape == (5, 10)
    assert (flat[:, :4] < 4).all() and (flat[:, 4:] >= 4).all()
    print("Scope means and stratified draws checks passed.")


def test_budget_slope_uses_budgets_and_sign():
    # Variance proportional to 1 / budget gives slope -1 exactly; the slope
    # must use the budgets passed in, and a steeper law gives a steeper slope.
    budgets = np.array([0.25, 0.5, 0.75, 1.0])
    base = np.ones((1, 20, 2))
    variances = base / budgets[:, None, None]
    variances[..., 1] = (base[..., 0] / budgets[:, None] ** 2)
    draws = np.random.default_rng(2).integers(0, 20, (50, 20))

    slope, lower, upper = budget_slope(budgets, variances, draws)
    assert np.allclose(slope, [-1, -2])
    assert np.allclose(lower, [-1, -2]) and np.allclose(upper, [-1, -2])

    shifted, _, _ = budget_slope([0.24, 0.5, 0.76, 1.0], variances, draws)
    assert not np.allclose(shifted, slope)
    print("Budget slope checks passed.")


def test_kappa_verdict_classes():
    # Three pairs: interval inside the band, straddling it, and above 1.
    main = {
        "scopes": np.array(["task"]),
        "kappa": np.array([[1.0, 1.0, 1.21]]),
        "fixed_draws": np.ones((20, 1, 3)) + np.random.default_rng(3).normal(0, 1, (20, 1, 3)),
    }
    main["refit_draws"] = main["fixed_draws"]
    nested = {"lower": np.array([[0.97, 0.90, 1.06]]), "upper": np.array([[1.03, 1.02, 1.15]])}
    verdict = kappa_verdicts(main, nested)["task"]
    assert verdict["negligible"] == 1
    assert verdict["inconclusive"] == 1
    assert verdict["different_above_1"] == 1 and verdict["different_below_1"] == 0
    print("Kappa verdict classes checks passed.")


def test_evidence_verdict_h1b_and_lambda():
    rng = np.random.default_rng(4)
    queries, pairs = 30, 3
    reference = np.column_stack([rng.normal(1, 0.1, queries), rng.normal(0, 1, queries), rng.normal(0.01, 1, queries)])
    noise = rng.uniform(0.5, 1.5, (4, queries, pairs))  # per-query spread gives the slope interval width
    data = {
        "v1_lambda_intervals": np.array([[0.0] * pairs, [0.01] * pairs]),
        "v1_lambda": np.full(pairs, 0.005),
        "budgets": np.array([0.25, 0.5, 0.75]),
        "budget_variances": noise[:3] / np.array([0.25, 0.5, 0.75])[:, None, None],
        "v1_variances": noise[3],
        "query_draws": rng.integers(0, queries, (40, queries)),
        "reference": reference,
        "v1_sign_flip": np.array([0.5, 0.2, 0.1]),
        "v1_any_flip": np.array([0.5, 0.2, 0.1]),
        "v1_evidence_sd": np.full(pairs, 0.001),
        "v2_evidence_sd": np.full(pairs, 0.001),
    }
    e = evidence_verdicts(data)
    assert e["lambda_verdict"] == "negligible"
    assert e["h1a"] == "not falsified"
    # The first pair has |t| >> 3 and flips half the time, so H1b fails.
    assert e["h1b"] == "not supported"
    print("Evidence verdict checks passed.")


if __name__ == "__main__":
    test_variance_ratio_direction()
    test_scope_means_and_draws()
    test_budget_slope_uses_budgets_and_sign()
    test_kappa_verdict_classes()
    test_evidence_verdict_h1b_and_lambda()
    print("All protocol checks passed.")
