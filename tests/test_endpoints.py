import numpy as np
from scipy import stats

from src.endpoints import (
    paired_t,
    holm,
    separated,
    decision_endpoints,
    kendall_tau_b
)


def test_paired_t_matches_scipy():
    rng = np.random.default_rng(0)
    contrasts = rng.normal(0.1, 1.0, size=(50, 7))

    t, p = paired_t(contrasts)
    expected = stats.ttest_1samp(contrasts, 0.0, axis=0)

    assert np.allclose(t, expected.statistic)
    assert np.allclose(p, expected.pvalue)

    # Zero spread: t is 0 for a zero mean and infinite otherwise.
    flat = np.array([[0.0, 2.0], [0.0, 2.0], [0.0, 2.0]])
    t, p = paired_t(flat)
    assert t[0] == 0 and p[0] == 1
    assert np.isinf(t[1]) and p[1] == 0

    print("Paired t matches scipy.")


def test_holm_hand_example():
    # Sorted: 0.005 <= 0.05/4, 0.01 <= 0.05/3, 0.03 > 0.05/2 -> stop.
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert holm(p).tolist() == [True, False, False, True]

    # Equivalent to comparing Holm-adjusted p-values with alpha.
    rng = np.random.default_rng(1)
    for _ in range(200):
        p = rng.uniform(0, 0.1, size=12)
        order = np.argsort(p)
        adjusted = np.maximum.accumulate(
            (len(p) - np.arange(len(p))) * p[order]
        )
        expected = np.zeros(len(p), dtype=bool)
        expected[order] = np.minimum(adjusted, 1) <= 0.05
        assert (holm(p) == expected).all()

    # A NaN p-value is never rejected.
    assert holm(np.array([0.001, np.nan])).tolist() == [True, False]

    print("Holm matches the hand example and adjusted p-values.")


def test_decision_endpoints_hand_example():
    # Pair 0: strongly positive in both. Pair 1: reverses. Pair 2: becomes a tie.
    reference = np.array([
        [3.0, 0.2, 0.1],
        [3.1, 0.3, -0.1],
        [2.9, 0.1, 0.2],
        [3.0, 0.2, 0.0]
    ])
    perturbed = np.array([
        [3.0, -0.2, 0.0],
        [3.1, -0.3, 0.0],
        [2.9, -0.1, 0.0],
        [3.0, -0.2, 0.0]
    ])

    result = decision_endpoints(reference, perturbed)

    assert result["pairs"] == 3
    assert result["strict_reversals"] == 1
    assert result["tie_changes"] == 1

    # Reference separation: pairs 0 and 1 separate, pair 2 does not.
    assert separated(reference).tolist() == [True, True, False]
    assert result["separated_unadjusted"] == 2
    assert result["separated_reversals_unadjusted"] == 1

    # Band counts cover every pair exactly once.
    bands = sum(result[key] for key in result if key.endswith("_pairs") and key.startswith("t_"))
    assert bands == 3

    print("Decision endpoints match the hand example.")


def test_kendall_tau_b():
    assert kendall_tau_b([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0

    with_ties = kendall_tau_b([1, 1, 2, 3], [1, 2, 2, 3])
    assert np.isclose(with_ties, stats.kendalltau([1, 1, 2, 3], [1, 2, 2, 3]).statistic)

    print("Kendall tau-b checks passed.")


if __name__ == "__main__":
    test_paired_t_matches_scipy()
    test_holm_hand_example()
    test_decision_endpoints_hand_example()
    test_kendall_tau_b()
    print("All endpoint checks passed.")
