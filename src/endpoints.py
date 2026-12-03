import numpy as np
from scipy import stats


# Decision endpoints of references/research_design.md section 9.
# Inputs are per-query contrasts: rows are queries, columns are model pairs,
# each value is model_a minus model_b for that query.

T_BANDS = [(0, 1), (1, 2), (2, 3), (3, np.inf)]


def paired_t(contrasts):
    # Paired t-test of two models over queries = one-sample t on contrasts.
    contrasts = np.asarray(contrasts, dtype=float)
    n = contrasts.shape[0]

    if n < 2:
        raise ValueError("Paired t needs at least two queries")

    mean = contrasts.mean(axis=0)
    sd = contrasts.std(axis=0, ddof=1)

    # A pair with identical contrasts on every query has no spread:
    # t is 0 when the mean is 0 and infinite otherwise.
    with np.errstate(divide="ignore", invalid="ignore"):
        t = mean / (sd / np.sqrt(n))

    t[(sd == 0) & (mean == 0)] = 0.0
    p = 2 * stats.t.sf(np.abs(t), df=n - 1)

    return t, p


def holm(p_values, alpha=0.05):
    # Holm step-down: reject the smallest p while p_(k) <= alpha / (m - k).
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    order = np.argsort(p_values, kind="stable")
    reject = np.zeros(m, dtype=bool)

    for rank, index in enumerate(order):
        # "not <=" also stops at NaN, which argsort places last.
        if not p_values[index] <= alpha / (m - rank):
            break
        reject[index] = True

    return reject


def separated(contrasts, alpha=0.05, adjust=False):
    t, p = paired_t(contrasts)

    if adjust:
        return holm(p, alpha)

    return p <= alpha


def decision_endpoints(reference, perturbed, alpha=0.05):
    reference = np.asarray(reference, dtype=float)
    perturbed = np.asarray(perturbed, dtype=float)

    if reference.ndim != 2 or perturbed.ndim != 2:
        raise ValueError("Contrasts must be query-by-pair matrices")

    if reference.shape[1] != perturbed.shape[1]:
        raise ValueError("Reference and perturbed must cover the same pairs")

    reference_mean = reference.mean(axis=0)
    perturbed_mean = perturbed.mean(axis=0)

    reversed_pairs = np.sign(reference_mean) * np.sign(perturbed_mean) < 0
    tie_changes = (reference_mean == 0) != (perturbed_mean == 0)

    reference_t, _ = paired_t(reference)

    result = {
        "pairs": int(reference.shape[1]),
        "strict_reversals": int(reversed_pairs.sum()),
        "strict_reversal_rate": float(reversed_pairs.mean()),
        "tie_changes": int(tie_changes.sum()),
    }

    for label, adjust in [("unadjusted", False), ("holm", True)]:
        separated_reference = separated(reference, alpha, adjust)
        separated_perturbed = separated(perturbed, alpha, adjust)

        count = int(separated_reference.sum())
        reversals = int((reversed_pairs & separated_reference).sum())

        result[f"separated_{label}"] = count
        result[f"separated_reversals_{label}"] = reversals
        result[f"separated_reversal_rate_{label}"] = (
            reversals / count if count else float("nan")
        )
        result[f"separation_flips_{label}"] = int(
            (separated_reference != separated_perturbed).sum()
        )
        result[f"separation_flip_rate_{label}"] = float(
            (separated_reference != separated_perturbed).mean()
        )

    absolute_t = np.abs(reference_t)

    for low, high in T_BANDS:
        in_band = (absolute_t >= low) & (absolute_t < high)
        name = f"t_{low}_{'inf' if high == np.inf else high}"
        result[f"{name}_pairs"] = int(in_band.sum())
        result[f"{name}_reversals"] = int((reversed_pairs & in_band).sum())

    return result


def kendall_tau_b(scores_a, scores_b):
    # Descriptive only: no p-value is reported (section 9, multiplicity).
    return float(stats.kendalltau(scores_a, scores_b, variant="b").statistic)
