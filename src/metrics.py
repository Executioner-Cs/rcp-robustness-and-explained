import math

def dcg(gains, k=10):
    total = 0

    for i, gain in enumerate(gains[:k]):
        total += gain / math.log2(i + 2)

    return total

def ndcg(scores, gains, k=10):
    ranked = sorted(
        zip(scores, gains, strict=True),
        key=lambda pair: pair[0],
        reverse=True
    )

    ranked_gains = []

    i = 0

    while i < len(ranked):
        j = i + 1

        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1

        tied_gains = [gain for score, gain in ranked[i:j]]
        mean_gain = sum(tied_gains) / len(tied_gains)

        ranked_gains.extend([mean_gain] * len(tied_gains))

        i = j

    actual_dcg = dcg(ranked_gains, k)
    ideal_dcg = dcg(sorted(gains, reverse=True), k)

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg