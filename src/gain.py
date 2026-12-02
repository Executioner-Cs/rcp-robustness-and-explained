from scipy.special import expit

def criterion_probability(theta, gamma, beta):
    logit = gamma * (theta - beta)
    return expit(logit)


def rcp_gain(theta, gamma, beta):
    weighted_sum = 0

    for g, b in zip(gamma, beta, strict=True):
        probability = criterion_probability(theta, g, b)
        weighted_sum += g * probability

    return weighted_sum / sum(gamma)