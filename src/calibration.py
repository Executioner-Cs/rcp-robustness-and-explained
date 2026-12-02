import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


TAU_LOWER = 1e-8


def calibration_loss(parameters, bt_scores, judgments, gamma, beta):
    tau, alpha = parameters

    theta = tau * bt_scores + alpha

    logits = gamma * (theta[:, None] - beta)

    bce = np.logaddexp(
        0,
        np.where(judgments == 1, -logits, logits)
    ).sum()

    tau_penalty = (tau - 1) ** 2 / 2
    alpha_penalty = alpha ** 2 / 8

    return bce + tau_penalty + alpha_penalty


def calibration_gradient(parameters, bt_scores, judgments, gamma, beta):
    tau, alpha = parameters

    theta = tau * bt_scores + alpha

    logits = gamma * (theta[:, None] - beta)

    residuals = (expit(logits) - judgments) * gamma

    tau_gradient = (
        residuals * bt_scores[:, None]
    ).sum() + (tau - 1)

    alpha_gradient = residuals.sum() + alpha / 4

    return np.array([
        tau_gradient,
        alpha_gradient
    ])


def calibration_hessian(parameters, bt_scores, judgments, gamma, beta):
    tau, alpha = parameters

    theta = tau * bt_scores + alpha

    logits = gamma * (theta[:, None] - beta)

    weights = expit(logits) * expit(-logits) * gamma ** 2

    h_tau_tau = (
        weights * bt_scores[:, None] ** 2
    ).sum() + 1

    h_tau_alpha = (
        weights * bt_scores[:, None]
    ).sum()

    h_alpha_alpha = weights.sum() + 1 / 4

    return np.array([
        [h_tau_tau, h_tau_alpha],
        [h_tau_alpha, h_alpha_alpha]
    ])


def projected_gradient_norm(parameters, gradient):
    if (
        not np.isfinite(parameters).all()
        or not np.isfinite(gradient).all()
        or parameters[0] < TAU_LOWER
    ):
        return np.inf

    # At the lower bound, only a negative tau-gradient violates KKT.
    if parameters[0] <= TAU_LOWER:
        gradient = np.array([
            min(gradient[0], 0.0),
            gradient[1]
        ])

    return np.max(np.abs(gradient))


def fit_query_calibration(
    bt_scores,
    judgments,
    gamma,
    beta,
    tolerance=1e-8
):
    bt_scores = np.asarray(bt_scores, dtype=float)
    judgments = np.asarray(judgments, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    beta = np.asarray(beta, dtype=float)

    if bt_scores.ndim != 1 or bt_scores.size == 0:
        raise ValueError(
            "Tournament scores must be a nonempty vector"
        )

    if (
        gamma.ndim != 1
        or gamma.size == 0
        or beta.shape != gamma.shape
    ):
        raise ValueError(
            "Item parameters must be nonempty vectors of equal length"
        )

    if judgments.shape != (bt_scores.size, gamma.size):
        raise ValueError(
            "Judgment shape must match scores and items"
        )

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError(
            "Tolerance must be finite and positive"
        )

    if not all(
        np.isfinite(values).all()
        for values in (bt_scores, judgments, gamma, beta)
    ):
        return {
            "tau": np.nan,
            "alpha": np.nan,
            "loss": np.nan,
            "gradient_norm": np.inf,
            "iterations": 0,
            "newton_steps": 0,
            "status": -1,
            "message": "Nonfinite calibration input",
            "at_bound": False,
            "converged": False
        }

    if (
        not np.isin(judgments, [0, 1]).all()
        or not (gamma > 0).all()
    ):
        raise ValueError(
            "Judgments must be binary and discriminations positive"
        )

    args = (bt_scores, judgments, gamma, beta)

    result = minimize(
        calibration_loss,
        x0=[1.0, 0.0],
        args=args,
        jac=calibration_gradient,
        method="L-BFGS-B",
        bounds=[
            (TAU_LOWER, None),
            (None, None)
        ],
        options={
            "maxiter": 500,
            "ftol": 1e-13
        }
    )

    parameters = result.x

    loss = calibration_loss(parameters, *args)
    gradient = calibration_gradient(parameters, *args)

    newton_steps = 0

    # Refine the optimizer's solution using bounded Newton steps.
    while (
        np.isfinite(loss)
        and np.isfinite(gradient).all()
        and np.isfinite(parameters).all()
        and projected_gradient_norm(parameters, gradient) > tolerance
        and newton_steps < 10
    ):
        hessian = calibration_hessian(parameters, *args)

        if not np.isfinite(hessian).all():
            break

        if parameters[0] <= TAU_LOWER and gradient[0] >= 0:
            # Tau remains at its bound; only alpha is free.
            direction = np.array([
                0.0,
                -gradient[1] / hessian[1, 1]
            ])
        else:
            direction = -np.linalg.solve(hessian, gradient)

        step = 1.0
        accepted = False

        while step >= 1e-10:
            candidate = parameters + step * direction

            candidate[0] = max(
                candidate[0], TAU_LOWER
            )

            candidate_loss = calibration_loss(candidate, *args)

            rounding_tolerance = (
                4 * np.finfo(float).eps * abs(loss)
            )

            if (
                np.isfinite(candidate_loss)
                and candidate_loss <= loss + rounding_tolerance
            ):
                accepted = True
                break

            step /= 2

        if not accepted:
            break

        parameters = candidate
        loss = candidate_loss
        gradient = calibration_gradient(parameters, *args)

        newton_steps += 1

    gradient_norm = projected_gradient_norm(
        parameters, gradient
    )

    return {
        "tau": parameters[0],
        "alpha": parameters[1],
        "loss": loss,
        "gradient_norm": gradient_norm,
        "iterations": result.nit,
        "newton_steps": newton_steps,
        "status": result.status,
        "message": str(result.message),
        "at_bound": parameters[0] <= TAU_LOWER,
        "converged": bool(
            np.isfinite(loss)
            and gradient_norm <= tolerance
        )
    }


def fit_all_queries(
    observations,
    criterion_columns,
    gamma,
    beta
):
    fits = []

    for query_id, group in observations.groupby("query-id"):
        bt_scores = group["tournament_score"].to_numpy()
        judgments = group[criterion_columns].to_numpy()

        fit = fit_query_calibration(
            bt_scores,
            judgments,
            gamma,
            beta
        )

        fit["query-id"] = query_id

        fits.append(fit)

    return fits