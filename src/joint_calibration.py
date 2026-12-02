
import numpy as np

from scipy.optimize import minimize
from scipy.special import expit, softmax

from src.calibration import TAU_LOWER


ITEM_REGULARIZATION = 1e-4
GRADIENT_TOLERANCE = 1e-8


def aggregate_judgments(bt_scores, judgments, query_indices):
    keys = np.column_stack([query_indices, bt_scores])

    groups, inverse, counts = np.unique(
        keys,
        axis=0,
        return_inverse=True,
        return_counts=True
    )

    passes = np.zeros(
        (len(groups), judgments.shape[1]),
        dtype=float
    )

    np.add.at(passes, inverse, judgments)

    return (
        groups[:, 1],
        passes,
        groups[:, 0].astype(int),
        counts
    )


def joint_loss_gradient(
    parameters,
    bt_scores,
    judgments,
    query_indices,
    number_of_queries,
    counts=None
):
    number_of_criteria = judgments.shape[1]

    tau, alpha, gamma_raw, beta_raw = np.split(
        parameters,
        [
            number_of_queries,
            2 * number_of_queries,
            2 * number_of_queries + number_of_criteria
        ]
    )

    gamma = number_of_criteria * softmax(gamma_raw)
    beta = beta_raw - beta_raw.mean()

    theta = tau[query_indices] * bt_scores + alpha[query_indices]

    centered_theta = theta[:, None] - beta
    logits = gamma * centered_theta

    # When counts are supplied, judgments contains pass counts.
    placements = 1 if counts is None else counts[:, None]

    failures = placements - judgments

    response_count = (
        judgments.size if counts is None
        else int(counts.sum()) * number_of_criteria
    )

    item_scale = response_count * ITEM_REGULARIZATION

    # Stable aggregated binary cross-entropy.
    likelihood = (
        judgments * np.logaddexp(0, -logits)
        + failures * np.logaddexp(0, logits)
    ).sum()

    loss = (
        likelihood
        + 0.5 * np.sum((tau - 1)**2)
        + 0.125 * np.sum(alpha**2)
        + 0.5 * item_scale * (
            np.sum(gamma_raw**2)
            + np.sum(beta_raw**2)
        )
    )

    residuals = (
        failures * expit(logits)
        - judgments * expit(-logits)
    )

    theta_gradient = (
        residuals * gamma
    ).sum(axis=1)

    tau_gradient = np.bincount(
        query_indices,
        weights=theta_gradient * bt_scores,
        minlength=number_of_queries
    ) + tau - 1

    alpha_gradient = np.bincount(
        query_indices,
        weights=theta_gradient,
        minlength=number_of_queries
    ) + alpha / 4

    gamma_gradient = (
        residuals * centered_theta
    ).sum(axis=0)

    gamma_raw_gradient = gamma * (
        gamma_gradient
        - np.sum(gamma_gradient * gamma)
        / number_of_criteria
    ) + item_scale * gamma_raw

    beta_gradient = -(
        residuals * gamma
    ).sum(axis=0)

    beta_raw_gradient = (
        beta_gradient
        - beta_gradient.mean()
        + item_scale * beta_raw
    )

    return loss, np.concatenate([
        tau_gradient,
        alpha_gradient,
        gamma_raw_gradient,
        beta_raw_gradient
    ])


def joint_hessian(
    parameters,
    bt_scores,
    judgments,
    query_indices,
    number_of_queries,
    counts=None
):
    number_of_criteria = judgments.shape[1]

    tau, alpha, gamma_raw, beta_raw = np.split(
        parameters,
        [
            number_of_queries,
            2 * number_of_queries,
            2 * number_of_queries + number_of_criteria
        ]
    )

    gamma = number_of_criteria * softmax(gamma_raw)
    beta = beta_raw - beta_raw.mean()

    theta = tau[query_indices] * bt_scores + alpha[query_indices]

    centered_theta = theta[:, None] - beta
    logits = gamma * centered_theta

    placements = 1 if counts is None else counts[:, None]

    failures = placements - judgments

    response_count = (
        judgments.size if counts is None
        else int(counts.sum()) * number_of_criteria
    )

    residuals = (
        failures * expit(logits)
        - judgments * expit(-logits)
    )

    weights = placements * expit(logits) * expit(-logits)

    gamma_jacobian = (
        np.diag(gamma)
        - np.outer(gamma, gamma) / number_of_criteria
    )

    beta_jacobian = (
        np.eye(number_of_criteria)
        - np.ones(
            (number_of_criteria, number_of_criteria)
        ) / number_of_criteria
    )

    zeros = np.zeros_like(gamma_jacobian)

    item_jacobian = np.block([
        [gamma_jacobian, zeros],
        [zeros, beta_jacobian]
    ])

    hessian = np.zeros(
        (len(parameters), len(parameters))
    )

    item_start = 2 * number_of_queries

    # Query-specific Hessian blocks.
    for query in range(number_of_queries):
        selected = query_indices == query

        design = np.column_stack([
            bt_scores[selected],
            np.ones(selected.sum())
        ])

        query_weights = weights[selected]

        positions = np.array([
            query,
            number_of_queries + query
        ])

        curvature = (
            query_weights * gamma**2
        ).sum(axis=1)

        hessian[np.ix_(positions, positions)] = (
            design.T @ (curvature[:, None] * design)
            + np.diag([1.0, 0.25])
        )

        # Query-item interaction blocks.
        gamma_cross = design.T @ (
            query_weights * gamma * centered_theta[selected]
            + residuals[selected]
        )

        beta_cross = design.T @ (
            -query_weights * gamma**2
        )

        cross = np.column_stack([
            gamma_cross,
            beta_cross
        ]) @ item_jacobian

        hessian[positions, item_start:] = cross
        hessian[item_start:, positions] = cross.T

    # Shared item curvature.
    gamma_hessian = np.diag(
        (weights * centered_theta**2).sum(axis=0)
    )

    beta_hessian = np.diag(
        (weights * gamma**2).sum(axis=0)
    )

    item_cross = np.diag(
        (
            -weights * gamma * centered_theta
            - residuals
        ).sum(axis=0)
    )

    item_hessian = np.block([
        [gamma_hessian, item_cross],
        [item_cross, beta_hessian]
    ])

    item_hessian = (
        item_jacobian.T
        @ item_hessian
        @ item_jacobian
    )

    transformed_gradient = gamma_jacobian @ (
        residuals * centered_theta
    ).sum(axis=0)

    item_hessian[
        :number_of_criteria,
        :number_of_criteria
    ] += (
        np.diag(transformed_gradient)
        - (
            np.outer(transformed_gradient, gamma)
            + np.outer(gamma, transformed_gradient)
        ) / number_of_criteria
    )

    item_hessian += (
        response_count
        * ITEM_REGULARIZATION
        * np.eye(2 * number_of_criteria)
    )

    hessian[item_start:, item_start:] = item_hessian

    return hessian


def polish_joint_calibration(
    parameters,
    bt_scores,
    judgments,
    query_indices,
    number_of_queries,
    tolerance=GRADIENT_TOLERANCE,
    counts=None
):
    parameters = parameters.copy()

    arguments = (
        bt_scores,
        judgments,
        query_indices,
        number_of_queries,
        counts
    )

    for iteration in range(10):

        loss, gradient = joint_loss_gradient(
            parameters, *arguments
        )

        active = np.zeros(
            len(parameters), dtype=bool
        )

        active[:number_of_queries] = (
            (parameters[:number_of_queries] <= TAU_LOWER)
            & (gradient[:number_of_queries] >= 0)
        )

        projected = gradient.copy()
        projected[active] = 0

        gradient_norm = np.abs(projected).max()

        if gradient_norm <= tolerance:
            return parameters, iteration

        hessian = joint_hessian(
            parameters, *arguments
        )

        free = np.flatnonzero(~active)

        direction = np.zeros_like(parameters)

        try:
            direction[free] = np.linalg.solve(
                hessian[np.ix_(free, free)],
                -gradient[free]
            )

        except np.linalg.LinAlgError:
            return parameters, iteration

        if not np.isfinite(direction).all():
            return parameters, iteration

        for attempt in range(20):

            candidate = (
                parameters + 0.5**attempt * direction
            )

            candidate[:number_of_queries] = np.maximum(
                candidate[:number_of_queries],
                TAU_LOWER
            )

            new_loss, new_gradient = joint_loss_gradient(
                candidate, *arguments
            )

            at_bound = (
                candidate[:number_of_queries] <= TAU_LOWER
            )

            new_gradient[:number_of_queries] = np.where(
                at_bound,
                np.minimum(
                    new_gradient[:number_of_queries], 0
                ),
                new_gradient[:number_of_queries]
            )

            if (
                np.isfinite(new_loss)
                and np.isfinite(new_gradient).all()
                and new_loss <= (
                    loss + 8 * np.spacing(max(abs(loss), 1.0))
                )
                and np.abs(new_gradient).max() < gradient_norm
            ):
                parameters = candidate
                break

        else:
            return parameters, iteration

    return parameters, 10



def fit_joint_calibration(
    bt_scores,
    judgments,
    query_indices,
    number_of_queries,
    initial_parameters=None,
    aggregate=True,
    newton_first=False
):
    bt_scores = np.asarray(bt_scores, dtype=float)
    judgments = np.asarray(judgments, dtype=float)
    query_indices = np.asarray(query_indices)

    if (
        number_of_queries <= 0
        or judgments.ndim != 2
        or judgments.size == 0
    ):
        raise ValueError("Invalid query count or judgment matrix")

    if (
        bt_scores.shape != (len(judgments),)
        or query_indices.shape != bt_scores.shape
    ):
        raise ValueError("Invalid input dimensions")

    if not np.issubdtype(query_indices.dtype, np.integer):
        raise ValueError("Query indices must be integers")

    if not np.array_equal(
        np.unique(query_indices),
        np.arange(number_of_queries)
    ):
        raise ValueError("Every query must have evidence")

    if (
        not np.isfinite(bt_scores).all()
        or not np.isin(judgments, [0, 1]).all()
    ):
        raise ValueError("Invalid BT scores or nonbinary judgments")

    number_of_criteria = judgments.shape[1]

    number_of_parameters = (
        2 * number_of_queries
        + 2 * number_of_criteria
    )

    # Attempt direct Newton only when explicitly enabled
    # and a warm-start parameter vector is provided.
    attempt_newton = (
        newton_first and initial_parameters is not None
    )

    if initial_parameters is None:
        initial_parameters = np.concatenate([
            np.ones(number_of_queries),
            np.zeros(
                number_of_queries + 2 * number_of_criteria
            )
        ])

    initial_parameters = np.asarray(
        initial_parameters, dtype=float
    )

    if (
        initial_parameters.shape != (number_of_parameters,)
        or not np.isfinite(initial_parameters).all()
    ):
        raise ValueError("Invalid initial parameters")

    if (
        initial_parameters[:number_of_queries] < TAU_LOWER
    ).any():
        raise ValueError("Initial tau violates lower bound")

    # Compress repeated evidence before optimization.
    if aggregate:
        scores, passes, indices, counts = aggregate_judgments(
            bt_scores,
            judgments,
            query_indices
        )

    else:
        scores = bt_scores
        passes = judgments
        indices = query_indices
        counts = None

    arguments = (
        scores,
        passes,
        indices,
        number_of_queries,
        counts
    )

    bounds = (
        [(TAU_LOWER, None)] * number_of_queries
        + [(None, None)] * (
            number_of_parameters - number_of_queries
        )
    )

    parameters = None
    result = None
    newton_attempt_steps = 0

    # Fast optimization path.
    if attempt_newton:

        candidate, newton_attempt_steps = (
            polish_joint_calibration(
                initial_parameters,
                scores,
                passes,
                indices,
                number_of_queries,
                counts=counts
            )
        )

        # Boundary solutions are conservatively routed
        # through the original optimization procedure.
        if (
            np.isfinite(candidate).all()
            and np.all(
                candidate[:number_of_queries] > TAU_LOWER
            )
        ):
            candidate_loss, candidate_gradient = (
                joint_loss_gradient(
                    candidate,
                    bt_scores,
                    judgments,
                    query_indices,
                    number_of_queries
                )
            )

            candidate_gradient_norm = np.abs(
                candidate_gradient
            ).max()

            gamma_raw_candidate = candidate[
                2 * number_of_queries:
                2 * number_of_queries + number_of_criteria
            ]

            candidate_gamma = (
                number_of_criteria
                * softmax(gamma_raw_candidate)
            )

            if (
                np.isfinite(candidate_loss)
                and np.isfinite(candidate_gradient).all()
                and candidate_gradient_norm
                <= GRADIENT_TOLERANCE
                and np.isfinite(candidate_gamma).all()
                and np.all(candidate_gamma > 0)
            ):
                candidate_hessian = joint_hessian(
                    candidate, *arguments
                )

                # Verify positive definiteness at the
                # candidate stationary solution.
                if np.isfinite(candidate_hessian).all():

                    try:
                        np.linalg.cholesky(
                            candidate_hessian
                        )

                    except np.linalg.LinAlgError:
                        pass

                    else:
                        parameters = candidate
                        newton_steps = newton_attempt_steps

    # Original optimization path.
    #
    # Used for:
    # 1. Neutral cold starts.
    # 2. Newton-first disabled.
    # 3. Unsuccessful direct Newton attempts.
    if parameters is None:

        result = minimize(
            joint_loss_gradient,
            initial_parameters,
            args=arguments,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={
                "maxiter": 2000,
                "maxls": 50,
                "ftol": 1e-15,
                "gtol": 1e-6
            }
        )

        if not np.isfinite(result.x).all():
            raise RuntimeError(
                "Nonfinite fitted parameters"
            )

        parameters, newton_steps = (
            polish_joint_calibration(
                result.x,
                scores,
                passes,
                indices,
                number_of_queries,
                counts=counts
            )
        )

    # Always verify final convergence against the original,
    # uncompressed evidence.
    loss, gradient = joint_loss_gradient(
        parameters,
        bt_scores,
        judgments,
        query_indices,
        number_of_queries
    )

    if (
        not np.isfinite(loss)
        or not np.isfinite(gradient).all()
    ):
        raise RuntimeError("Nonfinite objective or gradient")

    tau, alpha, gamma_raw, beta_raw = np.split(
        parameters,
        [
            number_of_queries,
            2 * number_of_queries,
            2 * number_of_queries + number_of_criteria
        ]
    )

    gamma = number_of_criteria * softmax(gamma_raw)
    beta = beta_raw - beta_raw.mean()

    if (gamma <= 0).any():
        raise RuntimeError("Nonpositive fitted discrimination")

    at_bound = tau <= TAU_LOWER

    projected_gradient = gradient.copy()

    projected_gradient[:number_of_queries] = np.where(
        at_bound,
        np.minimum(
            gradient[:number_of_queries], 0
        ),
        gradient[:number_of_queries]
    )

    gradient_norm = np.abs(projected_gradient).max()

    return {
        "parameters": parameters,
        "tau": tau,
        "alpha": alpha,
        "gamma": gamma,
        "beta": beta,
        "loss": loss,
        "gradient_norm": gradient_norm,

        "query_gradient_norm": np.abs(
            projected_gradient[:2 * number_of_queries]
        ).max(),

        "item_gradient_norm": np.abs(
            gradient[2 * number_of_queries:]
        ).max(),

        "iterations": (
            0 if result is None else result.nit
        ),

        "evaluations": (
            0 if result is None else result.nfev
        ),

        "newton_steps": newton_steps,

        "newton_attempt_steps": newton_attempt_steps,

        "optimizer_path": (
            "newton-first"
            if result is None
            else (
                "lbfgsb-fallback"
                if attempt_newton
                else "lbfgsb"
            )
        ),

        "at_bound": at_bound,

        "success": (
            True if result is None else result.success
        ),

        "message": (
            "Direct Newton converged"
            if result is None
            else str(result.message)
        ),

        "converged": bool(
            gradient_norm <= GRADIENT_TOLERANCE
        ),

        "placement_rows": len(bt_scores),
        "optimization_rows": len(scores)
    }
