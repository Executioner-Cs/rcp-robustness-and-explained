import numpy as np


MIN_VARIANCE = 1e-12


with np.load("results/fiqa/phase_validation.npz") as data:
    window_counts = data["window_counts"]
    mc_indices = data["mc_indices"]

    for phase_index, phase in enumerate(["p1", "p2"]):
        print(f"\n{phase.upper()} diagnostics")

        thin = data[f"{phase}_thin"]
        boot_half = data[f"{phase}_boot_half"]
        boot_full = data[f"{phase}_boot_full"]

        number_of_queries = thin.shape[1]

        assert thin.shape == boot_half.shape == boot_full.shape
        assert len(window_counts) == number_of_queries

        available = window_counts[:, phase_index]

        retained = np.array([
            max(1, round(int(count) * 0.5))
            for count in available
        ])

        assert (available > 1).all()

        correction = (
            (available - retained)
            / (available - 1)
        )

        thinning_variances = thin.var(axis=0, ddof=1)
        half_variances = boot_half.var(axis=0, ddof=1)
        full_variances = boot_full.var(axis=0, ddof=1)

        empirical = (
            thinning_variances.sum(axis=0)
            / number_of_queries**2
        )

        original_prediction = (
            (half_variances - full_variances).sum(axis=0)
            / number_of_queries**2
        )

        corrected_prediction = (
            (half_variances * correction[:, None]).sum(axis=0)
            / number_of_queries**2
        )

        half_variance = (
            half_variances.sum(axis=0)
            / number_of_queries**2
        )

        full_variance = (
            full_variances.sum(axis=0)
            / number_of_queries**2
        )

        valid_full = full_variance > MIN_VARIANCE

        print(
            "Median half/full bootstrap variance ratio:",
            np.median(
                half_variance[valid_full]
                / full_variance[valid_full]
            )
        )

        print(
            "Original nonpositive predictions:",
            (original_prediction <= 0).sum()
        )

        print(
            "Original predictions below threshold:",
            (original_prediction <= MIN_VARIANCE).sum()
        )

        valid = corrected_prediction > MIN_VARIANCE

        if not valid.any():
            raise RuntimeError("No usable variance predictions")

        ratios = (
            empirical[valid]
            / corrected_prediction[valid]
        )

        print("\nMatched-budget FPC")
        print("Usable pairs:", valid.sum())
        print("Median empirical variance:", np.median(empirical))
        print(
            "Median predicted variance:",
            np.median(corrected_prediction)
        )
        print("Median variance ratio:", np.median(ratios))
        print("10th percentile:", np.quantile(ratios, 0.1))
        print("90th percentile:", np.quantile(ratios, 0.9))

        mc_ratios = []

        for indices in mc_indices:
            empirical_batch = (
                thin[indices].var(axis=0, ddof=1).sum(axis=0)
                / number_of_queries**2
            )

            predicted_batch = (
                (
                    boot_half[indices].var(axis=0, ddof=1)
                    * correction[:, None]
                ).sum(axis=0)
                / number_of_queries**2
            )

            if (predicted_batch[valid] > MIN_VARIANCE).all():
                mc_ratios.append(
                    np.median(
                        empirical_batch[valid]
                        / predicted_batch[valid]
                    )
                )

        print("Available MC replicates:", len(mc_ratios))

        if len(mc_ratios) == len(mc_indices):
            lower, upper = np.quantile(
                mc_ratios, [0.025, 0.975]
            )

            print("95% MC interval:", lower, upper)

            print(
                "Median within provisional band:",
                0.8 <= np.median(ratios) <= 1.25
            )

            print(
                "MC interval contains 1:",
                lower <= 1 <= upper
            )

        else:
            print("MC interval unavailable")


print("\nPhase diagnostics completed.")