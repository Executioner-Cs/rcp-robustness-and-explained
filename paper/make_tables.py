import json


# Writes the LaTeX tables of paper/main.tex from the committed reports, so
# no number in a table is typed by hand. Run from the repository root:
#   python -m paper.make_tables

STAGES = (("validation", "Validation"), ("held_out", "Held-out"))


def short(task):
    return task.replace("Nano", "").replace("Retrieval", "")


def load(name):
    with open(f"reports/{name}") as file:
        return json.load(file)


def write(name, rows):
    with open(f"paper/tables/{name}.tex", "w") as file:
        file.write("\n".join(rows) + "\n")


def evidence_table(reports, sensitivity):
    rows = []
    for stage, label in STAGES:
        for task, v in reports[stage]["tasks"].items():
            e = v["evidence"]
            s = sensitivity[stage]["tasks"][task]["evidence"]
            frozen = s["h1a_frozen_rule"]
            both = s["h1a_realized_budgets_with_mc_error"]
            rows.append(
                f"{label} & {short(task)} & {e['median_sd_e_pp']:.3f} & {e['max_lambda']:.4f} & "
                f"{e['median_budget_slope']:.2f} & {frozen['share_excluding_minus_1']:.2f} & "
                f"{both['share_excluding_minus_1']:.2f} ({both['pairs_flatter_than_minus_1']}/{both['pairs_steeper_than_minus_1']}) & "
                f"{'yes' if e['h1b'] == 'supported' else 'no'} \\\\")
    write("evidence", rows)


def removal_table(reports, sensitivity):
    rows = []
    for stage, label in STAGES:
        for task, v in reports[stage]["tasks"].items():
            for design, m in v["removal"].items():
                d = sensitivity[stage]["tasks"][task]["removal"][design]
                rows.append(
                    f"{label} & {short(task)} & {design.replace('_', '-')} & "
                    f"{m['M1_s2']['median_abs_difference_pp']:.2f} & {m['M2_s2']['median_abs_difference_pp']:.2f} & "
                    f"{d['holm_separated_pairs']} & {d['min_margin_holm_separated_pp']:.2f} & "
                    f"{d['max_replicate_shift_any_pair_pp']:.2f} & {d['max_mean_strict_reversals_per_replicate']:.2f} \\\\")
    write("removal", rows)


def kappa_table(reports, sensitivity):
    rows = []
    for stage, label in STAGES:
        for scope, k in reports[stage]["kappa"].items():
            name = "Suite mean" if scope == "equal_weight" else short(scope)
            corr = sensitivity[stage]["kappa"][scope]["median_corr_fixed_refit"]
            rows.append(
                f"{label} & {name} & {k['median_sqrt_kappa']:.4f} & [{k['median_interval'][0]:.3f}, {k['median_interval'][1]:.3f}] & "
                f"{k['negligible']} & {k['inconclusive']} & {k['different_above_1'] + k['different_below_1']} & {corr:.4f} \\\\")
    write("kappa", rows)


def main():
    reports = {stage: load(f"{stage}_report.json") for stage, _ in STAGES}
    sensitivity = load("audit_sensitivity.json")
    evidence_table(reports, sensitivity)
    removal_table(reports, sensitivity)
    kappa_table(reports, sensitivity)
    print("Wrote paper/tables/evidence.tex, removal.tex, kappa.tex")


if __name__ == "__main__":
    main()
