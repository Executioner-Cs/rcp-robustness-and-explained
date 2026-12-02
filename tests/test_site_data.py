import json

from scripts.export_site_data import build, markdown, sha256


def test_export_is_current():
    claims, series = build()

    # Round-trip through JSON so float formatting matches the saved files.
    with open("docs/data/claims.json") as file:
        assert json.loads(json.dumps(claims)) == json.load(file)

    with open("docs/data/series.json") as file:
        assert json.loads(json.dumps(series)) == json.load(file)

    with open("CLAIMS.md") as file:
        assert file.read() == markdown(claims)


def test_claim_provenance():
    claims, series = build()

    for entry in claims:
        assert entry["source"] and entry["aggregation"] and entry["scope"] and entry["finding"]
        assert entry["source_sha256"] == sha256(entry["source"])
        assert entry["status"] in {"verified-artifact", "protocol", "constant", "log-only"}
        assert entry["redistribution"]

    for entry in series:
        assert entry["aggregation"] and entry["sources"]
        for source in entry["sources"]:
            assert source["sha256"] == sha256(source["path"])


def test_selected_pairs_follow_the_rule():
    claims, series = build()
    by_id = {entry["id"]: entry for entry in series}
    selected = by_id["pooled.selected_pairs"]["values"]
    pooled = [row for row in by_id["pooled.kappa"]["values"]["rows"] if row[0] == "development_equal_weight"]
    kappas = sorted(row[4] for row in pooled)

    assert [entry["role"] for entry in selected] == ["median kappa", "largest |kappa - 1|"]
    assert selected[1]["kappa"] == max((row[4] for row in pooled), key=lambda value: abs(value - 1))
    assert abs(selected[0]["kappa"] - (kappas[45])) < 1e-15  # 91 pairs: the median is the 46th value
    assert all(len(entry["fixed_pp"]) == len(entry["refit_pp"]) == 30 for entry in selected)


def test_reversals_only_in_low_t_pairs():
    claims, _ = build()
    for entry in claims:
        if entry["id"].endswith("max_abs_t_among_reversals"):
            assert entry["value"] < 1


if __name__ == "__main__":
    test_export_is_current()
    test_claim_provenance()
    test_selected_pairs_follow_the_rule()
    test_reversals_only_in_low_t_pairs()
    print("Site data tests passed.")
