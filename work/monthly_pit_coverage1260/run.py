"""Reconcile availability and holding consequences on the 122-signal axis."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

OUT = Path("outputs/monthly_pit_coverage1260")
ROOT = Path("outputs")
EARLY = ROOT / "monthly_pool_boundary664"
EARLY_STRESS = ROOT / "monthly_relative_sign_boundary1161"
MID = ROOT / "monthly_middle_boundary_vintages1172"
MID_CAP = ROOT / "monthly_cap_coverage1216_v2"
PUBLIC = ROOT / "monthly_rank_coverage1167"
LINEAGE = ROOT / "monthly_relative_sign_lineage1165_v2"
ORIGINAL = ROOT / "monthly_relative_sign1159"
JOINT = ROOT / "monthly_joint_pool1258"
TWO = ROOT / "monthly_two_month_pool1257"
FULL = ROOT / "monthly_full_boundary_stress1176"
DEEP = ROOT / "monthly_deeper_boundary1186_v2"
TOP35 = ROOT / "monthly_top35_extension" / "POOLS.json"
ROOTS = (EARLY, EARLY_STRESS, MID, MID_CAP, PUBLIC, LINEAGE, ORIGINAL, JOINT, TWO, FULL, DEEP)
EXTRAS = {
    ORIGINAL: ("PREPARED.json", "ORDERS.json"), EARLY_STRESS: ("PREPARED.json", "ORDERS.json"),
    PUBLIC: ("COLLECTION.json",), MID_CAP: ("ROWS.json",), JOINT: ("ORDERS.json",),
    TWO: ("ORDERS.json",), FULL: ("ORDERS.json",), DEEP: ("ORDERS.json", "PREPARED.json"),
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, data):
    with (OUT / name).open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def contract():
    files = [Path(__file__).resolve().relative_to(Path.cwd()), TOP35]
    for root in ROOTS:
        result = read(root / "RESULTS.json")
        assert sha(root / "PLAN.json") == result["plan_sha256"]
        assert all(sha(root / name) == result[name.removesuffix(".json").lower() + "_sha256"]
                   for name in EXTRAS.get(root, ()) if name not in {"ORDERS.json", "PREPARED.json"})
        files += [root / name for name in ("PLAN.json", "RESULTS.json", *EXTRAS.get(root, ()))]
    for root in (ORIGINAL, EARLY_STRESS, DEEP):
        receipt = read(root / "PREPARED.json")
        assert receipt["plan_sha256"] == sha(root / "PLAN.json")
        digest = receipt["files"]["ORDERS.json"] if root == DEEP else receipt["orders_sha256"]
        assert sha(root / "ORDERS.json") == digest
    for root in (FULL, JOINT, TWO):
        assert sha(root / "ORDERS.json") == read(root / "RESULTS.json")["orders_sha256"]
    return {
        "design": "Join early proxy rows, middle reconstruction and candidate exclusion evidence, directly recaptured late rank pages, and every specified frozen order path by signal date. Verify raw ranking response digests and frozen identities. Report separate source-vintage and holdings-sensitivity fields for all 122 signal dates.",
        "assessment": "Record priorities in order of observed holding changes and missing source vintages. A stable holding across tested scenarios cannot qualify an unverified roster. Mixed-vintage proxies and a later web response cannot prove contemporaneous full membership.",
        "pins": {str(path): sha(path) for path in files},
    }


def archived_pages():
    public = read(PUBLIC / "RESULTS.json")
    frozen = read(TOP35)
    assert public["compared_dates"] == len(public["dates"]) == 44
    result = {}
    for day, row in public["dates"].items():
        body = PUBLIC / f"{day}.html"
        if day == "2025-02-28":
            body = ROOT / "monthly_sap_rank_source1166" / "CMC_RESPONSE.html"
        assert sha(body) == row["raw_sha256"]
        symbols = [item["symbol"] for item in row["observed_rank_rows"]]
        for n in ("32", "35"):
            assert row["comparisons"][n]["same_order"] and row["comparisons"][n]["same_members"]
            assert symbols[:int(n)] == frozen[n][day]
        result[day] = {"matches_top32_and_35": True, "retrieved_utc": row["retrieved_utc"],
                       "response_sha256": row["raw_sha256"], "publication_vintage_verified": False}
    return result


def holding_paths():
    orders = {"deep_1186": read(DEEP / "ORDERS.json")["agree_only"]}
    for root, group, arm in ((EARLY_STRESS, "early", "agree_only"), (FULL, "wide", "agree_only"),
                             (JOINT, "joint", "candidate"), (TWO, "two_month", "original_score_common")):
        for key, case in read(root / "ORDERS.json").items():
            orders[f"{group}/{key}"] = case[arm]
    return orders


def run():
    plan = read(OUT / "PLAN.json")
    assert all(plan[key] == value for key, value in contract().items())
    early = {row["date"]: row for row in read(EARLY / "RESULTS.json")["rows"]}
    mid = read(MID / "RESULTS.json")["dates"]
    caps = read(MID_CAP / "ROWS.json")
    for issuer in caps.values():
        assert issuer.keys() == mid.keys()
    late = archived_pages()
    lineage = {r["date"]: r for r in read(LINEAGE / "RESULTS.json")["rows"]}
    original = read(ORIGINAL / "ORDERS.json")["agree_only"]
    paths = holding_paths()
    assert len(original) == 122 and len(early) == 53 and len(mid) == 25
    assert sum(map(len, (early, mid, late))) == len(set(early) | set(mid) | set(late)) == len(lineage) == len(original)
    assert all(len(rows) == 122 for rows in paths.values())
    assert set(lineage) == set(early) | set(mid) | set(late) == {row["date"] for row in original}

    rows = []
    schedules = Counter()
    for i, baseline in enumerate(original):
        day = baseline["date"]
        assert len(set(baseline["symbols"])) == 3 and baseline["symbols"] == lineage[day]["selected"]
        if day in early:
            status = "proxy_early"
            row = early[day]
            evidence = {"cutoff": row["asof"], "rank32": row["rank32"]["symbol"],
                        "rank33": row["rank33"]["symbol"], "rank_gap_fraction": row["cap_gap_fraction"],
                        "opposite_one_pct_can_reverse": row["one_percent_opposite_errors_can_reverse"]}
        elif day in mid:
            status = "proxy_middle"
            row = mid[day]
            vendor_rows = [issuer[day] for issuer in caps.values()]
            kinds = Counter(item["selected_evidence"]["kind"] for item in vendor_rows)
            evidence = {"cutoff": row["asof"], "rank32": row["boundary"][0], "rank33": row["boundary"][1],
                        "additional_issuer_evidence_counts": dict(kinds),
                        "covered_outside_top32_above_32nd_in_vendor": row["covered_outside_top32_above_32nd"]}
        else:
            status, evidence = "recaptured_late", late[day]
        changes = {}
        for key, orders in paths.items():
            item = orders[i]
            assert all(item[k] == baseline[k] for k in ("date", "end", "signal_date"))
            assert len(set(item["symbols"])) == 3
            if set(item["symbols"]) != set(baseline["symbols"]):
                changes[key] = item["symbols"]
        schedules[status, bool(changes)] += 1
        rows.append({"date": day, "status": status, "evidence": evidence, "selected": baseline["symbols"],
                     "changed_baskets": changes,
                     "selected_issuer_lineage_gaps": lineage[day]["selected_top32_symbols_with_reference_gap"]})

    queue = [row for row in rows if row["status"] != "recaptured_late" and row["changed_baskets"]]
    queue.sort(key=lambda row: (-len(row["changed_baskets"]), row["date"]))
    save("ROWS.json", rows)
    save("RESULTS.json", {
        "plan_sha256": sha(OUT / "PLAN.json"), "rows_sha256": sha(OUT / "ROWS.json"),
        "formations": len(rows), "tested_order_paths": len(paths),
        "coverage": {status: {"formations": schedules[status, False] + schedules[status, True],
                               "tested_holdings_changed": schedules[status, True]}
                     for status in ("proxy_early", "proxy_middle", "recaptured_late")},
        "evidence_priority": [{"date": row["date"], "times_changed": len(row["changed_baskets"]),
                               "rank_pair": [row["evidence"]["rank32"], row["evidence"]["rank33"]]}
                              for row in queue],
        "strict_pool_certified_formations": 0,
        "strict_pit_certified": False, "observer_modified": False,
    })


if __name__ == "__main__":
    if sys.argv[1:] == ["register"]:
        OUT.mkdir()
        save("PLAN.json", {**contract(), "registered_utc": datetime.now(timezone.utc).isoformat()})
    elif sys.argv[1:] == ["run"]:
        run()
    else:
        raise ValueError("Expected register or run")
