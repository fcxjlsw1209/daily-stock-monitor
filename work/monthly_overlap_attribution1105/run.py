"""Measure the sensitivity of round 1073 to its individual changed holdings periods."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys


sys.path.insert(0,str(Path("work/monthly_tmus_revenue1002").resolve()))
from run import AUDIT, ENGINE, PATHS, check_stats, load, read, sha

OUT=Path("outputs/monthly_overlap_attribution1105")
RAW=Path("outputs/monthly_third_momentum978/execution")
PARENT=Path("outputs/monthly_overlap_consensus1073")
PARENT_CODE=Path("work/monthly_overlap_consensus1073/run.py")


def save(name, data):
    with (OUT/name).open("x") as file:
        json.dump(data,file,indent=2,allow_nan=False)
        file.write("\n")


def bindings():
    parent=load("overlapattribution1105_parent_pins",PARENT_CODE.resolve())
    plan=read(PARENT/"PLAN.json")
    result=read(PARENT/"RESULTS.json")
    prepared=read(PARENT/"PREPARED.json")
    assert plan["pins"]==parent.bindings()
    assert sha(PARENT/"PLAN.json")==result["plan_sha256"]==prepared["plan_sha256"]
    assert sha(PARENT/"PREPARED.json")==result["prepared_sha256"]
    assert sha(PARENT/"ORDERS.json")==prepared["orders_sha256"]
    files=[Path(__file__).resolve().relative_to(Path.cwd()),PARENT_CODE,
           *(PARENT/name for name in ("PLAN.json","PREPARED.json","ORDERS.json","RESULTS.json"))]
    for name,_,_ in PATHS:
        filename=f"lower_overlap_{name}.json"
        assert sha(PARENT/filename)==result["files"][filename]
        files.append(PARENT/filename)
    for directory, names in (
        (RAW/"prepared", ("META.json", "ORDERS.json")),
        (RAW/"full", tuple(f"incumbent_local67_{name}.json" for name, _, _ in PATHS)),
    ):
        receipt = read(directory/"COMPLETION.json")
        for filename in names:
            assert sha(directory/filename) == receipt["files"][filename]
            files.append(directory/filename)
        files.append(directory/"COMPLETION.json")
    return {str(file):sha(file) for file in files}



def register():
    save("PLAN.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "question": "How much of the fixed 1073 return advantage depends on individual holding changes relative to the original Local67?",
        "rules": "Use exact frozen orders from both strategies. Detect changed holdings by set equality per signal month, independent of outcomes. For every changed month, replace precisely that 1073 order with the original order and run all three original execution paths. Run original and unchanged 1073 again and verify their complete daily NAV curves against their archives. For same-close zero fees check the counterfactual by dividing out the reverted period's exact candidate-to-original return ratio. Use the actual replay for both next-open paths, including changed turnover. Summarize full CAGR, first88 and later34 CAGR, maximum drawdown and terminal equity for every removal.",
        "limitations": "These are ex post dependency checks on a repeatedly used sample. Reverted orders are diagnostics only. Replays retain estimated historical pools and retrospective adjusted prices. No revised candidate or adoption decision.",
        "paths": PATHS,
        "pins": bindings(),
    })


def compare(archive, equity):
    assert len(archive) == len(equity)
    for archived, (day, value) in zip(archive, equity.items()):
        assert archived["date"] == str(day.date())
        assert math.isclose(archived["equity"], value, rel_tol=1e-12)


def compact(metrics, slices):
    return {key: metrics[key] for key in ("cagr", "final_equity", "max_drawdown")} | {
        "first88_cagr": slices["first88"]["cagr"],
        "later34_cagr": slices["later34"]["cagr"],
    }


def run():
    assert read(OUT/"PLAN.json")["pins"] == bindings()
    audit = load("overlapattribution1105_audit", AUDIT)
    runner = audit.frozen_runner()
    meta = read(RAW/"prepared/META.json")
    close, opening = runner.Services().prices(runner.read(audit.SOURCE+"/PLAN.json"), meta, False)
    api = runner.outcomes()._LEGACY.replay
    engine = load("overlapattribution1105_engine", ENGINE).install(api.engine())
    original = read(RAW/"prepared/ORDERS.json")["incumbent_local67"]
    reference = read(PARENT/"ORDERS.json")["lower_overlap"]
    assert len(original) == len(reference) == len(meta["dates"]) == 122
    changes = []
    for i, (old, new) in enumerate(zip(original, reference)):
        assert old["date"] == new["date"] == meta["dates"][i]
        assert old["end"] == new["end"] == meta["ends"][i]
        assert len(set(old["symbols"])) == len(set(new["symbols"])) == 3
        if set(old["symbols"]) != set(new["symbols"]):
            changes.append(i)
    results = {}
    for name, timing, fee in PATHS:
        baseline = read(RAW/"full"/f"incumbent_local67_{name}.json")
        comparator = read(PARENT/f"lower_overlap_{name}.json")
        accords = {}
        for label, orders, archive in (
            ("original", original, baseline["DAILY"]),
            ("1073", reference, comparator["daily"]),
        ):
            path, equity, _, _, _ = api.run_path(engine, close.copy(), opening.copy(),
                                                   deepcopy(orders), deepcopy(meta), timing, fee)
            compare(archive, equity)
            check_stats(equity.tolist(), path["metrics"])
            accords[label] = compact(path["metrics"], api.split_stats(engine, equity, meta))
        reverted = []
        base_nav = {row["date"]:row["equity"] for row in baseline["DAILY"]}
        ref_nav = {row["date"]:row["equity"] for row in comparator["daily"]}
        ratios = []
        for i in changes:
            old, new = original[i], reference[i]
            orders = deepcopy(reference)
            orders[i] = deepcopy(old)
            path, equity, _, _, _ = api.run_path(engine, close.copy(), opening.copy(),
                                                   orders, deepcopy(meta), timing, fee)
            check_stats(equity.tolist(), path["metrics"])
            row = compact(path["metrics"], api.split_stats(engine, equity, meta))
            if timing == "close":
                start, end = old["date"], old["end"]
                ratio = (ref_nav[end]/ref_nav[start]) / (base_nav[end]/base_nav[start])
                assert math.isclose(ref_nav[meta["ends"][-1]] / ratio, row["final_equity"], rel_tol=1e-12)
                row["period_return_ratio"] = ratio
                ratios.append(ratio)
            row.update(signal=old["date"], through=old["end"],
                       original=old["symbols"], reference=new["symbols"],
                       impact_on_reference_cagr=accords["1073"]["cagr"]-row["cagr"])
            reverted.append(row)
        if timing == "close":
            terminal_ratio = accords["1073"]["final_equity"]/accords["original"]["final_equity"]
            assert math.isclose(math.prod(ratios), terminal_ratio, rel_tol=1e-12)
        results[name] = {"controls": accords, "reverted": reverted}
        print(json.dumps({"path": name, "changes": len(changes),
                          "minimum_cagr": min(r["cagr"] for r in reverted),
                          "positive_contributions": sum(r["impact_on_reference_cagr"]>1e-12 for r in reverted)}),
              flush=True)
    save("RESULTS.json", {"status": "DIAGNOSTIC_COMPLETE", "plan_sha256": sha(OUT/"PLAN.json"),
                          "changed_periods": len(changes), "results": results})


if __name__ == "__main__":
    {"register": register, "run": run}[sys.argv[1]]()
