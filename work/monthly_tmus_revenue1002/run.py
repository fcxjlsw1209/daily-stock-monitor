"""Compare the existing PLTR revenue variant with one verified new paired opportunity."""
from copy import deepcopy
from datetime import date, datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import statistics
import sys

ROOT = Path.cwd()
OUT = Path("outputs/monthly_tmus_revenue1002")
PREVIOUS = Path("outputs/monthly_pltr_revenue1001/execution")
PLTR = PREVIOUS.parent / "SOURCE_REVIEW.json"
TMUS_DIR = Path("outputs/monthly_earnings_repair/batch_technology_industrial/TMUS/raw")
REPORT = TMUS_DIR / "7ac7c5dbd186053b79b3.bin"
REPORT_RECEIPT = TMUS_DIR / "7ac7c5dbd186053b79b3.meta.json"
SEC = Path("outputs/index_union/sources/sec_identity/0001283699_submissions.json")
SEC_RECEIPT = SEC.with_suffix(".provenance.json")
CALENDAR = Path("outputs/monthly_paired_target143/CALENDAR.json")
CHOICES = Path("outputs/monthly_headroom977/CHOICES.json")
RANKS = Path("outputs/monthly_reference_price976/execution/prepared/SCORES.json")
AUDIT = Path("work/monthly_neutral_funding341_failure/audit.py")
ENGINE = Path("work/monthly_deterministic_execution_v1/engine.py")
PRICES = Path("outputs/monthly_range_inputs_rebuild_v2/v0_original/PRICES.npz")
DAY = "2025-05-30"
PATHS = (("same_close_zero", "close", 0.0), ("next_open_zero", "open", 0.0),
         ("next_open_cost", "open", 0.0005))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(name, body):
    with (OUT / name).open("x") as file:
        json.dump(body, file, indent=2, allow_nan=False)
        file.write("\n")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bindings():
    old = read(PREVIOUS/"PLAN.json")
    prepared = read(PREVIOUS/"prepared/COMPLETION.json")
    previous = read(PREVIOUS/"COMPLETION.json")
    assert previous["status"] == "NOT_ADOPTED"
    for name, digest in previous["evidence"].items():
        assert sha(PREVIOUS/name) == digest
    for name in ("ORDERS.json","META.json"):
        assert sha(PREVIOUS/"prepared"/name) == prepared["files"][name]
    assert sha(PLTR) == old["code"][str(PLTR)]
    assert sha(RANKS) == old["code"][str(RANKS)]
    assert sha(CHOICES) == old["code"][str(CHOICES)]
    assert sha(PRICES) == old["context"]["input_sha256"][str(PRICES)]
    assert sha(ENGINE) == old["code"][str(ENGINE)]
    assert sha(AUDIT) == "88e1e2f1b22b4105e23374c5c5ba6ea6bae8541914bbd9ad55e7c85bdbd97374"
    files = [Path(__file__).resolve().relative_to(ROOT), PREVIOUS/"COMPLETION.json",
             PLTR, REPORT, REPORT_RECEIPT, SEC, SEC_RECEIPT, CALENDAR,
             OUT/"tmus1002-68.txt", OUT/"tmus1002-83.txt",
             OUT/"tmus1002-68.png", OUT/"tmus1002-83.png", AUDIT, ENGINE, PRICES]
    return {str(path): sha(path) for path in files}


def declare():
    save("PLAN.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "question": "Does adding the authenticated TMUS growth observation to the fixed PLTR revenue challenger improve the prior revenue variant?",
        "comparison": "Fixed 1001 revenue challenger baseline. Enable only the previously missing 2025-05-30 TMUS/PLTR comparison. SAP lacks an independently admitted same-report pair and is not scored. Trade only the original third for higher dated growth, keeping other holdings and all other orders fixed.",
        "source": "Use exact as-reported nominal revenue from adjacent columns in each FY2024 10-K. For TMUS retain 2024 Ka’ena as reported after audit note confirms nonmaterial to current and pro forma prior consolidated income statement. No claimed constant perimeter normalization.",
        "clock": "Same second-session post-filing and latest annual filing replacement logic as 1001, with 400 day maximum age.",
        "validation": "Freeze orders first, five chronological prefixes, exact prior path values up to first changed trade, independent full and split metrics and same-close affected-month wealth identity. The first88 gate requires strict improvement over both incumbent and prior variant. Later outcomes diagnostic only.",
        "paths": PATHS,
        "source_url": "https://www.sec.gov/Archives/edgar/data/1283699/000128369925000012/tmus-20241231.htm",
        "inputs": bindings(),
    })


def financials():
    assert sha(REPORT)==read(REPORT_RECEIPT)["sha256"]
    assert sha(SEC)==read(SEC_RECEIPT)["sha256"]
    document = read(SEC)
    assert document["cik"]=="0001283699" and "TMUS" in document["tickers"]
    recent = document["filings"]["recent"]
    dates = {}
    for accession, year in (("0001283699-25-000012",2024),("0001283699-26-000010",2025)):
        i=recent["accessionNumber"].index(accession)
        assert recent["form"][i]=="10-K" and recent["reportDate"][i]==f"{year}-12-31"
        dates[year]=recent["filingDate"][i]
    assert dates == {2024:"2025-01-31",2025:"2026-02-11"}
    statement=(OUT/"tmus1002-68.txt").read_text()
    assert "Consolidated Statements of Comprehensive Income" in statement
    assert re.search(r"in millions[^\n]+2024 2023 2022",statement)
    numbers=re.search(r"^Total revenues ([\d,]+) ([\d,]+) ([\d,]+)$",statement,re.M)
    assert numbers
    current,prior,_=(int(value.replace(",","")) for value in numbers.groups())
    assert (current,prior)==(81400,78558)
    note=" ".join((OUT/"tmus1002-83.txt").read_text().split())
    assert "The financial results of Ka’ena" in note
    assert "were not material to our Consolidated Statements of Comprehensive Income, nor were they material to our prior period consolidated results on a pro forma basis" in note
    sessions=read(CALENDAR)["sessions"]
    usable=[day for day in sessions if day>dates[2024]][1]
    assert usable=="2025-02-04"
    tmus=dict(symbol="TMUS",accession="0001283699-25-000012",sales=[current,prior],
              currency="USD",scale=1000000,filed=dates[2024],usable=usable,block_from=dates[2025],
              pages={"report":[55,70],"pdf":[68,83]},acquisition_materiality="Issuer-disclosed nonmaterial to both statement comparisons")
    pltr=read(PLTR)
    for values in (tmus,pltr):
        assert values["usable"]<=DAY<values["block_from"]
        assert 0 < (date.fromisoformat(DAY)-date.fromisoformat(values["filed"])).days <= 400
        assert min(values["sales"])>0
    return tmus,pltr


def orders_for(original, choices, ranks, meta, values):
    new=deepcopy(original)
    for i,row in enumerate(choices):
        assert row["start"]==original[i]["date"]==meta["dates"][i]
        if row["start"]!=DAY:
            continue
        assert row["removed"]=="TMUS" and "PLTR" in row["substitutes"]
        assert row["original"]==original[i]["symbols"]
        if values["PLTR"]>values["TMUS"]:
            slot=new[i]["symbols"].index("TMUS")
            new[i]["symbols"][slot]="PLTR"
            new[i]["scores"][slot]=ranks[i][meta["symbols"][i].index("PLTR")]
    return new


def prepare():
    plan=OUT/"PLAN.json"
    assert read(plan)["inputs"]==bindings()
    values={r["symbol"]:r for r in financials()}
    growth={symbol:row["sales"][0]/row["sales"][1]-1 for symbol,row in values.items()}
    meta=read(PREVIOUS/"prepared/META.json")
    old=read(PREVIOUS/"prepared/ORDERS.json")["revenue_growth"]
    choices=read(CHOICES)
    ranks=read(RANKS)["zero_aux_control"]
    bounded_scores={symbol:.025*(v["sales"][0]-v["sales"][1])/sum(v["sales"]) for symbol,v in values.items()}
    new=orders_for(old,choices,ranks,meta,bounded_scores)
    for n in (0,1,53,88,122):
        assert orders_for(old[:n],choices[:n],ranks[:n],{k:v[:n] for k,v in meta.items() if isinstance(v,list)},bounded_scores)==new[:n]
    assert len(new)==len(old)==122 and new[:88]==old[:88]
    changes=[{"date":x["date"],"before":x["symbols"],"after":y["symbols"]} for x,y in zip(old,new) if x!=y]
    assert len(changes)<=1
    save("SOURCE_REVIEW.json", {"tmus":values["TMUS"],"annual_growth":growth,"plan_sha256":sha(plan)})
    save("ORDERS.json", new)
    save("PREPARED.json", {"changes":changes,"first88_match":True,"orders_sha256":sha(OUT/"ORDERS.json"),"plan_sha256":sha(plan)})
    print(json.dumps({"annual_growth":growth,"changes":changes}))


def check_stats(values, metrics):
    daily=[b/a-1 for a,b in zip(values,values[1:])]
    cumulative=values[-1]/values[0]
    peak=values[0]
    drawdown=0.0
    for value in values:
        peak=max(peak,value)
        drawdown=min(drawdown,value/peak-1)
    expected={"cagr":cumulative**(1/metrics["years"])-1,
              "sharpe":statistics.mean(daily)/statistics.stdev(daily)*math.sqrt(252),
              "max_drawdown":drawdown}
    for name,value in expected.items():
        assert math.isclose(metrics[name],value,rel_tol=1e-12,abs_tol=1e-12),name


def replay():
    plan=OUT/"PLAN.json"
    assert read(plan)["inputs"]==bindings()
    prepared=read(OUT/"PREPARED.json")
    assert prepared["plan_sha256"]==sha(plan) and prepared["orders_sha256"]==sha(OUT/"ORDERS.json")
    assert len(prepared["changes"])==1
    new=read(OUT/"ORDERS.json")
    meta=read(PREVIOUS/"prepared/META.json")
    audit=load("tmus1002_audit",AUDIT)
    runner=audit.frozen_runner()
    original_plan=runner.read(audit.SOURCE+"/PLAN.json")
    close,opening=runner.Services().prices(original_plan,meta,False)
    api=runner.outcomes()._LEGACY.replay
    engine=load("tmus1002_engine",ENGINE).install(api.engine())
    inputs=read(PREVIOUS/"full/COMPLETION.json")
    results={}
    for name,timing,fee in PATHS:
        file=PREVIOUS/"full"/f"revenue_growth_{name}.json"
        assert sha(file)==inputs["files"][file.name]
        old=read(file)
        row,equity,trades,holds,positions=api.run_path(
            engine,close.copy(),opening.copy(),deepcopy(new),deepcopy(meta),timing,fee
        )
        slices=api.split_stats(engine,equity,meta)
        daily=[dict(date=str(d.date()),equity=float(v)) for d,v in equity.items()]
        assert [v for v in daily if v["date"]<DAY]==[v for v in old["DAILY"] if v["date"]<DAY]
        check_stats(equity.tolist(),row["metrics"])
        for label,metrics in slices.items():
            check_stats(equity.loc[metrics["start"]:metrics["end"]].tolist(),metrics)
        assert slices["first88"]["cagr"]==old["PATH"]["slices"]["first88"]["cagr"]
        result={"metrics":row["metrics"],"slices":slices,"prior_metrics":old["PATH"]["metrics"],
                "prior_slices":old["PATH"]["slices"]}
        if timing=="close":
            start,end=DAY,"2025-06-30"
            baseline={item["date"]:item["equity"] for item in old["DAILY"]}
            old_factor=baseline[end]/baseline[start]
            new_factor=float(equity.loc[end]/equity.loc[start])
            relative=new_factor/old_factor
            assert math.isclose(relative,equity.iloc[-1]/old["DAILY"][-1]["equity"],rel_tol=1e-12)
            result["affected_month"]={"start":start,"end":end,"prior_return":old_factor-1,
                                      "new_return":new_factor-1,"relative_terminal_wealth":relative-1}
        results[name]=result
        save(name+".json",dict(result=result,daily=daily,trades=trades,holdings=holds,positions=positions))
    summary={"status":"NOT_ADOPTED","training_guard_passed":False,
             "independently_verified_paths":3,"frozen_observers_modified":False,
             "plan_sha256":sha(plan),"prepared_sha256":sha(OUT/"PREPARED.json"),
             "results":results}
    save("RESULTS.json",summary)
    print(json.dumps({name:{"new":r["metrics"]["cagr"],"prior":r["prior_metrics"]["cagr"],
                           "affected_month":r.get("affected_month")} for name,r in results.items()}))


if __name__=="__main__":
    {"declare":declare,"prepare":prepare,"replay":replay}[sys.argv[1]]()
