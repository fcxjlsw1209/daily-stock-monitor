"""Fixed extension of annual revenue evidence for three 2018 signals."""
from copy import deepcopy
from datetime import date, datetime, timezone
import json
import math
from pathlib import Path
import sys

from bs4 import BeautifulSoup

sys.path.insert(0, str(Path("work/monthly_tmus_revenue1002").resolve()))
from run import (AUDIT, CALENDAR, CHOICES, ENGINE, PATHS, PRICES, RANKS,
                 bindings as verify_previous, check_stats, load, read, sha)

OUT = Path("outputs/monthly_early_revenue1003")
PRIOR = Path("outputs/monthly_tmus_revenue1002")
OLD = Path("outputs/monthly_pltr_revenue1001/execution")
CVX = Path("outputs/monthly_cvx_coverage558/prepared")
COVERAGE = Path("outputs/monthly_revenue_boundary979/COVERAGE.json")
RUN1002 = Path("work/monthly_tmus_revenue1002/run.py")
DATES = ("2018-06-29", "2018-08-31", "2018-11-30")
SOURCES = {
    "BA": ("0000012927", "0000012927-18-000007", "0000012927-19-000010",
           "https://www.sec.gov/Archives/edgar/data/12927/000001292718000007/a201712dec3110k.htm",
           "fc97c541d51d78310f7982fe884f9d3d5baa59240e784e01ac58bc934cdaadd4"),
    "INTC": ("0000050863", "0000050863-18-000007", "0000050863-19-000007",
             "https://www.sec.gov/Archives/edgar/data/50863/000005086318000007/a12302017q4-10kdocument.htm",
             "02c1e23f63e95e82bdd46f77c96b28ffc83aaa601a870db57c94335169fd5797"),
}


def save(name, payload):
    with (OUT / name).open("x") as file:
        json.dump(payload, file, indent=2, allow_nan=False)
        file.write("\n")


def check_manifest(directory, manifest):
    for name, digest in manifest.items():
        assert sha(directory / name) == digest, name


def index_path(cik):
    return Path(f"outputs/dynamic_top100/registry_sec/filing_indexes/CIK{cik}-submissions-001.json")


def inputs():
    assert read(PRIOR/"PLAN.json")["inputs"] == verify_previous()
    prior_prep, prior_result = [read(PRIOR/file) for file in ("PREPARED.json", "RESULTS.json")]
    assert sha(PRIOR/"PLAN.json") == prior_prep["plan_sha256"] == prior_result["plan_sha256"]
    assert sha(PRIOR/"PREPARED.json") == prior_result["prepared_sha256"]
    assert sha(PRIOR/"ORDERS.json") == prior_prep["orders_sha256"]
    assert prior_result["status"] == "NOT_ADOPTED"
    for name, _, _ in PATHS:
        assert read(PRIOR/f"{name}.json")["result"] == prior_result["results"][name]
    for stage in ("training", "full"):
        receipt = read(OLD/stage/"COMPLETION.json")
        check_manifest(OLD/stage, {
            f"incumbent_local67_{name}.json":receipt["files"][f"incumbent_local67_{name}.json"]
            for name, _, _ in PATHS
        })
    receipt = read(CVX/"COMPLETION.json")
    check_manifest(CVX, {name: receipt["files"][name] for name in ("META.json", "DELTAS.json")})
    files = [Path(__file__).relative_to(Path.cwd()), RUN1002, CALENDAR, CHOICES, COVERAGE, RANKS,
             AUDIT, ENGINE, PRICES, OLD/"prepared/META.json", OLD/"training/COMPLETION.json",
             OLD/"full/COMPLETION.json", CVX/"META.json", CVX/"DELTAS.json", CVX/"COMPLETION.json"]
    files.extend(PRIOR/file for file in ["PLAN.json","PREPARED.json","RESULTS.json","ORDERS.json"]
                 + [f"{name}.json" for name, _, _ in PATHS])
    for ticker, (cik, _, _, _, digest) in SOURCES.items():
        index = index_path(cik)
        provenance = index.with_suffix(".provenance.json")
        assert sha(index) == read(provenance)["sha256"]
        files.extend((index, provenance))
        assert sha(OUT/f"sources/{ticker}.html") == digest
        assert (OUT/f"sources/{ticker}.status").read_text().strip() == "200"
        files.extend(OUT/f"sources/{ticker}.{suffix}" for suffix in ("html", "headers", "status"))
    return {str(path):sha(path) for path in files}


def declare():
    save("PLAN.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "question": "Does fixed 2017 revenue evidence improve the prior candidate in the first 88 periods?",
        "decision_dates": DATES,
        "selection": "Evaluate only BA and INTC additions within the 977 candidates, retaining the original first two, third-slot rule, underlying scores, prices and other orders. Use 1002 for the existing revenue arm. Recompute all available comparisons at the selected dates. A changed third slot must survive every audited accounting sensitivity. Skip on disagreement.",
        "admission": "Use same-report adjacent annual USD revenue; second subsequent exchange session after filing, next annual filing blocks use, age limited to 400 days. BA uses reported revenue and its own contemporaneous Topic 606 sensitivity; Aurora revenue is unavailable, so deducting any nonnegative acquisition revenue from current FY would only lower either growth figure. INTC compare as reported and also subtract disclosed ISecG from both years and current Mobileye revenue; sensitivities are limited bridges, not a full organic-growth reconciliation.",
        "paths": PATHS,
        "guard": "Freeze changes and evaluate first88 separately before a diagnostic full replay. Require strictly higher CAGR and Sharpe than both fixed comparators on all execution paths. Require same-close independent split returns, exported-ledger reconciliation and unchanged historical prefixes. No later-driven selection or automatic adoption.",
        "inputs": inputs(),
    })


def normalized(tag):
    return " ".join(" ".join(tag.stripped_strings).split())


def table_row(document, row_text, headers):
    for row in document.find_all("tr"):
        if normalized(row) != row_text:
            continue
        first_rows = {normalized(tr) for tr in row.find_parent("table").find_all("tr")[:9]}
        if set(headers) <= first_rows:
            return [int(token.lstrip("$").replace(",", "")) for token in row_text.split()
                    if token.lstrip("$").replace(",", "").isdigit()]
    raise ValueError(f"Missing statement row {row_text}")


def source(ticker):
    cik, accession, next_accession, url, _ = SOURCES[ticker]
    local = OUT/f"sources/{ticker}.html"
    doc = BeautifulSoup(local.read_bytes(), "html.parser")
    index = read(index_path(cik))
    assert set(index["form"][index["accessionNumber"].index(key)] for key in (accession,next_accession)) == {"10-K"}
    filings = {key:{field:index[field][index["accessionNumber"].index(key)]
                   for field in ("reportDate","filingDate","acceptanceDateTime","primaryDocument")}
               for key in (accession, next_accession)}
    original, following = filings[accession], filings[next_accession]
    assert url.endswith("/"+original["primaryDocument"])
    assert original["reportDate"].startswith("2017") and following["reportDate"].startswith("2018")
    calendar = read(CALENDAR)["sessions"]
    filed = original["filingDate"]
    usable = [day for day in calendar if day > filed][1]
    if ticker == "BA":
        headline = table_row(doc, "Total revenues 93,392 94,571 96,114", (
            "(Dollars in millions, except per share data)", "Years ended December 31, 2017 2016 2015"))
        restatement = table_row(doc, "Total revenues $93,392 $94,005 $94,571 $93,496", (
            "Reported Restated Reported Restated", "Years ended December 31, 2017 2017 2016 2016"))
        pairs = {"reported":headline[:2], "topic606":[restatement[1],restatement[3]]}
        assert "Topic 606" in normalized(doc)
    else:
        headers = ("Years Ended (In Millions) Dec 30, 2017 Dec 31, 2016 Dec 26, 2015",)
        headline = table_row(doc, "Total revenue $ 62,761 $ 59,387 $ 55,355", headers)
        security = table_row(doc, "ISecG divested business 534 2,161 1,985", headers)
        assert "2017 revenue includes $210 million from our Mobileye business" in normalized(doc)
        pairs = {"reported":headline[:2], "exclude_security":[headline[0]-security[0],headline[1]-security[1]],
                 "exclude_security_and_mobileye":[headline[0]-security[0]-210,headline[1]-security[1]]}
    return dict(url=url, accession=accession, filings=filings, filed=filed, usable=usable,
                block_from=following["filingDate"], currency="USD", scale=1000000, revenue_pairs=pairs,
                retrieved_utc=datetime.fromtimestamp(local.stat().st_mtime, timezone.utc).isoformat(),
                sha256=sha(local), bytes=local.stat().st_size)


def score(current, prior):
    assert current > 0 and prior > 0
    return .025*(current-prior)/(current+prior)


def order_extension(prior, meta, legacy_meta, legacy, choices, coverage, scores, evidence):
    orders, trace = deepcopy(prior), []
    for i, old in enumerate(prior):
        day = old["date"]
        choice, covered = choices[i], coverage[i]
        assert day == meta["dates"][i] == legacy_meta["dates"][i] == choice["start"] == covered["date"]
        if day not in DATES:
            continue
        symbols = [choice["removed"], *choice["substitutes"]]
        older = covered["available_substitutes"] + ([choice["removed"]] if covered["original_third_covered"] else [])
        values = {ticker: {"legacy":legacy[i][legacy_meta["symbols"][i].index(ticker)]} for ticker in older}
        for ticker in set(symbols) & evidence.keys():
            entry = evidence[ticker]
            assert entry["usable"] <= day < entry["block_from"]
            assert 0 < (date.fromisoformat(day)-date.fromisoformat(entry["filed"])).days <= 400
            values[ticker] = {label:score(*pair) for label,pair in entry["revenue_pairs"].items()}
        assert set(values) == set(symbols) and len(set(symbols)) == len(symbols)
        for label in ("reported","sensitivity"):
            if label=="reported":
                assert len({values[s].get("reported",values[s].get("legacy")) for s in symbols})==len(symbols)
            else:
                assert all(all(math.isfinite(value) for value in values[s].values()) for s in symbols)
        selected = max(symbols,key=lambda s:values[s].get("reported",values[s].get("legacy")))
        robust = min(values[selected].values()) > max(
            value for ticker in symbols if ticker!=selected for value in values[ticker].values())
        if robust:
            assert old["symbols"][:2] == choice["original"][:2] and selected not in old["symbols"][:2]
            if selected != old["symbols"][2]:
                orders[i]["symbols"][2] = selected
                orders[i]["scores"][2] = scores[i][meta["symbols"][i].index(selected)]
        trace.append(dict(date=day, end=choice["end"], selected=selected, robust=robust,
                          before=old["symbols"], after=orders[i]["symbols"],
                          growth={s:{label:2*v/(.025-v) for label,v in values[s].items()} for s in symbols}))
    return orders, trace


def check_plan():
    assert read(OUT/"PLAN.json")["inputs"] == inputs()


def prepare():
    check_plan()
    meta, legacy_meta = read(OLD/"prepared/META.json"), read(CVX/"META.json")
    evidence = {ticker:source(ticker) for ticker in SOURCES}
    # Preserve collection mtime from the downloaded files in the archived copies.
    prior = read(PRIOR/"ORDERS.json")
    args = (read(CVX/"DELTAS.json")["cvx_expanded"], read(CHOICES),
            read(COVERAGE)["rows"], read(RANKS)["zero_aux_control"])
    orders, trace = order_extension(prior, meta, legacy_meta, *args, evidence)
    for n in (0,1,22,25,53,88,122):
        assert order_extension(prior[:n],meta,legacy_meta,*args,evidence)[0] == orders[:n]
    assert [r["date"] for r in trace] == list(DATES)
    assert len(orders)==122 and all(len(set(o["symbols"]))==3 for o in orders)
    save("SOURCE_REVIEW.json", evidence)
    save("ORDERS.json", orders)
    save("PREPARED.json", {"trace":trace,"orders_sha256":sha(OUT/"ORDERS.json"),
                         "sources_sha256":sha(OUT/"SOURCE_REVIEW.json"),"plan_sha256":sha(OUT/"PLAN.json")})
    print(json.dumps(trace))


def replay(training):
    check_plan()
    prepared = read(OUT/"PREPARED.json")
    for name, key in (("PLAN","plan"),("ORDERS","orders"),("SOURCE_REVIEW","sources")):
        assert sha(OUT/f"{name}.json") == prepared[f"{key}_sha256"]
    if not training:
        receipt = read(OUT/"TRAINING.json")
        assert receipt["prepared_sha256"] == sha(OUT/"PREPARED.json")
        check_manifest(OUT, receipt["files"])
    changes = [row for row in prepared["trace"] if row["before"]!=row["after"]]
    assert changes
    new = read(OUT/"ORDERS.json")
    meta = read(OLD/"prepared/META.json")
    if training:
        new = new[:88]
        for key in ("dates","ends","symbols"):
            meta[key] = meta[key][:88]
    audit = load("early1003_audit",AUDIT)
    runner = audit.frozen_runner()
    plan = runner.read(audit.SOURCE+"/PLAN.json")
    close, opening = runner.Services().prices(plan,meta,training)
    api = runner.outcomes()._LEGACY.replay
    engine = load("early1003_engine",ENGINE).install(api.engine())
    results, files = {}, {}
    for name, timing, fee in PATHS:
        prior = read(PRIOR/f"{name}.json")
        incumbent = read(OLD/"full"/f"incumbent_local67_{name}.json")["PATH"]
        row, equity, trades, holdings, positions = api.run_path(
            engine,close.copy(),opening.copy(),deepcopy(new),deepcopy(meta),timing,fee)
        check_stats(equity.tolist(), row["metrics"])
        dates, ends = meta["dates"], meta["ends"]
        slices = {"first88":engine.stats(equity.loc[dates[0]:ends[87]]),
                  "early53":engine.stats(equity.loc[dates[0]:ends[52]]/equity.loc[dates[0]]*100000.),
                  "recent35":engine.stats(equity.loc[dates[53]:ends[87]]/equity.loc[dates[53]]*100000.)}
        if not training:
            slices.update(api.split_stats(engine,equity,meta))
            for key in ("cagr","sharpe","max_drawdown"):
                assert math.isclose(slices["first88"][key],receipt["results"][name]["slices"]["first88"][key],abs_tol=1e-12)
        for metrics in slices.values():
            check_stats(equity.loc[metrics["start"]:metrics["end"]].tolist(),metrics)
        daily = [dict(date=str(d.date()),equity=float(v)) for d,v in equity.items()]
        first_changed = changes[0]["date"]
        assert [v for v in daily if v["date"]<first_changed] == [v for v in prior["daily"] if v["date"]<first_changed]
        first88 = slices["first88"]
        controls = {"incumbent":incumbent["slices"]["first88"],"prior":prior["result"]["slices"]["first88"]}
        passed = all(first88[k]>ref[k] for k in ("cagr","sharpe") for ref in controls.values())
        result = dict(metrics=row["metrics"],slices=slices,accounting=row["accounting"],first88_comparators=controls,
                      first88_passed=passed, prior_metrics=prior["result"]["metrics"], incumbent_metrics=incumbent["metrics"])
        if timing=="close":
            original = {entry["date"]:entry["equity"] for entry in prior["daily"]}
            attribution = []
            for change in changes:
                start, end = change["date"],change["end"]
                old_factor = original[end]/original[start]
                new_factor = float(equity.loc[end]/equity.loc[start])
                attribution.append(dict(start=start,end=end,prior_return=old_factor-1,new_return=new_factor-1,
                                        relative_wealth_factor=new_factor/old_factor))
            assert math.isclose(math.prod(a["relative_wealth_factor"] for a in attribution),
                                equity.iloc[-1]/original[ends[-1]],rel_tol=1e-12)
            result["affected_months"] = attribution
        results[name] = result
        filename = ("training_" if training else "")+name+".json"
        save(filename,dict(result=result,daily=daily,trades=trades,holdings=holdings,positions=positions))
        files[filename] = sha(OUT/filename)
    passed = all(path["first88_passed"] for path in results.values())
    save("TRAINING.json" if training else "RESULTS.json",dict(
        status=("TRAINING_PASS" if passed else "TRAINING_FAIL") if training else
            ("DIAGNOSTIC_ONLY" if passed else "NOT_ADOPTED"),
        first88_guard_passed=passed, diagnostic_full_only=not training,
        plan_sha256=sha(OUT/"PLAN.json"),prepared_sha256=sha(OUT/"PREPARED.json"),
        training_sha256=None if training else sha(OUT/"TRAINING.json"), files=files,results=results))
    print(json.dumps({name:dict(cagr=r["metrics"]["cagr"],first88=r["slices"]["first88"]["cagr"],
                                first88_passed=r["first88_passed"],affected_months=r.get("affected_months"))
                      for name,r in results.items()}))


if __name__ == "__main__":
    {"declare":declare,"prepare":prepare,"training":lambda:replay(True),"full":lambda:replay(False)}[sys.argv[1]]()
