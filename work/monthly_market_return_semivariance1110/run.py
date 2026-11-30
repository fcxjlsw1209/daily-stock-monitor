"""Test directional variance in the same 63-session window that has a negative market return."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path("work/monthly_tmus_revenue1002").resolve()))
from run import AUDIT, ENGINE, PATHS, check_stats, load, read, sha

OUT=Path("outputs/monthly_market_return_semivariance1110")
RAW=Path("outputs/monthly_third_momentum978/execution")
ARMS=("lower_overlap_reference", "falling_market_downside", "falling_market_upside")
PARENT=Path("outputs/monthly_overlap_consensus1073")
PARENT_CODE=Path("work/monthly_overlap_consensus1073/run.py")
V0=Path("outputs/monthly_range_inputs_rebuild_v2/v0_original")


def save(name, data):
    with (OUT/name).open("x") as file:
        json.dump(data,file,indent=2,allow_nan=False)
        file.write("\n")


def bindings():
    parent=load("marketreturnsemivariance1110_parent_pins",PARENT_CODE.resolve())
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
    return {str(file):sha(file) for file in files}


def register():
    save("PLAN.json",{
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "hypothesis":"Direction of variance may be informative specifically when the observed stock-risk window coincides with a negative market return. Compare downside emphasis against its exact upside mirror.",
        "formation":"Keep exact 1073 reference. Apply the existing 1031 directional variance formula only if the active reference core is risk-adjusted and the SPY adjusted close-to-close return over the same 63 sessions used for stock volatility is strictly negative. This uses sign, without a calibrated drawdown threshold. 1109 found no months of earlier transfer support for the fixed 1108 peak drawdown gate. Use t-294 to t-42 long returns and the same trailing 63 daily simple returns as the active core. Center each stock's 63 returns at its own sample mean. Partition sample variance into squared negative and positive centered deviations. Use 1.5 times negative plus 0.5 times positive contribution in the downside arm and reverse those coefficients in the upside control. Replace exactly half of the active rank contribution by this directional risk-adjusted rank on the same finite domain. Keep the first partial period, total core weights, other terms, and unsupported dates exact. No parameter fitting.",
        "allocation":"Preserve the long-momentum skip, three equal month-end holdings, eligible sets, existing selector, and fixed intramonth units.",
        "validation":"Verify exact reference orders, independent market-return and variance arithmetic, then shortened-prefix retests. Require better first88 CAGR and Sharpe versus original and reference across all execution paths and better early53 and recent35 same-close CAGR versus original. Report all full and later34 results.",
        "limitations":"Historical estimated pools, retrospective adjusted prices, previously used validation segment and no independent holdout.",
        "paths":PATHS,"pins":bindings(),
        "related_work":"1098 tested all blocks at 5%. Relative to the exact 1073 comparator it underperformed in 25 of 38 changed periods and lost 51.86% of comparator terminal equity. The equal-weight comparison here separates conditioning from a smaller score change.",
    })


def verify():
    assert read(OUT/"PLAN.json")["pins"]==bindings()


def build(study, base, meta, close, overlap):
    parent = load("marketreturnsemivariance1110_parent_rule", PARENT_CODE.resolve())
    calls = []

    def capture(*args):
        calls.append(args)
        return study.ep.select_boundary(*args)

    proxy = SimpleNamespace(ep=SimpleNamespace(select_boundary=capture), rp=study.rp)
    reference, facts = parent.build(proxy, base, meta, close, overlap)
    assert len(calls) == len(parent.ARMS)
    pre, eligible, symbols, effects, source, config = calls[parent.ARMS.index("lower_overlap")]
    alternatives = {arm: pre.copy() for arm in ARMS[1:]}
    daily_vol = close.pct_change(fill_method=None).rolling(63).std()
    market = close["SPY"]
    for i, fact in enumerate(facts):
        calm = bool(base["calm"][i])
        if i == 0 or (calm and not fact["used"]):
            continue
        t = close.index.get_loc(pd.Timestamp(meta["dates"][i]))
        market_prices = market.iloc[t-63:t+1].to_numpy()
        if len(market_prices) != 64 or not (np.isfinite(market_prices) & (market_prices > 0)).all():
            continue
        market_return = float(market_prices[-1]/market_prices[0] - 1)
        linked = math.prod(float(b/a) for a,b in zip(market_prices[:-1], market_prices[1:])) - 1
        assert math.isclose(market_return, linked, abs_tol=1e-12)
        if market_return >= 0:
            continue
        names = symbols[i]
        end = close.iloc[t-42].loc[names].to_numpy()
        start = close.iloc[t-294].loc[names].to_numpy()
        sigma = daily_vol.iloc[t].loc[names].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = end/start-1
            original = gain/sigma
        domain = np.isfinite(original)
        if calm:
            short_start = close.iloc[t-252].loc[names].to_numpy()
            domain = np.isfinite(end/short_start-1)
            assert np.isfinite(original[domain]).all()
        if not domain.any():
            continue
        prices = close.iloc[t-63:t+1].loc[:, names].to_numpy()[:, domain]
        assert np.isfinite(prices).all() and (prices > 0).all()
        variance = sigma[domain]**2
        returns = prices[1:] / prices[:-1] - 1
        centered = returns - returns.mean(axis=0)
        negative = (np.minimum(centered, 0)**2).sum(axis=0) / 62
        positive = (np.maximum(centered, 0)**2).sum(axis=0) / 62
        downside = 1.5 * negative + .5 * positive
        upside = .5 * negative + 1.5 * positive
        np.testing.assert_allclose(negative+positive, variance, rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose((downside+upside)/2, variance, rtol=1e-11, atol=1e-13)
        for out, more_negative in ((downside, True), (upside, False)):
            expected = [math.fsum(v*v*(1.5 if (v<0)==more_negative else .5) for v in column)/62
                        for column in centered.T]
            np.testing.assert_allclose(out, expected, rtol=1e-11, atol=1e-13)
        before = pd.Series(original[domain]).rank(pct=True).to_numpy() - .5
        if not calm:
            np.testing.assert_allclose(before * base["cw"][i, domain], base["core"][i, domain],
                                       atol=1e-12, rtol=0)
        for arm, adjusted in (("falling_market_downside", downside), ("falling_market_upside", upside)):
            assert (adjusted > 0).all()
            after = pd.Series(gain[domain] / np.sqrt(adjusted)).rank(pct=True).to_numpy() - .5
            shift = .5 * base["cw"][i, domain] * (after - before)
            assert math.isclose(math.fsum(after-before), 0, abs_tol=1e-13)
            alternatives[arm][i, domain] += shift
            fact[arm] = {"changed_rank_count": int(np.count_nonzero(shift))}
        fact["directional_variance"] = {
            "first_price_date": str(close.index[t-63].date()),
            "last_price_date": meta["dates"][i],
            "domain_size": int(domain.sum()),
            "market_return": market_return,
            "median_downside_share": float(np.median(negative / variance)),
        }
    result = {"lower_overlap_reference": reference["lower_overlap"]}
    for arm, alternative in alternatives.items():
        chosen, scores = study.ep.select_boundary(alternative, eligible.copy(), deepcopy(symbols),
                                                   effects.copy(), deepcopy(source), deepcopy(config))
        result[arm] = study.rp.make_orders(chosen, scores, deepcopy(meta))
    return result, facts


def prepare():
    verify()
    original=read(RAW/"prepared/ORDERS.json")["incumbent_local67"]
    meta=read(RAW/"prepared/META.json")
    audit=load("marketreturnsemivariance1110_prepare",AUDIT)
    runner=audit.frozen_runner()
    close,_=runner.Services().prices(runner.read(audit.SOURCE+"/PLAN.json"),meta,False)
    provider=runner.module("marketreturnsemivariance1110_provider",runner.PROVIDER)
    study=provider._backend()[0]
    kernel=runner.module("marketreturnsemivariance1110_cache",runner.KERNEL)
    arrays=runner.load_arrays(str(V0/"DATA.npz"))
    cache=kernel._cache(study,arrays,meta,122)
    runner.exact(cache["pre"],runner.load_arrays(str(V0/"PRE.npz"))["pre"],"Frozen PRE exact")
    runner.json_exact(runner.baseline_orders(study,cache,meta),original,"Frozen original orders")
    history=read(Path("outputs/monthly_aux_overlap_history1052/PREPARED.json"))["features"]
    orders,facts=build(study,cache,meta,close,history)
    previous=read(PARENT/"ORDERS.json")["lower_overlap"]
    assert orders["lower_overlap_reference"]==previous
    prefixes=(1,53,88,122)
    for n in prefixes:
        cut=deepcopy(meta)
        for key in ("dates","ends","symbols"):
            cut[key]=cut[key][:n]
        repl,trace=build(study,kernel._cache(study,arrays,meta,n),cut,close.loc[:meta["dates"][n-1]],history[:n])
        assert trace==facts[:n] and all(repl[arm]==orders[arm][:n] for arm in ARMS)
    for arm in ARMS:
        assert orders[arm][0]==original[0] and len(orders[arm])==122
        assert all(len(set(row["symbols"]))==3 for row in orders[arm])
    save("ORDERS.json",orders)
    save("PREPARED.json",dict(plan_sha256=sha(OUT/"PLAN.json"),orders_sha256=sha(OUT/"ORDERS.json"),
                             verified_prefixes=prefixes,features=facts))
    print(json.dumps({arm:sum(set(a["symbols"])!=set(b["symbols"]) for a,b in zip(original,group))
                      for arm,group in orders.items()}))


def replay(training):
    verify()
    prepared=read(OUT/"PREPARED.json")
    assert prepared["plan_sha256"]==sha(OUT/"PLAN.json") and prepared["orders_sha256"]==sha(OUT/"ORDERS.json")
    if not training:
        frozen=read(OUT/"TRAINING.json")
        assert frozen["prepared_sha256"]==sha(OUT/"PREPARED.json")
        assert all(sha(OUT/name)==digest for name,digest in frozen["files"].items())
    meta=read(RAW/"prepared/META.json")
    orders=read(OUT/"ORDERS.json")
    if training:
        for key in ("dates","ends","symbols"):
            meta[key]=meta[key][:88]
    audit=load("marketreturnsemivariance1110_audit",AUDIT)
    runner=audit.frozen_runner()
    close,opening=runner.Services().prices(runner.read(audit.SOURCE+"/PLAN.json"),meta,training)
    api=runner.outcomes()._LEGACY.replay
    engine=load("marketreturnsemivariance1110_engine",ENGINE).install(api.engine())
    results,files={arm:{} for arm in ARMS},{}
    n=len(meta["dates"])
    original=read(RAW/"prepared/ORDERS.json")["incumbent_local67"]
    for arm in ARMS:
        changes=[new for old,new in zip(original,orders[arm][:n]) if set(old["symbols"])!=set(new["symbols"])]
        first_change=changes[0]["date"] if changes else "9999-12-31"
        for name,timing,fee in PATHS:
            paths={ref:read(RAW/"full"/f"{ref}_{name}.json")
                   for ref in ("incumbent_local67","raw_momentum")}
            row,equity,trades,holdings,positions=api.run_path(engine,close.copy(),opening.copy(),
                       deepcopy(orders[arm][:n]),deepcopy(meta),timing,fee)
            daily=[dict(date=str(d.date()),equity=float(v)) for d,v in equity.items()]
            starts,ends=meta["dates"],meta["ends"]
            incumbent=paths["incumbent_local67"]
            baseline_prefix=[v for v in incumbent["DAILY"] if v["date"]<first_change and v["date"]<=ends[-1]]
            candidate_prefix=[v for v in daily if v["date"]<first_change]
            assert [v["date"] for v in candidate_prefix]==[v["date"] for v in baseline_prefix]
            assert all(math.isclose(a["equity"],b["equity"],rel_tol=1e-12)
                       for a,b in zip(candidate_prefix,baseline_prefix))
            if training:
                bounds={"early53":(starts[0],ends[52]),"recent35":(starts[53],ends[87]),
                        "first88":(starts[0],ends[87])}
                slices={k:engine.stats(equity.loc[a:b]/equity.loc[a]*100000) for k,(a,b) in bounds.items()}
            else:
                slices=api.split_stats(engine,equity,meta)
                for k in ("early53","recent35","first88"):
                    for metric in ("cagr","sharpe","max_drawdown"):
                        assert math.isclose(slices[k][metric],
                                            frozen["results"][arm][name]["slices"][k][metric],abs_tol=1e-12)
            if not training and arm=="lower_overlap_reference":
                archived=read(PARENT/f"lower_overlap_{name}.json")
                assert daily==archived["daily"] and row["metrics"]==archived["result"]["metrics"]
            check_stats(equity.tolist(),row["metrics"])
            for metrics in slices.values():
                check_stats(equity.loc[metrics["start"]:metrics["end"]].tolist(),metrics)
            refs={ref:p["PATH"]["slices"] for ref,p in paths.items()}
            passed=all(slices["first88"][k]>r["first88"][k] for k in ("cagr","sharpe") for r in (refs["incumbent_local67"],))
            if timing=="close":
                passed=passed and all(slices[k]["cagr"]>refs["incumbent_local67"][k]["cagr"]
                                      for k in ("early53","recent35"))
                old={v["date"]:v["equity"] for v in incumbent["DAILY"]}
                ratios=[float(equity.loc[x["end"]]/equity.loc[x["date"]])/(old[x["end"]]/old[x["date"]])
                        for x in changes]
                assert math.isclose(math.prod(ratios),equity.iloc[-1]/old[ends[-1]],rel_tol=1e-12)
            path=dict(metrics=row["metrics"],slices=slices,reference_slices=refs,
                      passed=passed,changed_months=len(changes),accounting=row["accounting"])
            filename=f"{'training_' if training else ''}{arm}_{name}.json"
            save(filename,dict(result=path,daily=daily,holdings=holdings,trades=trades,positions=positions))
            files[filename]=sha(OUT/filename)
            results[arm][name]=path
    confirms = {arm: all(
        results[arm][name]["slices"]["first88"][metric] >
        results["lower_overlap_reference"][name]["slices"]["first88"][metric]
        for name, _, _ in PATHS for metric in ("cagr", "sharpe")
    ) for arm in ARMS[1:]}
    passes = {arm: confirms[arm] and all(row["passed"] for row in results[arm].values())
              for arm in ARMS[1:]}
    save("TRAINING.json" if training else "RESULTS.json",dict(
        status="REVIEW_REQUIRED" if any(passes.values()) else "NOT_ADOPTED",
        guard=passes,improves_lower_overlap_reference=confirms,files=files,results=results,plan_sha256=sha(OUT/"PLAN.json"),
        prepared_sha256=sha(OUT/"PREPARED.json"),training_sha256=None if training else sha(OUT/"TRAINING.json")))
    print(json.dumps({arm:{name:{"cagr":r["metrics"]["cagr"],"first88":r["slices"]["first88"]["cagr"],
                                  "passed":r["passed"],"changes":r["changed_months"]}
                           for name,r in results[arm].items()} for arm in ARMS}))


if __name__=="__main__":
    {"register":register,"prepare":prepare,"training":lambda:replay(True),"full":lambda:replay(False)}[sys.argv[1]]()
