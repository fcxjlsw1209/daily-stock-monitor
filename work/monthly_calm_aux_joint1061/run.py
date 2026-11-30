"""Test fixed joint contribution of regime and auxiliary scoring rules."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path("work/monthly_tmus_revenue1002").resolve()))
from run import AUDIT, CHOICES, ENGINE, PATHS, PRICES, RANKS, check_stats, load, read, sha

OUT=Path("outputs/monthly_calm_aux_joint1061")
RAW=Path("outputs/monthly_third_momentum978/execution")
SCORE_DIR=RANKS.parent
AUDIT1003=Path("work/monthly_early_revenue1003/run.py")
ARMS=("regime_only","auxiliary_only","joint")
V0=Path("outputs/monthly_range_inputs_rebuild_v2/v0_original")
ANCHOR=Path("outputs/monthly_reference_price976/execution/PLAN.json")


def save(name, data):
    with (OUT/name).open("x") as file:
        json.dump(data,file,indent=2,allow_nan=False)
        file.write("\n")


def bindings():
    source=load("joint1061_predecessor",AUDIT1003.resolve())
    source.check_plan()
    predecessor=Path("outputs/monthly_calm_combined1060")
    verdict=read(predecessor/"RESULTS.json")
    assert verdict["status"]=="NOT_ADOPTED"
    assert sha(predecessor/"PLAN.json")==verdict["plan_sha256"]
    assert sha(predecessor/"PREPARED.json")==verdict["prepared_sha256"]
    prior_code=Path("work/monthly_calm_combined1060/run.py")
    files=[Path(__file__).resolve().relative_to(Path.cwd()),AUDIT1003,source.OUT/"PLAN.json",
           AUDIT,ENGINE,PRICES,CHOICES,prior_code,predecessor/"PLAN.json",predecessor/"RESULTS.json",Path("outputs/monthly_headroom977/RESULT.json")]
    assert read(files[-1])["choices_sha256"]==sha(CHOICES)
    for directory,names in (
        (SCORE_DIR,("SCORES.json","META.json")),
        (RAW/"prepared",("ORDERS.json","META.json")),
        (RAW/"full",tuple(f"{arm}_{name}.json" for name,_,_ in PATHS
                         for arm in ("raw_momentum","incumbent_local67"))),
    ):
        receipt=directory/"COMPLETION.json"
        ledger=read(receipt)["files"]
        for name in names:
            file=directory/name
            assert sha(file)==ledger[name]
            files.append(file)
        files.append(receipt)
    assert sha(RAW/"prepared/META.json")==sha(SCORE_DIR/"META.json")
    registered=read(ANCHOR)["context"]["input_sha256"]
    for name in ("DATA.npz","PRE.npz"):
        artifact=V0/name
        assert sha(artifact)==registered[str(artifact)]
        files.append(artifact)
    other=Path("outputs/monthly_aux_amplification1043")
    other_result=read(other/"RESULTS.json")
    for folder,summary in ((predecessor,verdict),(other,other_result)):
        assert sha(folder/"PLAN.json")==summary["plan_sha256"]
        assert sha(folder/"PREPARED.json")==summary["prepared_sha256"]
        assert sha(folder/"ORDERS.json")==read(folder/"PREPARED.json")["orders_sha256"]
        files.extend(folder/file for file in ("PLAN.json","PREPARED.json","ORDERS.json","RESULTS.json"))
    files.append(ANCHOR)
    files=list(dict.fromkeys(files))
    files.remove(Path("outputs/monthly_headroom977/RESULT.json"))
    files.append(Path("outputs/monthly_headroom977/RESULT.json"))
    return {str(p):sha(p) for p in files}


def register():
    save("PLAN.json",{
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "hypothesis":"Two preexisting marginal rules improve aggregate historical performance but concentrate their benefits early. Test whether their fixed score effects complement or interfere with each other when applied together.",
        "formation":"Use the unchanged 1060 intersection of original 10 percent absolute and lagged 252-session lower-quartile SPY volatility rules for core rank only. Independently use the exact original 1043 selective rule adding one half of net adjustment to eligible names where it conflicts with baseline auxiliary score. Both deltas use pre-perturbation incumbent inputs and no updated ranks or labels.",
        "arms":"Regime-only and auxiliary-only are exact controls verified against their full preexisting frozen orders. Joint adds both deltas before the existing selector. No relative weight, ordering or interaction search.",
        "allocation":"Keep original core weights, original eligibility, first partial position, unchanged selectors, three equal monthly holdings and fixed intramonth units.",
        "validation":"Rebuild exact original and both single-rule orders, verify arithmetic and truncate price prefixes. For broad segment support joint requires both first88 CAGR and Sharpe above all referenced controls on all paths and early53/recent35 same-close CAGR strictly above the original. Archive all three paths and timings, with no deployment.",
        "related_work":"1060 and 1043 are selected here because their fixed mechanisms act on different terms. Their prior results are known; this is a single declared factorial follow-up on reused data, not an independent out-of-sample replication.",
        "limitations":"Frozen historical proxy pool and retrospective adjusted prices. Historical segments reused in prior research.",
        "paths":PATHS,"pins":bindings(),
    })


def verify():
    assert read(OUT/"PLAN.json")["pins"]==bindings()


def ranks(values):
    return pd.Series(values).rank(pct=True).fillna(.5).to_numpy()-.5


def build(study,base,meta,close):
    delta={arm:np.zeros_like(base["core"]) for arm in ARMS}
    facts=[]
    risk=close.pct_change(fill_method=None).rolling(63).std()
    for i,day in enumerate(meta["dates"]):
        fact=dict(date=day,used=False)
        facts.append(fact)
        if i==0:
            continue
        aux=base["base"][i]-base["core"][i]
        net=base["pre"][i]-base["base"][i]
        conflict=base["good"][i]&(((aux<0)&(net>0))|((aux>0)&(net<0)))
        delta["auxiliary_only"][i,conflict]=.5*net[conflict]
        fact["auxiliary_conflicts"]=int(conflict.sum())
        symbols=meta["symbols"][i]
        t=close.index.get_loc(pd.Timestamp(day))
        assert t>=296
        calm=bool(base["calm"][i])
        start=t-(252 if calm else 294)
        end=close.iloc[t-42].loc[symbols].to_numpy()
        initial=close.iloc[start].loc[symbols].to_numpy()
        scales=np.ones(len(symbols)) if calm else risk.iloc[t].loc[symbols].to_numpy()
        with np.errstate(invalid="ignore",divide="ignore"):
            raw=(end/initial-1)/scales
        finite=np.isfinite(raw)
        original_rank=ranks(np.where(finite,raw,np.nan))
        np.testing.assert_allclose(original_rank*base["cw"][i],base["core"][i],rtol=0,atol=1e-12)
        spy_vol=float(risk.iloc[t]["SPY"]*math.sqrt(252))
        assert math.isfinite(spy_vol) and calm==(spy_vol<.10)
        annual_scale=math.sqrt(252)
        history=risk.iloc[max(0,t-252):t]["SPY"].to_numpy()*annual_scale
        fact.update(spy_vol=spy_vol,calm=calm,formation_end=str(close.index[t-42].date()))
        if len(history)!=252 or not np.isfinite(history).all():
            fact["reason"]="insufficient_volatility_history"
            continue
        threshold=float(np.quantile(history,.25))
        relative=spy_vol<threshold
        regime=calm and relative
        fact.update(active=regime,relative=relative,threshold=threshold,
                    history_last=str(close.index[t-1].date()))
        if regime==calm:
            continue
        alternate_start=t-(294 if calm else 252)
        alternate_scales=risk.iloc[t].loc[symbols].to_numpy() if calm else np.ones(len(symbols))
        px=close.iloc[alternate_start].loc[symbols].to_numpy()
        good=np.isfinite(px[finite]) & (px[finite]>0) & np.isfinite(alternate_scales[finite]) & (alternate_scales[finite]>0)
        fact["unsupported"]=int((~good).sum())
        if not len(good) or not good.all():
            continue
        alternate=np.full(len(symbols),np.nan)
        alternate[finite]=(end[finite]/px[finite]-1)/alternate_scales[finite]
        assert np.array_equal(np.isfinite(alternate),finite)
        alt_rank=ranks(alternate)
        delta["regime_only"][i,finite]=base["cw"][i,finite]*(alt_rank[finite]-original_rank[finite])
        np.testing.assert_allclose(base["core"][i,finite]+delta["regime_only"][i,finite],
                                   base["cw"][i,finite]*alt_rank[finite],rtol=0,atol=1e-12)
        fact.update(used=True,original_finite_count=int(finite.sum()))
    delta["joint"]=delta["regime_only"]+delta["auxiliary_only"]
    source=dict(baseline=base["base"].copy(),core=base["core"].copy(),core_weight=base["cw"].copy(),
                eligible=base["good"].copy(),state_calm10=base["calm"].copy(),state_weak_narrow=base["weak"].copy())
    result={}
    for arm in ARMS:
        chosen,score=study.ep.select_boundary(base["pre"].copy()+delta[arm],base["good"].copy(),
            deepcopy(meta["symbols"]),base["effects"].copy(),deepcopy(source),dict(budget=.05,ceiling=5,gap=.02))
        result[arm]=study.rp.make_orders(chosen,score,deepcopy(meta))
    return result,facts


def prepare():
    verify()
    original=read(RAW/"prepared/ORDERS.json")["incumbent_local67"]
    meta=read(RAW/"prepared/META.json")
    audit=load("joint1061_prepare",AUDIT)
    runner=audit.frozen_runner()
    close,_=runner.Services().prices(runner.read(audit.SOURCE+"/PLAN.json"),meta,False)
    provider=runner.module("joint1061_provider",runner.PROVIDER)
    study=provider._backend()[0]
    kernel=runner.module("joint1061_cache",runner.KERNEL)
    arrays=runner.load_arrays(str(V0/"DATA.npz"))
    cache=kernel._cache(study,arrays,meta,122)
    runner.exact(cache["pre"],runner.load_arrays(str(V0/"PRE.npz"))["pre"],"Frozen PRE exact")
    runner.json_exact(runner.baseline_orders(study,cache,meta),original,"Frozen original orders")
    orders,facts=build(study,cache,meta,close)
    prior_regime=read(Path("outputs/monthly_calm_combined1060/ORDERS.json"))["intersection"]
    prior_aux=read(Path("outputs/monthly_aux_amplification1043/ORDERS.json"))["selective"]
    assert orders["regime_only"]==prior_regime
    assert orders["auxiliary_only"]==prior_aux
    prefixes=(1,53,88,122)
    for n in prefixes:
        cut=deepcopy(meta)
        for key in ("dates","ends","symbols"):
            cut[key]=cut[key][:n]
        repl,trace=build(study,kernel._cache(study,arrays,meta,n),cut,close.loc[:meta["dates"][n-1]])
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
    audit=load("joint1061_audit",AUDIT)
    runner=audit.frozen_runner()
    close,opening=runner.Services().prices(runner.read(audit.SOURCE+"/PLAN.json"),meta,training)
    api=runner.outcomes()._LEGACY.replay
    engine=load("joint1061_engine",ENGINE).install(api.engine())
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
    passes={arm:all(r["passed"] for r in results[arm].values()) for arm in ARMS}
    joint_improves=all(results["joint"][name]["slices"]["first88"][metric]>
                       results[control][name]["slices"]["first88"][metric]
                       for control in ("regime_only","auxiliary_only")
                       for name,_,_ in PATHS for metric in ("cagr","sharpe"))
    passes["joint"]=passes["joint"] and joint_improves
    save("TRAINING.json" if training else "RESULTS.json",dict(
        status="REVIEW_REQUIRED" if any(passes.values()) else "NOT_ADOPTED",
        guard=passes,joint_improves=joint_improves,files=files,results=results,plan_sha256=sha(OUT/"PLAN.json"),
        prepared_sha256=sha(OUT/"PREPARED.json"),training_sha256=None if training else sha(OUT/"TRAINING.json")))
    print(json.dumps({arm:{name:{"cagr":r["metrics"]["cagr"],"first88":r["slices"]["first88"]["cagr"],
                                  "passed":r["passed"],"changes":r["changed_months"]}
                           for name,r in results[arm].items()} for arm in ARMS}))


if __name__=="__main__":
    {"register":register,"prepare":prepare,"training":lambda:replay(True),"full":lambda:replay(False)}[sys.argv[1]]()
