"""Test consensus for reducing baseline auxiliary overlap."""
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

OUT=Path("outputs/monthly_overlap_consensus1073")
RAW=Path("outputs/monthly_third_momentum978/execution")
SCORE_DIR=RANKS.parent
AUDIT1003=Path("work/monthly_early_revenue1003/run.py")
ARMS=("joint_reference","lower_overlap","mean_overlap")
V0=Path("outputs/monthly_range_inputs_rebuild_v2/v0_original")
ANCHOR=Path("outputs/monthly_reference_price976/execution/PLAN.json")


def save(name, data):
    with (OUT/name).open("x") as file:
        json.dump(data,file,indent=2,allow_nan=False)
        file.write("\n")


def bindings():
    source=load("overlap1073_predecessor",AUDIT1003.resolve())
    source.check_plan()
    predecessor=Path("outputs/monthly_calm_aux_joint1061")
    verdict=read(predecessor/"RESULTS.json")
    assert verdict["status"]=="NOT_ADOPTED"
    assert sha(predecessor/"PLAN.json")==verdict["plan_sha256"]
    assert sha(predecessor/"PREPARED.json")==verdict["prepared_sha256"]
    prior_code=Path("work/monthly_calm_aux_joint1061/run.py")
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
    overlap=Path("outputs/monthly_aux_overlap_history1052")
    old=read(overlap/"RESULTS.json")
    assert sha(overlap/"PLAN.json")==old["plan_sha256"]
    assert sha(overlap/"PREPARED.json")==old["prepared_sha256"]
    files.extend((ANCHOR,*(overlap/x for x in ("PLAN.json","PREPARED.json","RESULTS.json"))))
    files=list(dict.fromkeys(files))
    files.remove(Path("outputs/monthly_headroom977/RESULT.json"))
    files.append(Path("outputs/monthly_headroom977/RESULT.json"))
    return {str(p):sha(p) for p in files}


def register():
    save("PLAN.json",{
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "hypothesis":"Reducing baseline auxiliary overlap with momentum may be useful when both current and historical descriptions identify positive overlap. Apply two fixed strengths of adjustment only under positive consensus.",
        "formation":"Keep 1061 as unchanged joint reference, including both existing score deltas. Add overlap treatment using only untouched baseline auxiliary score and weighted core. Authenticate the already registered 1052 monthly eligible-only slope and median of 12 preceding complete monthly slopes. Read only dated entries through the current decision; replicate relevant slope arithmetic and prior-window cutoffs. No outcomes enter the two slope estimates.",
        "arms":"Require both slope estimates strictly positive and original current eligible support. Low estimate arm subtracts half of the smaller slope times centered original core from eligible pre-scores. Mean estimate uses half their arithmetic mean with the same mask. No adjustment when either lacks support or is nonpositive. Common center is current eligible core mean. All adjustments add independently from original inputs.",
        "allocation":"Preserve original core, all other regime inputs, original eligibility and selectors, initial partial month, three equal holdings, fixed intramonth amounts. No search over estimates, thresholds or calendar segments.",
        "validation":"Replicate joint orders exactly and verify adjusted inputs against pinned 1052 features. Verify original eligibility, neutral mean and physically truncated price prefixes. Both arms need better first88 CAGR and Sharpe compared with original and joint reference across all paths, and better early53/recent35 same-close CAGR over original. Always report the full and last34 paths.",
        "related_work":"1051 and 1052 estimates are separately fixed; this is a predeclared conditional follow-up on the same historical sample, with 1061 fixed reference.",
        "limitations":"Frozen historical proxy pool and retrospective adjusted prices. Historical segments reused in prior research.",
        "paths":PATHS,"pins":bindings(),
    })


def verify():
    assert read(OUT/"PLAN.json")["pins"]==bindings()


def ranks(values):
    return pd.Series(values).rank(pct=True).fillna(.5).to_numpy()-.5


def build(study,base,meta,close,overlap):
    assert len(overlap)==len(meta["dates"])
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
        for arm in ARMS:
            delta[arm][i,conflict]=.5*net[conflict]
        fact["auxiliary_conflicts"]=int(conflict.sum())
        event=overlap[i]
        assert event["date"]==day
        eligible=base["good"][i]
        if event["used"]:
            x=base["core"][i,eligible]
            y=aux[eligible]
            assert len(x)==event["eligible"]
            centered=x-math.fsum(x)/len(x)
            beta=math.fsum(centered*(y-math.fsum(y)/len(y)))/math.fsum(centered**2)
            assert math.isclose(beta,event["current_slope"],rel_tol=1e-13,abs_tol=1e-13)
            when=pd.Period(day,freq="M")
            past={pd.Period(row["date"],freq="M"):row.get("current_slope") for row in overlap[:i] if row.get("current_slope") is not None}
            prior=[past[when-j] for j in range(12,0,-1)]
            median=float(np.median(prior))
            assert median==event["prior_median"] and event["history_last"]==str(when-1)
            if min(beta,median)>0:
                estimates={"lower_overlap":min(beta,median),"mean_overlap":.5*(beta+median)}
                for arm,estimate in estimates.items():
                    shift=-.5*estimate*centered
                    assert math.isclose(math.fsum(shift),0,abs_tol=1e-13)
                    delta[arm][i,eligible]+=shift
                fact["overlap_estimates"]=estimates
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
        dual=calm and spy_vol<threshold
        fact.update(dual=dual,threshold=threshold,history_last=str(close.index[t-1].date()))
        if not calm or dual:
            continue
        longer=close.iloc[t-294].loc[symbols].to_numpy()
        sigma=risk.iloc[t].loc[symbols].to_numpy()
        ready=np.isfinite(longer[finite]) & (longer[finite]>0)
        ready &= np.isfinite(sigma[finite]) & (sigma[finite]>0)
        fact["unsupported"]=int((~ready).sum())
        if not len(ready) or not ready.all():
            continue
        gains=end[finite]/longer[finite]-1.
        alternate=np.full(len(symbols),np.nan)
        alternate[finite]=gains/sigma[finite]
        assert np.array_equal(np.isfinite(alternate),finite)
        rank_delta=base["cw"][i,finite]*(ranks(alternate)[finite]-original_rank[finite])
        shifts=dict.fromkeys(ARMS,1.)
        for arm,amount in shifts.items():
            delta[arm][i,finite]+=amount*rank_delta
        fact.update(used=True,changed_definitions=list(shifts),original_finite_count=int(finite.sum()),
                    long_start=str(close.index[t-294].date()))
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
    audit=load("overlap1073_prepare",AUDIT)
    runner=audit.frozen_runner()
    close,_=runner.Services().prices(runner.read(audit.SOURCE+"/PLAN.json"),meta,False)
    provider=runner.module("overlap1073_provider",runner.PROVIDER)
    study=provider._backend()[0]
    kernel=runner.module("overlap1073_cache",runner.KERNEL)
    arrays=runner.load_arrays(str(V0/"DATA.npz"))
    cache=kernel._cache(study,arrays,meta,122)
    runner.exact(cache["pre"],runner.load_arrays(str(V0/"PRE.npz"))["pre"],"Frozen PRE exact")
    runner.json_exact(runner.baseline_orders(study,cache,meta),original,"Frozen original orders")
    history=read(Path("outputs/monthly_aux_overlap_history1052/PREPARED.json"))["features"]
    orders,facts=build(study,cache,meta,close,history)
    previous=read(Path("outputs/monthly_calm_aux_joint1061/ORDERS.json"))["joint"]
    assert orders["joint_reference"]==previous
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
    audit=load("overlap1073_audit",AUDIT)
    runner=audit.frozen_runner()
    close,opening=runner.Services().prices(runner.read(audit.SOURCE+"/PLAN.json"),meta,training)
    api=runner.outcomes()._LEGACY.replay
    engine=load("overlap1073_engine",ENGINE).install(api.engine())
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
    confirms={}
    for arm in ("lower_overlap","mean_overlap"):
        confirms[arm]=all(results[arm][name]["slices"]["first88"][metric]>
                          results["joint_reference"][name]["slices"]["first88"][metric]
                          for name,_,_ in PATHS for metric in ("cagr","sharpe"))
        passes[arm]=passes[arm] and confirms[arm]
    save("TRAINING.json" if training else "RESULTS.json",dict(
        status="REVIEW_REQUIRED" if any(passes.values()) else "NOT_ADOPTED",
        guard=passes,improves_joint_reference=confirms,files=files,results=results,plan_sha256=sha(OUT/"PLAN.json"),
        prepared_sha256=sha(OUT/"PREPARED.json"),training_sha256=None if training else sha(OUT/"TRAINING.json")))
    print(json.dumps({arm:{name:{"cagr":r["metrics"]["cagr"],"first88":r["slices"]["first88"]["cagr"],
                                  "passed":r["passed"],"changes":r["changed_months"]}
                           for name,r in results[arm].items()} for arm in ARMS}))


if __name__=="__main__":
    {"register":register,"prepare":prepare,"training":lambda:replay(True),"full":lambda:replay(False)}[sys.argv[1]]()
