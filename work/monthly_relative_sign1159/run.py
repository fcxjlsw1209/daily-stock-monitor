"""Separate relative-loss reweighting into agreeing and disagreeing sign regimes."""
from copy import deepcopy
from datetime import datetime, timezone
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("work/monthly_tmus_revenue1002").resolve()))
from run import load, read, sha

REFERENCE_CODE = Path("work/monthly_time_tilt_semivariance1116/run.py")
reference = load("relative_sign1159_reference", REFERENCE_CODE.resolve())
reference_bindings = reference.bindings
OUT = Path("outputs/monthly_relative_sign1159")
ARMS = ("lower_overlap_reference", "spy_only_1110", "full_relative_reference", "agree_only", "disagree_only")
PRIOR = Path("outputs/monthly_relative_loss1150")


def bindings():
    files = reference_bindings()
    files[str(Path(__file__).relative_to(Path.cwd()))] = sha(Path(__file__))
    r = read(PRIOR/"RESULTS.json")
    p = read(PRIOR/"PREPARED.json")
    assert sha(PRIOR/"PLAN.json")==r["plan_sha256"]==p["plan_sha256"]
    assert sha(PRIOR/"PREPARED.json")==r["prepared_sha256"]
    assert sha(PRIOR/"ORDERS.json")==p["orders_sha256"]
    for name in ("PLAN.json","PREPARED.json","ORDERS.json","RESULTS.json",
                 *(f"centered_relative_loss_{path}.json" for path,_,_ in reference.PATHS)):
        path = PRIOR/name
        digest = sha(path)
        if name.startswith("centered_"):
            assert digest == r["files"][name]
        files[str(path)] = digest
    return files


def register():
    reference.save("PLAN.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hypothesis": "When stock weakness versus its own recent mean agrees with weakness relative to the benchmark's mean-adjusted return, the relative-risk multiplier may be more portable. Decompose 1150 into sign agreement and disagreement on exactly the same days and returns.",
        "formation": "Use the original negative 63-session SPY gate and active risk-adjusted domain. For each of 63 daily observations compute the signs of the centered stock return and the centered stock-minus-SPY excess return. The 1150 comparator adds plus half squared centered stock deviation when centered excess is negative, and minus half otherwise, then divides by 62. Use exactly that term on agreeing signs in one arm and disagreeing signs in the other. Assign the ordinary unit weight to excluded days. Treat zero as nonnegative. The two directional increments sum exactly to full 1150 before ranking. Retain the unchanged long-momentum numerator through t-42, ordinary variance rank half-mixture, 1073 preprocessing, eligibility and original selector.",
        "allocation": "Maintain original core weights, three equal month-end positions, fixed units within the holding period and unchanged initial partial period.",
        "validation": "Require 1073/1110 exact order and NAV parity; additionally compare the full relative comparator to 1150 on original saved orders and replay. Verify independent risk arithmetic, decomposition and physical-prefix orders. Keep the original gate that first88 CAGR and Sharpe must improve over both 1073 and 1110 and the original on each path, and early53 and recent35 same-close CAGR must exceed original. Report 1150 comparison separately on all splits.",
        "limitations": "This is a follow-up on repeatedly inspected historical samples and estimated stock pools. Neither decomposition nor an exact archived replay certifies out-of-sample performance.",
        "related_work": "1150 classified weakness by centered excess alone. 1113 split directional terms by positive or negative SPY return. This test splits by whether the two definitions of the stock's weakness agree.",
        "paths": reference.PATHS,
        "pins": bindings(),
    })


def build(study, base, meta, close, overlap):
    parent = load("relative_sign1159_parent", reference.PARENT_CODE.resolve())
    calls = []

    def capture(*args):
        calls.append(args)
        return study.ep.select_boundary(*args)

    proxy = SimpleNamespace(ep=SimpleNamespace(select_boundary=capture), rp=study.rp)
    original, facts = parent.build(proxy, base, meta, close, overlap)
    assert len(calls) == len(parent.ARMS)
    pre, eligible, symbols, effects, source, config = calls[parent.ARMS.index("lower_overlap")]
    scores = {arm: pre.copy() for arm in ARMS[1:]}
    daily_vol = close.pct_change(fill_method=None).rolling(63).std()
    for i, fact in enumerate(facts):
        calm = bool(base["calm"][i])
        if i == 0 or (calm and not fact["used"]):
            continue
        t = close.index.get_loc(pd.Timestamp(meta["dates"][i]))
        market = close["SPY"].iloc[t-63:t+1].to_numpy()
        if len(market) != 64 or not (np.isfinite(market) & (market > 0)).all() or market[-1] >= market[0]:
            continue
        names = symbols[i]
        end = close.iloc[t-42].loc[names].to_numpy()
        sigma = daily_vol.iloc[t].loc[names].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = end / close.iloc[t-294].loc[names].to_numpy() - 1
            ordinary = gain / sigma
            domain = np.isfinite(ordinary)
            if calm:
                domain = np.isfinite(end / close.iloc[t-252].loc[names].to_numpy() - 1)
                assert np.isfinite(ordinary[domain]).all()
        if not domain.any():
            continue
        p = close.iloc[t-63:t+1].loc[:, names].to_numpy()[:, domain]
        assert np.isfinite(p).all() and (p > 0).all()
        returns = p[1:] / p[:-1] - 1
        centered = returns - returns.mean(axis=0)
        downside, upside = np.maximum(-centered, 0), np.maximum(centered, 0)
        low, high = (x**2 for x in (downside, upside))
        np.testing.assert_allclose((low + high).sum(axis=0) / 62, sigma[domain]**2, rtol=1e-11, atol=1e-13)
        directional = (1.5 * low.sum(axis=0) + .5 * high.sum(axis=0)) / 62
        risks = {"spy_only_1110": directional}
        market_return = market[1:]/market[:-1]-1
        relative = returns-market_return[:,None]
        centered_relative = relative-relative.mean(axis=0)
        np.testing.assert_allclose(centered_relative, centered-(market_return-market_return.mean())[:,None],
                                   rtol=1e-12, atol=1e-15)
        signs = centered_relative < 0
        agree = (centered < 0) == signs
        squared = centered**2
        unit = squared.sum(axis=0)/62
        directional_delta = np.where(signs,.5,-.5)*squared/62
        for arm, mask in (("agree_only",agree),("disagree_only",~agree),
                          ("full_relative_reference",np.ones(agree.shape,dtype=bool))):
            estimate = unit+np.where(mask,directional_delta,0).sum(axis=0)
            scalar = [math.fsum(d*d*(1+(.5 if e else -.5)*bool(chosen))
                                for d,e,chosen in zip(dev,sgn,use))/62
                      for dev,sgn,use in zip(centered.T,signs.T,mask.T)]
            np.testing.assert_allclose(estimate, scalar, rtol=1e-12, atol=1e-15)
            assert (estimate > 0).all()
            risks[arm] = estimate
        np.testing.assert_allclose(risks["agree_only"]+risks["disagree_only"]-unit,
                                   risks["full_relative_reference"],rtol=1e-12,atol=1e-15)
        fact["sign_agreement_count"] = int(agree.sum())
        before = pd.Series(ordinary[domain]).rank(pct=True).to_numpy() - .5
        for arm, risk in risks.items():
            assert (risk > 0).all()
            after = pd.Series(gain[domain] / np.sqrt(risk)).rank(pct=True).to_numpy() - .5
            scores[arm][i, domain] += .5 * base["cw"][i, domain] * (after - before)
    orders = {"lower_overlap_reference": original["lower_overlap"]}
    for arm, score in scores.items():
        chosen, ranked = study.ep.select_boundary(score, eligible.copy(), deepcopy(symbols),
                                                  effects.copy(), deepcopy(source), deepcopy(config))
        orders[arm] = study.rp.make_orders(chosen, ranked, deepcopy(meta))
    return orders, facts


reference.OUT = OUT
reference.ARMS = ARMS
reference.bindings = bindings
reference.build = build
def reconcile():
    current = read(OUT/"RESULTS.json")
    assert sha(OUT/"PLAN.json") == current["plan_sha256"]
    assert all(sha(OUT/name)==digest for name,digest in current["files"].items())
    original = read(PRIOR/"ORDERS.json")["centered_relative_loss"]
    reconstructed = read(OUT/"ORDERS.json")["full_relative_reference"]
    assert original == reconstructed
    for path,_,_ in reference.PATHS:
        before = read(PRIOR/f"centered_relative_loss_{path}.json")
        after = read(OUT/f"full_relative_reference_{path}.json")
        assert before["daily"]==after["daily"] and before["result"]["metrics"]==after["result"]["metrics"]
    reference.save("CONTROL_VALIDATION.json",{
        "plan_sha256":sha(OUT/"PLAN.json"),"results_sha256":sha(OUT/"RESULTS.json"),
        "reference_1150_orders_exact":True,"reference_1150_all_daily_nav_paths_exact":True,
    })


if __name__ == "__main__":
    {"register": register, "prepare": reference.prepare, "training": lambda: reference.replay(True),
     "full": lambda: reference.replay(False), "reconcile": reconcile}[sys.argv[1]]()
