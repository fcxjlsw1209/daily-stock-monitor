"""Sprint 6: Pure Unconstrained Daily Stock-Picking (min_hold=1..3, ZERO 20-day Lock!) — STRICTLY Dev 3.5Y (2020-12-31 .. 2024-06-28).

Key structural lessons from blind validation of Sprint 5:
  - Artificial min_hold=20 overfit Dev (+82.7% -> +58.0% BlindVal), whereas PURE UNCONSTRAINED h=1
    (ZERO hold lock!) generalized UPWARD (+74.7% Dev -> +79.3% BlindVal, +60.17% Full 6Y, only 3% shy of Monthly W2!).
  - Moreover, h=1 had two glaring architectural omissions:
      (1) Zero weight updates during multi-month no-swap stretches (Clenow63 weights went stale!).
      (2) Zero broken-trend exit or portfolio crash guard when all stocks dropped below SMA20 in broad bear crashes!

This script tests clean, low-DOF, economically grounded upgrades to pure h=1 daily stock-picking STRICTLY ON DEV 3.5Y:
  - U1: Daily Clenow weight-drift refresh (update weights if max|w_target - w_cur| >= drift_thr or every N days)
  - U2: Daily Bear Broken-Trend Ejection (when SPY <= SMA50 & held stock < SMA50 & Clenow63 < 0 -> rotate to #1 > SMA20 or safe haven!)
  - U3: Daily W2-style Crisis-Alpha (CA10/CA12 into trending TLT/GLD/SHV) & Daily SymVT (34%..42%)
  - U4: High-Conviction Pure h=1 (K=2, K=3 steep Clenow a=0.75/0.90, Score+Clenow, BuyGate variants)
  - U5: Mandatory 7-Start-Date Invariance Audit on Dev!

ZERO data after 2024-06-28 is touched!
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'work/daily_w2_research'
sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(ROOT / 'work/monthly_1159_optimization'))

from explore_dev import load_pit_daily_panel, precompute_features, softmax_weights
from sprint5_daily_factor_and_engine_dev import load_daily_scores_v2, fmt_row
from run_10y_sharpe_study import stats


def simulate_pure_daily_v6(
    adj, adj_open, feat, smat, elig, *,
    start_date='2020-12-31',
    end_date='2024-06-28',
    K=3,
    buy_gate='sma20',             # none, sma20, sma50, sma20_or_clen
    score_gap_delta=0.075,
    min_hold=1,                   # STRICTLY 1..3 (zero artificial 20d lock!)
    cooldown_days=3,
    bull_alpha=0.75,
    bull_bounds=(0.08, 0.72),
    bear_alpha=0.75,
    bear_bounds=(0.08, 0.72),
    weight_drift_thr=0.0,         # if >0: refresh Clenow weights daily whenever max|w_t - w_cur| >= thr!
    bear_break_exit='none',       # none, s50_clen, s20_rk5, s50_always, s20_bear_clen
    rel_stop=0.0,
    trail_stop=0.0,
    vt_target=0.0,                # daily realized vol target (capped <= 1.0x!)
    vt_win=21,
    vt_min_scale=0.45,
    vt_step=0.08,
    ca_dd=0.0,                    # W2-style daily Crisis-Alpha (SPY <= SMA50 & dd21 <= -ca_dd)
    ca_cut=0.50,
    ca_require_nav_ma20=True,
    safe_mode='trend_full',       # shv, trend_full (TLT/GLD/SHV)
    fee_bps=5.0,
    return_log=False,
):
    fee = fee_bps / 10000.0
    idx = adj.index
    cols = list(adj.columns)
    col_i = {c: i for i, c in enumerate(cols)}
    spy_j, shv_j, tlt_j, gld_j = col_i['SPY'], col_i['SHV'], col_i['TLT'], col_i['GLD']
    safe_set = {shv_j, tlt_j, gld_j}

    A = feat['A']
    AO = adj_open.to_numpy(dtype=float)
    r21 = feat['r21']
    sma20 = feat['sma20']
    sma50 = feat['sma50']
    clen63 = feat['clenow63']
    ret1 = np.zeros_like(A)
    ret1[1:] = A[1:] / np.maximum(A[:-1], 1e-8) - 1.0

    t_start = idx.get_loc(pd.Timestamp(start_date))
    t_end = idx.get_loc(pd.Timestamp(end_date))

    def pick_safe_j(t: int) -> int:
        if safe_mode == 'shv':
            return shv_j
        best_j, best_r = shv_j, 0.0
        for sj in (tlt_j, gld_j):
            rv = r21[t, sj]
            if np.isfinite(rv) and rv > best_r and A[t, sj] > sma20[t, sj]:
                best_r, best_j = rv, sj
        return best_j

    def passes_buy_gate(t: int, j: int) -> bool:
        if buy_gate == 'none': return True
        if buy_gate == 'sma20': return bool(A[t, j] > sma20[t, j])
        if buy_gate == 'sma50': return bool(A[t, j] > sma50[t, j])
        if buy_gate == 'sma20_or_clen': return bool(A[t, j] > sma20[t, j] or (np.isfinite(clen63[t, j]) and clen63[t, j] > 0.35))
        raise ValueError(buy_gate)

    def get_ranked_all(t: int) -> list[int]:
        m = elig[t] & np.isfinite(smat[t])
        cands = np.flatnonzero(m)
        if len(cands) == 0:
            return []
        return [int(cands[i]) for i in np.argsort(smat[t, cands])[::-1]]

    def get_weights(syms: list[int], t: int) -> dict[int, float]:
        if not syms:
            return {}
        if len(syms) == 1:
            return {syms[0]: 1.0}
        spy_bull = A[t, spy_j] > sma50[t, spy_j]
        al = bull_alpha if spy_bull else bear_alpha
        bnds = bull_bounds if spy_bull else bear_bounds
        if al <= 0:
            ws = np.full(len(syms), 1.0 / len(syms))
        else:
            ws = softmax_weights([clen63[t, j] for j in syms], al, bnds[0], bnds[1])
        return {j: float(w) for j, w in zip(syms, ws)}

    def calc_vt_scale(eq_w: dict[int, float], t: int) -> float:
        if vt_target <= 0 or not eq_w or t < vt_win + 2:
            return 1.0
        js = list(eq_w.keys())
        ws = np.array([eq_w[j] for j in js], dtype=float)
        ws = ws / max(ws.sum(), 1e-12)
        sub_r = ret1[t - vt_win + 1:t + 1, js]
        p_r = np.nan_to_num(sub_r, 0.0) @ ws
        ann_v = float(np.std(p_r, ddof=1) * np.sqrt(252.0))
        if not np.isfinite(ann_v) or ann_v <= 1e-6:
            return 1.0
        return float(np.clip(vt_target / ann_v, vt_min_scale, 1.0))

    units: dict[int, float] = {shv_j: 1.0 / A[t_start, shv_j]}
    nav_vals = np.zeros(t_end - t_start + 1)
    nav_vals[0] = 1.0
    total_turnover = 0.0
    eq_exposures = []
    n_swaps = 0
    swap_days: set[int] = set()
    trade_log = []

    active: dict[int, dict] = {}
    cooldown: dict[int, int] = {}
    pend_tw: dict[int, float] | None = None
    nav_hist = [1.0]
    ca_hedged = False
    ca_since = -999
    ca_rest = 0
    cur_vt_scale = 1.0

    rk0 = get_ranked_all(t_start)
    buy0 = [j for j in rk0 if passes_buy_gate(t_start, j)][:K]
    for j in buy0:
        active[j] = {'entry_t': t_start + 1, 'entry_px': -1.0, 'peak_px': -1.0, 'spy_en': -1.0}
    eq_w0 = get_weights(buy0, t_start)
    cur_vt_scale = calc_vt_scale(eq_w0, t_start)
    eq_f0 = (len(buy0) / K if buy0 else 0.0) * cur_vt_scale
    tw0 = {j: w * eq_f0 for j, w in eq_w0.items()}
    if 1.0 - sum(tw0.values()) > 1e-4:
        sj0 = pick_safe_j(t_start)
        tw0[sj0] = tw0.get(sj0, 0.0) + (1.0 - sum(tw0.values()))
    pend_tw = tw0
    if return_log:
        trade_log.append({'signal_date': str(idx[t_start].date()), 'exec_date': str(idx[t_start + 1].date()),
                          'reason': 'init', 'out': [], 'in': [cols[j] for j in buy0],
                          'weights': {cols[j]: round(w, 4) for j, w in tw0.items()}})

    for step, t in enumerate(range(t_start + 1, t_end + 1), 1):
        if pend_tw is not None:
            eq_op = sum(u * AO[t, j] for j, u in units.items())
            all_j = set(units) | set(pend_tw)
            ov = {j: units.get(j, 0.0) * AO[t, j] for j in all_j}
            ea = eq_op
            tr = 0.0
            for _ in range(6):
                tr = sum(abs(ea * pend_tw.get(j, 0.0) - ov.get(j, 0.0)) for j in all_j)
                ea = eq_op - tr * fee
            total_turnover += tr / max(eq_op, 1e-12)
            units = {j: (ea * w) / AO[t, j] for j, w in pend_tw.items() if w > 1e-6}
            for j, info in active.items():
                if info['entry_px'] <= 0:
                    info['entry_px'] = AO[t, j]
                    info['peak_px'] = AO[t, j]
                    info['spy_en'] = AO[t, spy_j]
                    info['entry_t'] = t
            pend_tw = None

        eq_cl = sum(u * A[t, j] for j, u in units.items())
        nav_vals[step] = eq_cl
        nav_hist.append(eq_cl)
        eq_val = sum(u * A[t, j] for j, u in units.items() if j not in safe_set)
        eq_exposures.append(eq_val / max(eq_cl, 1e-12))

        if t == t_end:
            break

        for j, info in active.items():
            if A[t, j] > info['peak_px']:
                info['peak_px'] = A[t, j]

        spy_bull = A[t, spy_j] > sma50[t, spy_j]
        rk_all = get_ranked_all(t)
        rk_map = {j: i + 1 for i, j in enumerate(rk_all)}
        rk_buy = [j for j in rk_all if passes_buy_gate(t, j)]
        safe_j = pick_safe_j(t)
        changed = False
        reasons = []
        outs, ins = [], []

        # 1. Daily Crisis-Alpha
        if ca_dd > 0:
            dd21 = eq_cl / max(nav_hist[-22:]) - 1.0
            nav_ma20 = float(np.mean(nav_hist[-20:])) if len(nav_hist) >= 20 else eq_cl
            cond_nav = (eq_cl < nav_ma20) if ca_require_nav_ma20 else True
            if not ca_hedged and dd21 <= -ca_dd and not spy_bull and cond_nav:
                ca_hedged = True; ca_since = t; ca_rest = 0; changed = True; reasons.append('ca_on')
            elif ca_hedged:
                if A[t, spy_j] > sma20[t, spy_j]: ca_rest += 1
                else: ca_rest = 0
                if (t - ca_since >= 8 and ca_rest >= 2) or spy_bull or (t - ca_since >= 21):
                    ca_hedged = False; changed = True; reasons.append('ca_off')

        # 2. Daily Broken-Trend / Stop Exits
        for j, info in list(active.items()):
            ex = False
            rsn = ''
            if info['entry_px'] > 0:
                if rel_stop > 0:
                    s_ret = A[t, j] / info['entry_px'] - 1.0
                    m_ret = A[t, spy_j] / info['spy_en'] - 1.0
                    if (s_ret - m_ret) <= -rel_stop:
                        ex = True; rsn = 'rel_stop'
                if trail_stop > 0 and A[t, j] <= info['peak_px'] * (1.0 - trail_stop):
                    ex = True; rsn = 'trail_stop'
            if not ex and bear_break_exit != 'none':
                cl_v = clen63[t, j] if np.isfinite(clen63[t, j]) else 0.0
                if bear_break_exit == 's50_clen' and (not spy_bull) and A[t, j] < sma50[t, j] and cl_v < 0.0:
                    ex = True; rsn = 'bear_break'
                elif bear_break_exit == 's20_bear_clen' and (not spy_bull) and A[t, j] < sma20[t, j] and cl_v < 0.0:
                    ex = True; rsn = 'bear_break'
                elif bear_break_exit == 's20_rk5' and (not spy_bull) and A[t, j] < sma20[t, j] and rk_map.get(j, 999) > 5:
                    ex = True; rsn = 'bear_rk5'
                elif bear_break_exit == 's50_always' and A[t, j] < sma50[t, j] and cl_v < 0.0:
                    ex = True; rsn = 'trend_break'
            if ex:
                active.pop(j, None)
                outs.append(cols[j])
                if cooldown_days > 0:
                    cooldown[j] = t + cooldown_days
                changed = True; n_swaps += 1; swap_days.add(t); reasons.append(rsn)

        # 3. Daily Unconstrained Score-Gap Swap
        if len(active) == K and rk_buy:
            elig_held = [j for j, info in active.items() if (t - info['entry_t']) >= min_hold]
            if elig_held:
                worst_j = min(elig_held, key=lambda j: smat[t, j] if np.isfinite(smat[t, j]) else -999.0)
                best_in = next((c for c in rk_buy if c not in active and cooldown.get(c, -1) <= t), None)
                if best_in is not None:
                    w_sc = smat[t, worst_j] if np.isfinite(smat[t, worst_j]) else -999.0
                    if smat[t, best_in] - w_sc >= score_gap_delta:
                        active.pop(worst_j, None)
                        outs.append(cols[worst_j])
                        if cooldown_days > 0:
                            cooldown[worst_j] = t + cooldown_days
                        active[best_in] = {'entry_t': t + 1, 'entry_px': -1.0, 'peak_px': -1.0, 'spy_en': -1.0}
                        ins.append(cols[best_in])
                        changed = True; n_swaps += 1; swap_days.add(t); reasons.append('score_gap')

        # 4. Fill empty slots DAILY from rk_buy (if fewer than K pass buy_gate, remainder sits in safe_j!)
        if len(active) < K:
            for c in rk_buy:
                if len(active) >= K: break
                if c in active or cooldown.get(c, -1) > t: continue
                active[c] = {'entry_t': t + 1, 'entry_px': -1.0, 'peak_px': -1.0, 'spy_en': -1.0}
                ins.append(cols[c])
                changed = True; n_swaps += 1; swap_days.add(t); reasons.append('fill')

        # 5. Daily Weight-Drift Refresh & Vol-Target Check
        act_l = list(active.keys())
        eq_w_now = get_weights(act_l, t)
        new_vt = calc_vt_scale(eq_w_now, t)
        if vt_target > 0 and abs(new_vt - cur_vt_scale) >= vt_step:
            cur_vt_scale = new_vt
            changed = True
            reasons.append(f'vt_{new_vt:.2f}')

        if weight_drift_thr > 0 and not changed and act_l:
            slot_f = len(act_l) / K
            eff_eq = slot_f * (ca_cut if ca_hedged else 1.0) * (cur_vt_scale if vt_target > 0 else 1.0)
            target_w = {j: w * eff_eq for j, w in eq_w_now.items()}
            cur_w = {j: (units.get(j, 0.0) * A[t, j]) / max(eq_cl, 1e-12) for j in act_l}
            max_diff = max(abs(target_w[j] - cur_w.get(j, 0.0)) for j in act_l)
            if max_diff >= weight_drift_thr:
                changed = True
                reasons.append('w_refresh')

        if changed:
            if vt_target > 0:
                cur_vt_scale = new_vt
            slot_f = len(act_l) / K if act_l else 0.0
            eff_eq = slot_f * (ca_cut if ca_hedged else 1.0) * (cur_vt_scale if vt_target > 0 else 1.0)
            tw = {j: w * eff_eq for j, w in eq_w_now.items() if w * eff_eq > 1e-4}
            idle = max(0.0, 1.0 - sum(tw.values()))
            if idle > 1e-4:
                tw[safe_j] = tw.get(safe_j, 0.0) + idle
            pend_tw = tw
            if return_log:
                trade_log.append({
                    'signal_date': str(idx[t].date()),
                    'exec_date': str(idx[t + 1].date()),
                    'reason': '+'.join(reasons),
                    'out': outs,
                    'in': ins,
                    'weights': {cols[j]: round(w, 4) for j, w in tw.items()},
                })

    s_nav = pd.Series(nav_vals, index=idx[t_start:t_end + 1])
    years = (t_end - t_start) / 252.0
    res = (s_nav, total_turnover / max(years, 1e-6), float(np.mean(eq_exposures)), n_swaps, len(swap_days))
    if return_log:
        return res + (trade_log,)
    return res


def start_date_audit_v6(adj, adj_open, feat, smat, elig, rf, kw, label):
    starts = ['2020-12-31', '2021-01-05', '2021-01-08', '2021-01-13', '2021-01-19', '2021-01-22', '2021-01-27']
    cagrs, shps = [], []
    for sd in starts:
        nv, _, _, _, _ = simulate_pure_daily_v6(adj, adj_open, feat, smat, elig, start_date=sd, end_date='2024-06-28', **kw)
        m = stats(nv, rf, '2021-02-01', '2024-06-28')
        cagrs.append(m['cagr']); shps.append(m['sharpe'])
    print(f'  {label:28s} | 7-Start Common: mean={np.mean(cagrs):+6.2%} min={np.min(cagrs):+6.2%} max={np.max(cagrs):+6.2%} spread={np.max(cagrs)-np.min(cagrs):5.2%} meanShp={np.mean(shps):5.3f}', flush=True)


def main():
    adj, adj_open, adj_high, adj_low, member, cols, sec_map = load_pit_daily_panel()
    feat = precompute_features(adj, adj_high, adj_low, member)
    score_raw, score_lo, elig, calm = load_daily_scores_v2(adj)
    rf = adj['SHV']

    print('=== SPRINT 6: PURE UNCONSTRAINED DAILY (h=1, ZERO 20d LOCK!) — STRICT DEV 3.5Y (2020-12-31 .. 2024-06-28) ===')
    print('  Target to BEAT: Monthly_1159 = +73.13%/1.99 | Monthly_W2 = +75.01%/2.04 (DD -24.3%)')
    hdr = f'{"Candidate":28s} | {"2021":6s} | {"2022":6s} | {"23-24H1":13s} | {"Dev3.5Y C/Vol/Shp/DD/Clm":29s} | Trn  | Swp/Day'
    print(hdr)
    print('-' * len(hdr))

    tests = [
        # Baseline h=1 (TD4 from Sprint 5)
        ('U0_h1_d075_a75 (TD4 base)', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.75, bull_bounds=(0.08,0.72), bear_alpha=0.75, bear_bounds=(0.08,0.72))),
        ('U1_h1_d075_a90', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80))),
        ('U2_h1_d070_a75', score_raw, dict(score_gap_delta=0.070, min_hold=1, bull_alpha=0.75, bull_bounds=(0.08,0.72), bear_alpha=0.75, bear_bounds=(0.08,0.72))),
        ('U3_h1_d070_a90', score_raw, dict(score_gap_delta=0.070, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80))),
        ('U4_h1_d080_a90', score_raw, dict(score_gap_delta=0.080, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80))),
        ('U5_LO_h1_d070_a90', score_lo, dict(score_gap_delta=0.070, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80))),
        # Daily Clenow Weight-Drift Refresh!
        ('W1_h1_d075_a75_Drift15', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.75, bull_bounds=(0.08,0.72), bear_alpha=0.75, bear_bounds=(0.08,0.72), weight_drift_thr=0.15)),
        ('W2_h1_d075_a75_Drift22', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.75, bull_bounds=(0.08,0.72), bear_alpha=0.75, bear_bounds=(0.08,0.72), weight_drift_thr=0.22)),
        ('W3_h1_d075_a90_Drift18', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), weight_drift_thr=0.18)),
        ('W4_h1_d070_a90_Drift18', score_raw, dict(score_gap_delta=0.070, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), weight_drift_thr=0.18)),
        # Daily Bear Broken-Trend Ejection (fix 3.5-month crash trap!)
        ('B1_h1_d075_a75_BrkS50Cl', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.75, bull_bounds=(0.08,0.72), bear_alpha=0.75, bear_bounds=(0.08,0.72), bear_break_exit='s50_clen')),
        ('B2_h1_d075_a90_BrkS50Cl', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), bear_break_exit='s50_clen')),
        ('B3_h1_d075_a75_BrkS20Cl', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.75, bull_bounds=(0.08,0.72), bear_alpha=0.75, bear_bounds=(0.08,0.72), bear_break_exit='s20_bear_clen')),
        ('B4_h1_d075_a75_BrkS20Rk5', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.75, bull_bounds=(0.08,0.72), bear_alpha=0.75, bear_bounds=(0.08,0.72), bear_break_exit='s20_rk5')),
        ('B5_h1_d075_a75_BrkAllS50', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.75, bull_bounds=(0.08,0.72), bear_alpha=0.75, bear_bounds=(0.08,0.72), bear_break_exit='s50_always')),
        ('B6_h1_d075_a90_BrkS50_Dr18', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), bear_break_exit='s50_clen', weight_drift_thr=0.18)),
        # Daily SymVT & W2-style CA on Pure h=1
        ('V1_h1_d075_a90_VT38', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), vt_target=0.38)),
        ('V2_h1_d075_a90_VT42', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), vt_target=0.42)),
        ('V3_h1_d075_a90_BrkS50_VT38', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), bear_break_exit='s50_clen', vt_target=0.38)),
        ('V4_h1_d075_a90_BrkS50_VT42', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), bear_break_exit='s50_clen', vt_target=0.42)),
        ('V5_h1_d075_a90_CA12', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), ca_dd=0.12)),
        ('V6_h1_d075_a90_BrkS50_CA12', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), bear_break_exit='s50_clen', ca_dd=0.12)),
        ('V7_h1_d075_a90_Dr18_Brk_VT40', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), weight_drift_thr=0.18, bear_break_exit='s50_clen', vt_target=0.40)),
        # High-Conviction K=2 Pure h=1!
        ('K1_K2_h1_d075_a55', score_raw, dict(K=2, score_gap_delta=0.075, min_hold=1, bull_alpha=0.55, bull_bounds=(0.20,0.80), bear_alpha=0.55, bear_bounds=(0.20,0.80))),
        ('K2_K2_h1_d075_a75', score_raw, dict(K=2, score_gap_delta=0.075, min_hold=1, bull_alpha=0.75, bull_bounds=(0.15,0.85), bear_alpha=0.75, bear_bounds=(0.15,0.85))),
        ('K3_K2_h1_d075_a75_BrkS50', score_raw, dict(K=2, score_gap_delta=0.075, min_hold=1, bull_alpha=0.75, bull_bounds=(0.15,0.85), bear_alpha=0.75, bear_bounds=(0.15,0.85), bear_break_exit='s50_clen')),
        ('K4_K2_h1_d075_a75_Brk_VT40', score_raw, dict(K=2, score_gap_delta=0.075, min_hold=1, bull_alpha=0.75, bull_bounds=(0.15,0.85), bear_alpha=0.75, bear_bounds=(0.15,0.85), bear_break_exit='s50_clen', vt_target=0.40)),
        ('K5_K2_h1_d075_a75_Dr18_Brk', score_raw, dict(K=2, score_gap_delta=0.075, min_hold=1, bull_alpha=0.75, bull_bounds=(0.15,0.85), bear_alpha=0.75, bear_bounds=(0.15,0.85), weight_drift_thr=0.18, bear_break_exit='s50_clen')),
        ('K6_K2_h1_d060_a75_BrkS50', score_raw, dict(K=2, score_gap_delta=0.060, min_hold=1, bull_alpha=0.75, bull_bounds=(0.15,0.85), bear_alpha=0.75, bear_bounds=(0.15,0.85), bear_break_exit='s50_clen')),
        ('K7_K2_h1_d090_a75_BrkS50', score_raw, dict(K=2, score_gap_delta=0.090, min_hold=1, bull_alpha=0.75, bull_bounds=(0.15,0.85), bear_alpha=0.75, bear_bounds=(0.15,0.85), bear_break_exit='s50_clen')),
    ]

    for name, sm, kw in tests:
        nv, trn, eq, sw, swd = simulate_pure_daily_v6(adj, adj_open, feat, sm, elig, **kw)
        fmt_row(name, nv, rf, trn, eq, sw, swd)

    print('\n=== 7-START-DATE INVARIANCE AUDIT ON TOP PURE h=1 CANDIDATES (DEV ONLY) ===')
    for lbl, sm, kw in [
        ('U1_h1_d075_a90', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80))),
        ('W3_h1_d075_a90_Drift18', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), weight_drift_thr=0.18)),
        ('B2_h1_d075_a90_BrkS50Cl', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), bear_break_exit='s50_clen')),
        ('B6_h1_d075_a90_BrkS50_Dr18', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), bear_break_exit='s50_clen', weight_drift_thr=0.18)),
        ('V7_h1_d075_a90_Dr18_Brk_VT40', score_raw, dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), weight_drift_thr=0.18, bear_break_exit='s50_clen', vt_target=0.40)),
        ('K3_K2_h1_d075_a75_BrkS50', score_raw, dict(K=2, score_gap_delta=0.075, min_hold=1, bull_alpha=0.75, bull_bounds=(0.15,0.85), bear_alpha=0.75, bear_bounds=(0.15,0.85), bear_break_exit='s50_clen')),
    ]:
        start_date_audit_v6(adj, adj_open, feat, sm, elig, rf, kw, lbl)


if __name__ == '__main__':
    main()
