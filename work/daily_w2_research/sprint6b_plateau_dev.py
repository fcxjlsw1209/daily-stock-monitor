"""Sprint 6B: Strict Dev-Only Plateau, Synergy & Start-Date Audit for B4 (Pure h=1 + Bear S20/Rk Exit + Clenow + SymVT).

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

from explore_dev import load_pit_daily_panel, precompute_features
from sprint5_daily_factor_and_engine_dev import load_daily_scores_v2, fmt_row
from sprint6_pure_h1_daily_dev import simulate_pure_daily_v6, start_date_audit_v6
from run_10y_sharpe_study import stats


def simulate_v6b(adj, adj_open, feat, smat, elig, *, bear_rk_thr=5, **kw):
    """Thin wrapper allowing configurable bear_rk_thr (exit when SPY<=SMA50 & Close<SMA20 & rank>bear_rk_thr)."""
    # Reuse v6 if bear_rk_thr == 5 or 0
    if bear_rk_thr == 5:
        return simulate_pure_daily_v6(adj, adj_open, feat, smat, elig, bear_break_exit='s20_rk5', **kw)
    if bear_rk_thr == 0:
        return simulate_pure_daily_v6(adj, adj_open, feat, smat, elig, bear_break_exit='none', **kw)
    # Custom bear_rk_thr inline (identical to v6 except rank threshold)
    from explore_dev import softmax_weights
    start_date = kw.get('start_date', '2020-12-31')
    end_date = kw.get('end_date', '2024-06-28')
    K = kw.get('K', 3)
    score_gap_delta = kw.get('score_gap_delta', 0.075)
    min_hold = kw.get('min_hold', 1)
    cooldown_days = kw.get('cooldown_days', 3)
    bull_alpha = kw.get('bull_alpha', 0.75)
    bull_bounds = kw.get('bull_bounds', (0.08, 0.72))
    bear_alpha = kw.get('bear_alpha', 0.75)
    bear_bounds = kw.get('bear_bounds', (0.08, 0.72))
    vt_target = kw.get('vt_target', 0.0)
    vt_win = kw.get('vt_win', 21)
    vt_min_scale = kw.get('vt_min_scale', 0.45)
    vt_step = kw.get('vt_step', 0.08)
    fee = kw.get('fee_bps', 5.0) / 10000.0
    return_log = kw.get('return_log', False)

    idx = adj.index; cols = list(adj.columns); col_i = {c: i for i, c in enumerate(cols)}
    spy_j, shv_j, tlt_j, gld_j = col_i['SPY'], col_i['SHV'], col_i['TLT'], col_i['GLD']
    safe_set = {shv_j, tlt_j, gld_j}
    A = feat['A']; AO = adj_open.to_numpy(float)
    r21, sma20, sma50, clen63 = feat['r21'], feat['sma20'], feat['sma50'], feat['clenow63']
    ret1 = np.zeros_like(A); ret1[1:] = A[1:] / np.maximum(A[:-1], 1e-8) - 1.0
    t_start = idx.get_loc(pd.Timestamp(start_date)); t_end = idx.get_loc(pd.Timestamp(end_date))

    def pick_safe_j(t):
        bj, br = shv_j, 0.0
        for sj in (tlt_j, gld_j):
            rv = r21[t, sj]
            if np.isfinite(rv) and rv > br and A[t, sj] > sma20[t, sj]:
                br, bj = rv, sj
        return bj

    def get_ranked_all(t):
        m = elig[t] & np.isfinite(smat[t]); c = np.flatnonzero(m)
        return [int(c[i]) for i in np.argsort(smat[t, c])[::-1]] if len(c) else []

    def get_weights(syms, t):
        if not syms: return {}
        if len(syms) == 1: return {syms[0]: 1.0}
        al, bnds = (bull_alpha, bull_bounds) if A[t, spy_j] > sma50[t, spy_j] else (bear_alpha, bear_bounds)
        ws = np.full(len(syms), 1.0 / len(syms)) if al <= 0 else softmax_weights([clen63[t, j] for j in syms], al, bnds[0], bnds[1])
        return {j: float(w) for j, w in zip(syms, ws)}

    def calc_vt(eq_w, t):
        if vt_target <= 0 or not eq_w or t < vt_win + 2: return 1.0
        js = list(eq_w.keys()); ws = np.array([eq_w[j] for j in js]); ws /= max(ws.sum(), 1e-12)
        p_r = np.nan_to_num(ret1[t - vt_win + 1:t + 1, js], 0.0) @ ws
        av = float(np.std(p_r, ddof=1) * np.sqrt(252.0))
        return float(np.clip(vt_target / av, vt_min_scale, 1.0)) if (np.isfinite(av) and av > 1e-6) else 1.0

    units = {shv_j: 1.0 / A[t_start, shv_j]}
    nav_vals = np.zeros(t_end - t_start + 1); nav_vals[0] = 1.0
    total_trn = 0.0; eq_exps = []; n_sw = 0; sw_days = set(); log = []
    active = {}; cooldown = {}
    rk0 = get_ranked_all(t_start)
    buy0 = [j for j in rk0 if A[t_start, j] > sma20[t_start, j]][:K]
    for j in buy0: active[j] = {'entry_t': t_start + 1}
    eq_w0 = get_weights(buy0, t_start); cur_vt = calc_vt(eq_w0, t_start)
    ef0 = (len(buy0) / K if buy0 else 0.0) * cur_vt
    tw0 = {j: w * ef0 for j, w in eq_w0.items()}
    if 1.0 - sum(tw0.values()) > 1e-4: sj0 = pick_safe_j(t_start); tw0[sj0] = tw0.get(sj0, 0.0) + (1.0 - sum(tw0.values()))
    pend_tw = tw0
    if return_log:
        log.append({'signal_date': str(idx[t_start].date()), 'exec_date': str(idx[t_start+1].date()), 'reason': 'init',
                    'out': [], 'in': [cols[j] for j in buy0], 'weights': {cols[j]: round(w, 4) for j, w in tw0.items()}})

    for step, t in enumerate(range(t_start + 1, t_end + 1), 1):
        if pend_tw is not None:
            eq_op = sum(u * AO[t, j] for j, u in units.items())
            aj = set(units) | set(pend_tw); ov = {j: units.get(j, 0.0) * AO[t, j] for j in aj}
            ea = eq_op; tr = 0.0
            for _ in range(6):
                tr = sum(abs(ea * pend_tw.get(j, 0.0) - ov.get(j, 0.0)) for j in aj); ea = eq_op - tr * fee
            total_trn += tr / max(eq_op, 1e-12)
            units = {j: (ea * w) / AO[t, j] for j, w in pend_tw.items() if w > 1e-6}
            pend_tw = None
        eq_cl = sum(u * A[t, j] for j, u in units.items())
        nav_vals[step] = eq_cl
        eq_exps.append(sum(u * A[t, j] for j, u in units.items() if j not in safe_set) / max(eq_cl, 1e-12))
        if t == t_end: break

        spy_bull = A[t, spy_j] > sma50[t, spy_j]
        rk_all = get_ranked_all(t); rk_map = {j: i + 1 for i, j in enumerate(rk_all)}
        rk_buy = [j for j in rk_all if A[t, j] > sma20[t, j]]
        safe_j = pick_safe_j(t); changed = False; rsns, outs, ins = [], [], []

        for j in list(active.keys()):
            if (not spy_bull) and A[t, j] < sma20[t, j] and rk_map.get(j, 999) > bear_rk_thr:
                active.pop(j, None); outs.append(cols[j])
                if cooldown_days > 0: cooldown[j] = t + cooldown_days
                changed = True; n_sw += 1; sw_days.add(t); rsns.append(f'bear_rk{bear_rk_thr}')

        if len(active) == K and rk_buy:
            eh = [j for j, info in active.items() if (t - info['entry_t']) >= min_hold]
            if eh:
                wj = min(eh, key=lambda j: smat[t, j] if np.isfinite(smat[t, j]) else -999.0)
                bi = next((c for c in rk_buy if c not in active and cooldown.get(c, -1) <= t), None)
                if bi is not None and smat[t, bi] - (smat[t, wj] if np.isfinite(smat[t, wj]) else -999.0) >= score_gap_delta:
                    active.pop(wj, None); outs.append(cols[wj])
                    if cooldown_days > 0: cooldown[wj] = t + cooldown_days
                    active[bi] = {'entry_t': t + 1}; ins.append(cols[bi])
                    changed = True; n_sw += 1; sw_days.add(t); rsns.append('score_gap')

        if len(active) < K:
            for c in rk_buy:
                if len(active) >= K: break
                if c in active or cooldown.get(c, -1) > t: continue
                active[c] = {'entry_t': t + 1}; ins.append(cols[c])
                changed = True; n_sw += 1; sw_days.add(t); rsns.append('fill')

        act_l = list(active.keys()); eq_w = get_weights(act_l, t); new_vt = calc_vt(eq_w, t)
        if vt_target > 0 and abs(new_vt - cur_vt) >= vt_step:
            cur_vt = new_vt; changed = True; rsns.append(f'vt_{new_vt:.2f}')

        if changed:
            if vt_target > 0: cur_vt = new_vt
            sf = len(act_l) / K if act_l else 0.0
            eff = sf * (cur_vt if vt_target > 0 else 1.0)
            tw = {j: w * eff for j, w in eq_w.items() if w * eff > 1e-4}
            idle = max(0.0, 1.0 - sum(tw.values()))
            if idle > 1e-4: tw[safe_j] = tw.get(safe_j, 0.0) + idle
            pend_tw = tw
            if return_log:
                log.append({'signal_date': str(idx[t].date()), 'exec_date': str(idx[t+1].date()), 'reason': '+'.join(rsns),
                            'out': outs, 'in': ins, 'weights': {cols[j]: round(w, 4) for j, w in tw.items()}})

    s_nav = pd.Series(nav_vals, index=idx[t_start:t_end + 1])
    res = (s_nav, total_trn / ((t_end - t_start) / 252.0), float(np.mean(eq_exps)), n_sw, len(sw_days))
    return (res + (log,)) if return_log else res


def main():
    adj, adj_open, adj_high, adj_low, member, cols, sec_map = load_pit_daily_panel()
    feat = precompute_features(adj, adj_high, adj_low, member)
    score_raw, score_lo, elig, calm = load_daily_scores_v2(adj)
    rf = adj['SHV']

    print('=== SPRINT 6B PART 1: 2D PLATEAU OF bear_rk_thr x delta (PURE h=1, a=0.75 [0.08, 0.72]) ON DEV 3.5Y ===')
    deltas = [0.065, 0.070, 0.075, 0.080, 0.090]
    rks = [0, 3, 4, 5, 6, 8]
    print('  bear_rk \\ delta | ' + ' | '.join(f'{d:13.3f}' for d in deltas))
    print('  ' + '-' * 88)
    for rk in rks:
        cells = []
        for d in deltas:
            nv, _, _, _, _ = simulate_v6b(adj, adj_open, feat, score_raw, elig, bear_rk_thr=rk,
                                          score_gap_delta=d, min_hold=1, bull_alpha=0.75, bull_bounds=(0.08,0.72),
                                          bear_alpha=0.75, bear_bounds=(0.08,0.72))
            m = stats(nv, rf, '2020-12-31', '2024-06-28')
            cells.append(f'{m["cagr"]:+6.1%}/{m["sharpe"]:4.2f}')
        lbl = 'none' if rk == 0 else f'rk>{rk}'
        print(f'  {lbl:15s} | ' + ' | '.join(cells), flush=True)

    print('\n=== SPRINT 6B PART 2: SYNERGY (BrkS20Rk5 + Steep Clenow + SymVT) ON DEV 3.5Y ===')
    hdr = f'{"Candidate":28s} | {"2021":6s} | {"2022":6s} | {"23-24H1":13s} | {"Dev3.5Y C/Vol/Shp/DD/Clm":29s} | Trn  | Swp/Day'
    print(hdr); print('-' * len(hdr))
    syn = [
        ('D1_h1_d075_a75_BrkRk5', score_raw, dict(bear_rk_thr=5, score_gap_delta=0.075, min_hold=1, bull_alpha=0.75, bull_bounds=(0.08,0.72), bear_alpha=0.75, bear_bounds=(0.08,0.72))),
        ('D2_h1_d075_a90_BrkRk5', score_raw, dict(bear_rk_thr=5, score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80))),
        ('D3_h1_d070_a75_BrkRk5', score_raw, dict(bear_rk_thr=5, score_gap_delta=0.070, min_hold=1, bull_alpha=0.75, bull_bounds=(0.08,0.72), bear_alpha=0.75, bear_bounds=(0.08,0.72))),
        ('D4_h1_d070_a90_BrkRk5', score_raw, dict(bear_rk_thr=5, score_gap_delta=0.070, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80))),
        ('D5_LO_h1_d075_a90_BrkRk5', score_lo, dict(bear_rk_thr=5, score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80))),
        ('D6_h1_d075_a90_BrkRk4', score_raw, dict(bear_rk_thr=4, score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80))),
        ('D7_h1_d075_a90_BrkRk6', score_raw, dict(bear_rk_thr=6, score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80))),
        ('D8_h1_d075_a90_BrkRk5_VT34', score_raw, dict(bear_rk_thr=5, score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), vt_target=0.34)),
        ('D9_h1_d075_a90_BrkRk5_VT38', score_raw, dict(bear_rk_thr=5, score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), vt_target=0.38)),
        ('D10_h1_d075_a90_BrkRk5_VT42', score_raw, dict(bear_rk_thr=5, score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), vt_target=0.42)),
        ('D11_h1_d070_a90_BrkRk5_VT38', score_raw, dict(bear_rk_thr=5, score_gap_delta=0.070, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), vt_target=0.38)),
        ('D12_h1_d075_a75_BrkRk5_VT38', score_raw, dict(bear_rk_thr=5, score_gap_delta=0.075, min_hold=1, bull_alpha=0.75, bull_bounds=(0.08,0.72), bear_alpha=0.75, bear_bounds=(0.08,0.72), vt_target=0.38)),
    ]
    for name, sm, kw in syn:
        nv, trn, eq, sw, swd = simulate_v6b(adj, adj_open, feat, sm, elig, **kw)
        fmt_row(name, nv, rf, trn, eq, sw, swd)

    print('\n=== 7-START-DATE INVARIANCE AUDIT (DEV ONLY) ===')
    for lbl, kw in [
        ('D1_h1_d075_a75_BrkRk5', dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.75, bull_bounds=(0.08,0.72), bear_alpha=0.75, bear_bounds=(0.08,0.72), bear_break_exit='s20_rk5')),
        ('D2_h1_d075_a90_BrkRk5', dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), bear_break_exit='s20_rk5')),
        ('D4_h1_d070_a90_BrkRk5', dict(score_gap_delta=0.070, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), bear_break_exit='s20_rk5')),
        ('D9_h1_d075_a90_BrkRk5_VT38', dict(score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80), bear_break_exit='s20_rk5', vt_target=0.38)),
    ]:
        start_date_audit_v6(adj, adj_open, feat, score_raw, elig, rf, kw, lbl)


if __name__ == '__main__':
    main()
