"""Sprint 9B: Dev-Only Refinement, Crash-Guard Check, 2D Plateau & 7-Start-Date Invariance Audit (2020-12-31 .. 2024-06-28).

Builds directly on Sprint 9A's breakthrough discoveries (O1 Slope63 +123.35%/2.049, O14 BullVel63/BearClen63 +126.25%/2.080,
O4 Clenow90 +121.0% in 2022, O13 Gap200 +196.1% in 23-24H1):
  1. Test BullVel63 + BearClen90, Slope horizon smoothness (50/63/75/90), Bull=(Slope63+Gap200)/Bear=Clen90,
     and StockOnly-in-Bull + All-in-Bear!
  2. Test ZERO-whipsaw Systemic Bear Crash Guard: ONLY step to trending GLD/TLT/SHV when SPY <= SMA50 AND
     ALL 3 watchlist stocks have Clenow63 < 0 (or ALL 3 < SMA50) — never fires during 2022 energy bull!
  3. Verify full 2D (bear_rk x delta) plateau + 7-Start-Date Invariance strictly on Dev 3.5Y!

ZERO data after 2024-06-28 is touched!
"""
from __future__ import annotations

import json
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
from sprint7a_new_families_dev import compute_extra_daily_features, make_safe_picker
from sprint9a_supercharge_daily_dev import compute_slope_and_r2
from run_10y_sharpe_study import stats


def simulate_v9b(
    adj, adj_open, feat, xfeat, smat, elig, bull_cmat, *,
    bear_cmat=None,
    etf_block_bull=None,          # optional: block equity sector ETFs in Bull ONLY (keep XLE allowed in Bear!)
    etf_block_all=None,
    start_date='2020-12-31', end_date='2024-06-28',
    K=3, bear_rk_thr=6, score_gap_delta=0.075, cooldown_days=3,
    systemic_guard='none',        # none, all_clen_neg, all_sma50_neg, champ_clen_neg_bear, champ_sma50_neg_bear
    vt_target=0.0, vt_win=21, vt_min_scale=0.45, vt_step=0.08,
    fee_bps=5.0,
    return_log=False,
):
    fee = fee_bps / 10000.0
    idx = adj.index
    cols = list(adj.columns)
    col_i = {c: i for i, c in enumerate(cols)}
    spy_j, shv_j, tlt_j, gld_j = col_i['SPY'], col_i['SHV'], col_i['TLT'], col_i['GLD']
    safe_set = {shv_j, tlt_j, gld_j}
    etf_bull = etf_block_bull or set()
    etf_all = etf_block_all or set()

    A = feat['A']; AO = adj_open.to_numpy(float)
    sma20 = feat['sma20']; sma50 = feat['sma50']
    clen63 = feat['clenow63']
    ret1 = xfeat['ret1']
    pick_safe = make_safe_picker(feat, col_i)

    t0 = idx.get_loc(pd.Timestamp(start_date))
    t1 = idx.get_loc(pd.Timestamp(end_date))

    def get_ranked_all(t):
        m = elig[t] & np.isfinite(smat[t]); c = np.flatnonzero(m)
        return [int(c[i]) for i in np.argsort(smat[t, c])[::-1]] if len(c) else []

    def cscore(t, j, spy_bull):
        mat = bull_cmat if (spy_bull or bear_cmat is None) else bear_cmat
        v = mat[t, j]
        return float(v) if np.isfinite(v) else -1e9

    def pick_champ(syms, t, spy_bull):
        pool = list(syms)
        blk = etf_all | (etf_bull if spy_bull else set())
        if blk:
            non_e = [j for j in pool if j not in blk]
            if non_e:
                pool = non_e
        if not pool:
            return None
        return max(pool, key=lambda j: cscore(t, j, spy_bull))

    def guard_triggered(syms, cur_c, t, spy_bull) -> bool:
        if systemic_guard == 'none' or spy_bull or not syms:
            return False
        if systemic_guard == 'all_clen_neg':
            return all((not np.isfinite(clen63[t, j])) or clen63[t, j] < 0.0 for j in syms)
        if systemic_guard == 'all_sma50_neg':
            return all(A[t, j] < sma50[t, j] for j in syms)
        if systemic_guard == 'champ_clen_neg_bear':
            return cur_c is not None and ((not np.isfinite(clen63[t, cur_c])) or clen63[t, cur_c] < 0.0)
        if systemic_guard == 'champ_sma50_neg_bear':
            return cur_c is not None and (A[t, cur_c] < sma50[t, cur_c])
        raise ValueError(systemic_guard)

    def calc_vt(j_c, t):
        if vt_target <= 0 or j_c is None or t < vt_win + 2:
            return 1.0
        p_r = np.nan_to_num(ret1[t - vt_win + 1:t + 1, j_c], 0.0)
        av = float(np.std(p_r, ddof=1) * np.sqrt(252.0))
        return float(np.clip(vt_target / av, vt_min_scale, 1.0)) if (np.isfinite(av) and av > 1e-6) else 1.0

    units = {shv_j: 1.0 / A[t0, shv_j]}
    nav = np.zeros(t1 - t0 + 1); nav[0] = 1.0
    tot_trn = 0.0; eq_exps = []; n_sw = 0; sw_days = set(); log = []
    active = {}; cooldown = {}
    cur_champ = None; cur_parked = False; cur_safe = shv_j; cur_vt = 1.0
    pend_tw = None

    rk0 = get_ranked_all(t0)
    buy0 = [j for j in rk0 if A[t0, j] > sma20[t0, j]][:K]
    for j in buy0: active[j] = {'entry_t': t0 + 1}
    sb0 = A[t0, spy_j] > sma50[t0, spy_j]
    cur_champ = pick_champ(buy0, t0, sb0)
    cur_parked = guard_triggered(buy0, cur_champ, t0, sb0) or (cur_champ is None)
    cur_safe = pick_safe(t0)
    cur_vt = calc_vt(cur_champ, t0)
    if cur_parked:
        tw0 = {cur_safe: 1.0}
    else:
        tw0 = {cur_champ: cur_vt}
        if 1.0 - cur_vt > 1e-4: tw0[cur_safe] = tw0.get(cur_safe, 0.0) + (1.0 - cur_vt)
    pend_tw = tw0
    if return_log:
        log.append({'signal_date': str(idx[t0].date()), 'exec_date': str(idx[t0 + 1].date()), 'reason': 'init',
                    'out': [], 'in': [cols[j] for j in buy0], 'weights': {cols[j]: round(w, 4) for j, w in tw0.items()}})

    for step, t in enumerate(range(t0 + 1, t1 + 1), 1):
        if pend_tw is not None:
            eq_op = sum(u * AO[t, j] for j, u in units.items())
            aj = set(units) | set(pend_tw); ov = {j: units.get(j, 0.0) * AO[t, j] for j in aj}
            ea = eq_op; tr = 0.0
            for _ in range(6):
                tr = sum(abs(ea * pend_tw.get(j, 0.0) - ov.get(j, 0.0)) for j in aj); ea = eq_op - tr * fee
            tot_trn += tr / max(eq_op, 1e-12)
            units = {j: (ea * w) / AO[t, j] for j, w in pend_tw.items() if w > 1e-6}
            pend_tw = None

        eq_cl = sum(u * A[t, j] for j, u in units.items())
        nav[step] = eq_cl
        eq_exps.append(sum(u * A[t, j] for j, u in units.items() if j not in safe_set) / max(eq_cl, 1e-12))
        if t == t1: break

        spy_bull = A[t, spy_j] > sma50[t, spy_j]
        rk_all = get_ranked_all(t); rk_map = {j: i + 1 for i, j in enumerate(rk_all)}
        rk_buy = [j for j in rk_all if A[t, j] > sma20[t, j]]
        safe_j = pick_safe(t)
        wl_changed = False; rsns, outs, ins = [], [], []

        if bear_rk_thr > 0:
            for j in list(active.keys()):
                if (not spy_bull) and A[t, j] < sma20[t, j] and rk_map.get(j, 999) > bear_rk_thr:
                    active.pop(j, None); outs.append(cols[j])
                    if cooldown_days > 0: cooldown[j] = t + cooldown_days
                    wl_changed = True; n_sw += 1; sw_days.add(t); rsns.append(f'bear_rk{bear_rk_thr}')

        if len(active) == K and rk_buy:
            eh = [j for j, info in active.items() if (t - info['entry_t']) >= 1]
            if eh:
                wj = min(eh, key=lambda j: smat[t, j] if np.isfinite(smat[t, j]) else -999.0)
                bi = next((c for c in rk_buy if c not in active and cooldown.get(c, -1) <= t), None)
                if bi is not None and smat[t, bi] - (smat[t, wj] if np.isfinite(smat[t, wj]) else -999.0) >= score_gap_delta:
                    active.pop(wj, None); outs.append(cols[wj])
                    if cooldown_days > 0: cooldown[wj] = t + cooldown_days
                    active[bi] = {'entry_t': t + 1}; ins.append(cols[bi])
                    wl_changed = True; n_sw += 1; sw_days.add(t); rsns.append('score_gap')

        if len(active) < K:
            for c in rk_buy:
                if len(active) >= K: break
                if c in active or cooldown.get(c, -1) > t: continue
                active[c] = {'entry_t': t + 1}; ins.append(cols[c])
                wl_changed = True; n_sw += 1; sw_days.add(t); rsns.append('fill')

        act_l = list(active.keys())
        new_champ = pick_champ(act_l, t, spy_bull) if (wl_changed or cur_champ not in active) else cur_champ
        new_parked = guard_triggered(act_l, new_champ, t, spy_bull) or (new_champ is None)
        if new_parked != cur_parked:
            rsns.append('guard_on' if new_parked else 'guard_off')
            if not new_parked:
                new_champ = pick_champ(act_l, t, spy_bull)

        new_vt = calc_vt(new_champ, t) if not new_parked else 1.0
        vt_trig = bool((not new_parked) and vt_target > 0 and abs(new_vt - cur_vt) >= vt_step)
        if vt_trig: rsns.append(f'vt_{new_vt:.2f}')

        # Execute trade ONLY if actual target position changes!
        need_trade = (
            (new_parked != cur_parked)
            or (new_parked and safe_j != cur_safe)
            or ((not new_parked) and (new_champ != cur_champ or vt_trig))
        )
        if need_trade:
            cur_champ = new_champ
            cur_parked = new_parked
            cur_safe = safe_j
            if vt_target > 0 and not cur_parked:
                cur_vt = new_vt
            if cur_parked:
                tw = {safe_j: 1.0}
            else:
                eff = cur_vt if vt_target > 0 else 1.0
                tw = {cur_champ: eff}
                if 1.0 - eff > 1e-4: tw[safe_j] = tw.get(safe_j, 0.0) + (1.0 - eff)
            pend_tw = tw
            if return_log:
                log.append({'signal_date': str(idx[t].date()), 'exec_date': str(idx[t + 1].date()),
                            'reason': '+'.join(rsns) or 'swap', 'out': outs, 'in': ins,
                            'weights': {cols[j]: round(w, 4) for j, w in tw.items()}})

    s_nav = pd.Series(nav, index=idx[t0:t1 + 1])
    res = (s_nav, tot_trn / ((t1 - t0) / 252.0), float(np.mean(eq_exps)), n_sw, len(sw_days))
    return (res + (log,)) if return_log else res


def main():
    adj, adj_open, adj_high, adj_low, member, cols, sec_map = load_pit_daily_panel()
    feat = precompute_features(adj, adj_high, adj_low, member)
    score_raw, score_lo, elig, calm = load_daily_scores_v2(adj)
    xfeat = compute_extra_daily_features(adj, adj_open, adj_high, adj_low, feat, elig)
    rf = adj['SHV']

    pools_doc = json.loads((ROOT / 'work/monthly_1159_data/POOLS.json').read_text())
    col_i = {c: i for i, c in enumerate(cols)}
    equity_etf_set = {col_i[e] for e in pools_doc['theme17_etfs'] if e in col_i} - {col_i.get('GLD',-1), col_i.get('TLT',-1), col_i.get('SHV',-1)}

    A = feat['A']
    sl50, r2_50 = compute_slope_and_r2(A, 50)
    sl63, r2_63 = compute_slope_and_r2(A, 63)
    sl75, r2_75 = compute_slope_and_r2(A, 75)
    sl90, r2_90 = compute_slope_and_r2(A, 90)
    clen90 = sl90 * r2_90
    clen75 = sl75 * r2_75
    sl63_p025 = sl63 * (np.maximum(r2_63, 0.0) ** 0.25)
    sl63_p050 = sl63 * np.sqrt(np.maximum(r2_63, 0.0))
    # Velocity + Gap200 hybrid (both dimensionless growth multiples!)
    vel63_gap200 = sl63 + 2.0 * xfeat['gap200']
    vel63_vel90 = 0.6 * sl63 + 0.4 * sl90

    print('=== SPRINT 9B: DEV REFINEMENT, SYSTEMIC GUARD & PLATEAU AUDIT (2020-12-31 .. 2024-06-28) ===')
    print('  Benchmarks on Dev: Monthly_W2 = +75.01%/2.04 | CHAMP1 = +118.57%/2.00 | O14 = +126.25%/2.08')
    hdr = f'{"Candidate":28s} | {"2021":6s} | {"2022":6s} | {"23-24H1":13s} | {"Dev3.5Y C/Vol/Shp/DD/Clm":29s} | Trn  | Swp/Day'
    print(hdr); print('-' * len(hdr))

    tests = [
        # Horizon & exponent smoothness around Slope63
        ('S1_Slope50', sl50, dict()),
        ('S2_Slope63', sl63, dict()),
        ('S3_Slope75', sl75, dict()),
        ('S4_Slope90', sl90, dict()),
        ('S5_Slope63_R2p25', sl63_p025, dict()),
        ('S6_Slope63_R2p50', sl63_p050, dict()),
        ('S7_Vel63_Vel90_Blend', vel63_vel90, dict()),
        ('S8_Vel63_Gap200_Blend', vel63_gap200, dict()),
        # Regime-adaptive Bull=Velocity / Bear=Smooth Clenow!
        ('R1_BullSl63_BearClen63', sl63, dict(bear_cmat=feat['clenow63'])),
        ('R2_BullSl63_BearClen75', sl63, dict(bear_cmat=clen75)),
        ('R3_BullSl63_BearClen90', sl63, dict(bear_cmat=clen90)),
        ('R4_BullSl75_BearClen90', sl75, dict(bear_cmat=clen90)),
        ('R5_BullVelGap_BearClen63', vel63_gap200, dict(bear_cmat=feat['clenow63'])),
        ('R6_BullVelGap_BearClen90', vel63_gap200, dict(bear_cmat=clen90)),
        ('R7_BullSl63_BearClen90_StkB', sl63, dict(bear_cmat=clen90, etf_block_bull=equity_etf_set)),
        ('R8_BullVelGap_BearClen90_SB', vel63_gap200, dict(bear_cmat=clen90, etf_block_bull=equity_etf_set)),
        # Zero-whipsaw Systemic Bear Crash Guards (only fire when ALL 3 watchlist stocks are negative!)
        ('G1_R3_GuardAllClenNeg', sl63, dict(bear_cmat=clen90, systemic_guard='all_clen_neg')),
        ('G2_R3_GuardAllSMA50Neg', sl63, dict(bear_cmat=clen90, systemic_guard='all_sma50_neg')),
        ('G3_R3_GuardChampClenNeg', sl63, dict(bear_cmat=clen90, systemic_guard='champ_clen_neg_bear')),
        ('G4_R3_GuardChampSMA50Neg', sl63, dict(bear_cmat=clen90, systemic_guard='champ_sma50_neg_bear')),
        ('G5_R1_GuardAllClenNeg', sl63, dict(bear_cmat=feat['clenow63'], systemic_guard='all_clen_neg')),
        ('G6_R1_GuardChampClenNeg', sl63, dict(bear_cmat=feat['clenow63'], systemic_guard='champ_clen_neg_bear')),
        ('G7_S2_GuardAllClenNeg', sl63, dict(systemic_guard='all_clen_neg')),
        ('G8_R3_VT44', sl63, dict(bear_cmat=clen90, vt_target=0.44)),
        ('G9_R3_VT48', sl63, dict(bear_cmat=clen90, vt_target=0.48)),
    ]
    for name, bmat, kw in tests:
        nv, trn, eq, sw, swd = simulate_v9b(adj, adj_open, feat, xfeat, score_raw, elig, bmat, **kw)
        fmt_row(name, nv, rf, trn, eq, sw, swd)

    print('\n=== 2D PLATEAU CHECK FOR R3 (Bull=Slope63, Bear=Clenow90) ON DEV 3.5Y ===')
    deltas = [0.065, 0.070, 0.075, 0.080, 0.090]
    for rk in [0, 5, 6, 8]:
        cells = []
        for d in deltas:
            nv, _, _, _, _ = simulate_v9b(adj, adj_open, feat, xfeat, score_raw, elig, sl63, bear_cmat=clen90,
                                          K=3, bear_rk_thr=rk, score_gap_delta=d)
            m = stats(nv, rf, '2020-12-31', '2024-06-28')
            cells.append(f'{m["cagr"]:+6.1%}/{m["sharpe"]:4.2f}')
        print(f'  rk={rk:1d} | ' + ' | '.join(cells))

    print('\n=== 7-START-DATE INVARIANCE AUDIT ON TOP SPRINT 9B CANDIDATES (DEV ONLY) ===')
    starts = ['2020-12-31', '2021-01-05', '2021-01-08', '2021-01-13', '2021-01-19', '2021-01-22', '2021-01-27']
    for lbl, bmat, kw in [
        ('S2_Slope63', sl63, dict()),
        ('R1_BullSl63_BearClen63', sl63, dict(bear_cmat=feat['clenow63'])),
        ('R3_BullSl63_BearClen90', sl63, dict(bear_cmat=clen90)),
        ('R6_BullVelGap_BearClen90', vel63_gap200, dict(bear_cmat=clen90)),
        ('G1_R3_GuardAllClenNeg', sl63, dict(bear_cmat=clen90, systemic_guard='all_clen_neg')),
        ('G3_R3_GuardChampClenNeg', sl63, dict(bear_cmat=clen90, systemic_guard='champ_clen_neg_bear')),
    ]:
        cagrs, shps = [], []
        for sd in starts:
            nv, _, _, _, _ = simulate_v9b(adj, adj_open, feat, xfeat, score_raw, elig, bmat, start_date=sd, end_date='2024-06-28', **kw)
            m = stats(nv, rf, '2021-02-01', '2024-06-28')
            cagrs.append(m['cagr']); shps.append(m['sharpe'])
        print(f'  {lbl:28s} | 7-Start Common: mean={np.mean(cagrs):+6.2%} min={np.min(cagrs):+6.2%} max={np.max(cagrs):+6.2%} spread={np.max(cagrs)-np.min(cagrs):5.2%} meanShp={np.mean(shps):5.3f}', flush=True)


if __name__ == '__main__':
    main()
