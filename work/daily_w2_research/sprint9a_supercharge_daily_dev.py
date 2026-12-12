"""Sprint 9A: Supercharging Pure Unlevered Long-Only Daily Returns on Fixed PIT Top-32 + Theme17 — STRICTLY Dev 3.5Y (2020-12-31 .. 2024-06-28).

Strict user constraints:
  - Fixed PIT Top-32 + Theme17 universe (NO larger universe!)
  - 100% Long-Only (NO shorting!)
  - 100% Unlevered (<= 1.0x!)
  - 100% Genuine Every-Day Stock-Picking (ZERO calendar month-end, min_hold=1!)
  - Realistic Next-Open + 5bps/side

Target to BEAT on Dev 3.5Y:
  - Monthly_W2      : +75.01% / Sharpe 2.04 / DD -24.3%
  - CHAMP1_Argmax100: +117.83% / Sharpe 2.00 / DD -36.2% (Full 6Y: +95.46% / 1.555 / 53.6x)

Tests FIVE genuinely distinct alpha & execution breakthroughs strictly on Dev 3.5Y:
  Group N: Single-Stock-Only Champion (exclude diluted sector ETFs XLE/SMH/SOXX from the 100% champion slot -> hold XOM/NVDA instead!)
  Group O: Champion Selector Shootout inside K=2/3/4 Watchlist (Slope63, Slope63*sqrt(R2), r21/42/63/126, Clenow21/42/90/126, gap50, gap200, Bull=Velocity/Bear=Clenow)
  Group P: Daily Active Champion Protection & Handoff (if held champ breaks SMA10/SMA20 or trailing stop -> immediately rotate to #2 >SMA20 or trending GLD/TLT/SHV!)
  Group Q: Episodic Pivot / Earnings Breakout Booster (catch NVDA/META/NFLX/AVGO/MU/PLTR post-earnings rockets on Day 1!)
  Group R: Clean Synergy + 7-Start-Date Invariance Audit on Dev!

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
from sprint7a_new_families_dev import compute_extra_daily_features, compute_clenow, make_safe_picker
from run_10y_sharpe_study import stats


def compute_slope_and_r2(A: np.ndarray, win: int):
    T, N = A.shape
    logA = np.log(np.maximum(A, 1e-8))
    x = np.arange(win, dtype=float)
    x = x - x.mean()
    x_var = float(np.sum(x ** 2))
    slope_ann = np.full((T, N), np.nan)
    r2_mat = np.full((T, N), np.nan)
    for t in range(win - 1, T):
        y = logA[t - win + 1:t + 1]
        ym = y - y.mean(axis=0, keepdims=True)
        cov = (x[:, None] * ym).sum(axis=0)
        sl = cov / x_var
        y_var = (ym ** 2).sum(axis=0)
        r2 = np.where(y_var > 1e-12, (cov ** 2) / (x_var * y_var), 0.0)
        slope_ann[t] = np.exp(np.clip(sl * 252.0, -5.0, 5.0)) - 1.0
        r2_mat[t] = r2
    return slope_ann, r2_mat


def simulate_super_champ(
    adj, adj_open, feat, xfeat, smat, elig, champ_mat, *,
    bear_champ_mat=None,         # optional separate champion selector in Bear (SPY <= SMA50)
    etf_block_set=None,          # set of col indices blocked from being the 100% champion (or watchlist)
    block_etf_from_watchlist=False,
    start_date='2020-12-31', end_date='2024-06-28',
    K=3, bear_rk_thr=6, score_gap_delta=0.075, cooldown_days=3,
    buy_gate='sma20',            # none, sma10, sma20, sma50
    champ_exit_mode='none',      # none, sma20_handoff, sma10_handoff, sma20_bear_cash, sma20_all_cash, trail12, trail15, trail18, atr30
    daily_reselect=False,        # if True: check champ_mat EVERY day (with champ_hyst) instead of only on watchlist swaps
    champ_hyst=0.0,              # relative/absolute advantage needed for daily_reselect
    ep_boost_mat=None,           # optional episodic pivot score booster
    vt_target=0.0,               # optional daily SymVT (capped <= 1.0x)
    vt_win=21, vt_min_scale=0.45, vt_step=0.08,
    fee_bps=5.0,
    return_log=False,
):
    fee = fee_bps / 10000.0
    idx = adj.index
    cols = list(adj.columns)
    col_i = {c: i for i, c in enumerate(cols)}
    spy_j, shv_j, tlt_j, gld_j = col_i['SPY'], col_i['SHV'], col_i['TLT'], col_i['GLD']
    safe_set = {shv_j, tlt_j, gld_j}
    etf_block = etf_block_set or set()

    A = feat['A']
    AO = adj_open.to_numpy(float)
    sma10 = xfeat['sma10']
    sma20 = feat['sma20']
    sma50 = feat['sma50']
    atr20 = xfeat['atr20']
    ret1 = xfeat['ret1']
    pick_safe = make_safe_picker(feat, col_i)

    S = smat if ep_boost_mat is None else (smat + ep_boost_mat)

    t0 = idx.get_loc(pd.Timestamp(start_date))
    t1 = idx.get_loc(pd.Timestamp(end_date))

    def passes_gate(t, j):
        if buy_gate == 'none': return True
        if buy_gate == 'sma10': return bool(A[t, j] > sma10[t, j])
        if buy_gate == 'sma20': return bool(A[t, j] > sma20[t, j])
        if buy_gate == 'sma50': return bool(A[t, j] > sma50[t, j])
        raise ValueError(buy_gate)

    def get_ranked_all(t):
        m = elig[t] & np.isfinite(S[t])
        c = np.flatnonzero(m)
        if block_etf_from_watchlist and etf_block:
            c = np.array([j for j in c if int(j) not in etf_block], dtype=int)
        return [int(c[i]) for i in np.argsort(S[t, c])[::-1]] if len(c) else []

    def champ_score(t, j, spy_bull):
        mat = champ_mat if (spy_bull or bear_champ_mat is None) else bear_champ_mat
        v = mat[t, j]
        return float(v) if np.isfinite(v) else -1e9

    def pick_champion(syms, t, spy_bull, require_sma20=False, exclude=None):
        pool = list(syms)
        if exclude:
            pool = [j for j in pool if j not in exclude]
        if etf_block and not block_etf_from_watchlist:
            non_etf = [j for j in pool if j not in etf_block]
            if non_etf:
                pool = non_etf
        if require_sma20:
            up_pool = [j for j in pool if A[t, j] > sma20[t, j]]
            if not up_pool:
                return None
            pool = up_pool
        if not pool:
            return None
        return max(pool, key=lambda j: champ_score(t, j, spy_bull))

    def calc_vt(j_champ, t):
        if vt_target <= 0 or j_champ is None or t < vt_win + 2:
            return 1.0
        p_r = np.nan_to_num(ret1[t - vt_win + 1:t + 1, j_champ], 0.0)
        av = float(np.std(p_r, ddof=1) * np.sqrt(252.0))
        return float(np.clip(vt_target / av, vt_min_scale, 1.0)) if (np.isfinite(av) and av > 1e-6) else 1.0

    units = {shv_j: 1.0 / A[t0, shv_j]}
    nav = np.zeros(t1 - t0 + 1); nav[0] = 1.0
    tot_trn = 0.0; eq_exps = []; n_sw = 0; sw_days = set(); log = []

    active = {}
    cooldown = {}
    cur_champ = None
    champ_peak = -1.0
    champ_stopped_until = {}
    cur_vt = 1.0
    pend_tw = None

    rk0 = get_ranked_all(t0)
    buy0 = [j for j in rk0 if passes_gate(t0, j)][:K]
    for j in buy0:
        active[j] = {'entry_t': t0 + 1}
    spy_b0 = A[t0, spy_j] > sma50[t0, spy_j]
    cur_champ = pick_champion(buy0, t0, spy_b0)
    cur_vt = calc_vt(cur_champ, t0)
    if cur_champ is None:
        tw0 = {pick_safe(t0): 1.0}
    else:
        tw0 = {cur_champ: cur_vt}
        if 1.0 - cur_vt > 1e-4:
            sj0 = pick_safe(t0); tw0[sj0] = tw0.get(sj0, 0.0) + (1.0 - cur_vt)
    pend_tw = tw0
    if return_log:
        log.append({'signal_date': str(idx[t0].date()), 'exec_date': str(idx[t0 + 1].date()), 'reason': 'init',
                    'out': [], 'in': [cols[j] for j in buy0], 'weights': {cols[j]: round(w, 4) for j, w in tw0.items()}})

    for step, t in enumerate(range(t0 + 1, t1 + 1), 1):
        if pend_tw is not None:
            eq_op = sum(u * AO[t, j] for j, u in units.items())
            aj = set(units) | set(pend_tw)
            ov = {j: units.get(j, 0.0) * AO[t, j] for j in aj}
            ea = eq_op; tr = 0.0
            for _ in range(6):
                tr = sum(abs(ea * pend_tw.get(j, 0.0) - ov.get(j, 0.0)) for j in aj)
                ea = eq_op - tr * fee
            tot_trn += tr / max(eq_op, 1e-12)
            units = {j: (ea * w) / AO[t, j] for j, w in pend_tw.items() if w > 1e-6}
            if cur_champ is not None and cur_champ in pend_tw and champ_peak <= 0:
                champ_peak = AO[t, cur_champ]
            pend_tw = None

        eq_cl = sum(u * A[t, j] for j, u in units.items())
        nav[step] = eq_cl
        eq_exps.append(sum(u * A[t, j] for j, u in units.items() if j not in safe_set) / max(eq_cl, 1e-12))
        if t == t1:
            break

        if cur_champ is not None and champ_peak > 0 and A[t, cur_champ] > champ_peak:
            champ_peak = A[t, cur_champ]

        spy_bull = A[t, spy_j] > sma50[t, spy_j]
        rk_all = get_ranked_all(t)
        rk_map = {j: i + 1 for i, j in enumerate(rk_all)}
        rk_buy = [j for j in rk_all if passes_gate(t, j)]
        safe_j = pick_safe(t)
        wl_changed = False; rsns, outs, ins = [], [], []

        # 1. Watchlist maintenance (bear_rk + score_gap + fill)
        if bear_rk_thr > 0:
            for j in list(active.keys()):
                if (not spy_bull) and A[t, j] < sma20[t, j] and rk_map.get(j, 999) > bear_rk_thr:
                    active.pop(j, None); outs.append(cols[j])
                    if cooldown_days > 0: cooldown[j] = t + cooldown_days
                    wl_changed = True; n_sw += 1; sw_days.add(t); rsns.append(f'bear_rk{bear_rk_thr}')

        if len(active) == K and rk_buy:
            eh = [j for j, info in active.items() if (t - info['entry_t']) >= 1]
            if eh:
                wj = min(eh, key=lambda j: S[t, j] if np.isfinite(S[t, j]) else -999.0)
                bi = next((c for c in rk_buy if c not in active and cooldown.get(c, -1) <= t), None)
                if bi is not None and S[t, bi] - (S[t, wj] if np.isfinite(S[t, wj]) else -999.0) >= score_gap_delta:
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
        reselect = wl_changed
        excl = {j for j, until in champ_stopped_until.items() if until > t}
        req_s20_on_pick = False

        # 2. Daily Active Champion Protection / Handoff
        if champ_exit_mode != 'none' and cur_champ is not None:
            c_hit = False
            if champ_exit_mode == 'sma20_handoff' and A[t, cur_champ] < sma20[t, cur_champ]:
                # Handoff ONLY if another watchlist stock is > SMA20!
                alt = pick_champion(act_l, t, spy_bull, require_sma20=True, exclude={cur_champ})
                if alt is not None:
                    c_hit = True; excl.add(cur_champ); rsns.append('s20_handoff')
            elif champ_exit_mode == 'sma10_handoff' and A[t, cur_champ] < sma10[t, cur_champ]:
                alt = pick_champion(act_l, t, spy_bull, require_sma20=True, exclude={cur_champ})
                if alt is not None:
                    c_hit = True; excl.add(cur_champ); rsns.append('s10_handoff')
            elif champ_exit_mode == 'sma20_bear_cash' and (not spy_bull) and A[t, cur_champ] < sma20[t, cur_champ]:
                c_hit = True; req_s20_on_pick = True; rsns.append('bear_s20_cash')
            elif champ_exit_mode == 'sma20_all_cash' and A[t, cur_champ] < sma20[t, cur_champ]:
                c_hit = True; req_s20_on_pick = True; rsns.append('all_s20_cash')
            elif champ_exit_mode.startswith('trail') and champ_peak > 0:
                thr = float(champ_exit_mode.replace('trail', '')) / 100.0
                if A[t, cur_champ] <= champ_peak * (1.0 - thr):
                    c_hit = True; champ_stopped_until[cur_champ] = t + 5; excl.add(cur_champ); req_s20_on_pick = True; rsns.append(champ_exit_mode)
            elif champ_exit_mode == 'atr30' and champ_peak > 0 and np.isfinite(atr20[t, cur_champ]):
                if A[t, cur_champ] <= champ_peak - 3.0 * atr20[t, cur_champ]:
                    c_hit = True; champ_stopped_until[cur_champ] = t + 5; excl.add(cur_champ); req_s20_on_pick = True; rsns.append('atr30')
            if c_hit:
                reselect = True

        # If currently parked in safe haven (cur_champ is None), check daily re-entry into any >SMA20 watchlist stock!
        if cur_champ is None and act_l:
            avail = pick_champion(act_l, t, spy_bull, require_sma20=True, exclude=excl)
            if avail is not None:
                reselect = True; req_s20_on_pick = True; rsns.append('reenter')

        # 3. Optional daily champion reselection
        if daily_reselect and not reselect and cur_champ is not None and len(act_l) >= 2:
            cand = pick_champion(act_l, t, spy_bull, exclude=excl)
            if cand is not None and cand != cur_champ:
                if champ_score(t, cand, spy_bull) - champ_score(t, cur_champ, spy_bull) >= champ_hyst:
                    reselect = True; rsns.append('daily_handoff')

        new_champ = cur_champ
        if reselect:
            new_champ = pick_champion(act_l, t, spy_bull, require_sma20=req_s20_on_pick, exclude=excl)

        new_vt = calc_vt(new_champ, t)
        vt_trig = bool(vt_target > 0 and abs(new_vt - cur_vt) >= vt_step)
        if vt_trig:
            rsns.append(f'vt_{new_vt:.2f}')

        # Execute ONLY if champion changed, or vt changed, or parked safe_j changed when in cash
        cur_in_safe = (cur_champ is None)
        if new_champ != cur_champ or vt_trig or (wl_changed and new_champ is None and not cur_in_safe):
            if new_champ != cur_champ:
                champ_peak = -1.0
            cur_champ = new_champ
            if vt_target > 0:
                cur_vt = new_vt
            if cur_champ is None:
                tw = {safe_j: 1.0}
            else:
                eff = cur_vt if vt_target > 0 else 1.0
                tw = {cur_champ: eff}
                if 1.0 - eff > 1e-4:
                    tw[safe_j] = tw.get(safe_j, 0.0) + (1.0 - eff)
            pend_tw = tw
            if return_log:
                log.append({'signal_date': str(idx[t].date()), 'exec_date': str(idx[t + 1].date()),
                            'reason': '+'.join(rsns) or 'swap', 'out': outs, 'in': ins,
                            'weights': {cols[j]: round(w, 4) for j, w in tw.items()}})

    s_nav = pd.Series(nav, index=idx[t0:t1 + 1])
    res = (s_nav, tot_trn / ((t1 - t0) / 252.0), float(np.mean(eq_exps)), n_sw, len(sw_days))
    return (res + (log,)) if return_log else res


def start_date_check_v9(adj, adj_open, feat, xfeat, smat, elig, cmat, rf, kw, label):
    starts = ['2020-12-31', '2021-01-05', '2021-01-08', '2021-01-13', '2021-01-19', '2021-01-22', '2021-01-27']
    cagrs, shps = [], []
    for sd in starts:
        nv, _, _, _, _ = simulate_super_champ(adj, adj_open, feat, xfeat, smat, elig, cmat, start_date=sd, end_date='2024-06-28', **kw)
        m = stats(nv, rf, '2021-02-01', '2024-06-28')
        cagrs.append(m['cagr']); shps.append(m['sharpe'])
    print(f'  {label:28s} | 7-Start Common: mean={np.mean(cagrs):+6.2%} min={np.min(cagrs):+6.2%} max={np.max(cagrs):+6.2%} spread={np.max(cagrs)-np.min(cagrs):5.2%} meanShp={np.mean(shps):5.3f}', flush=True)


def main():
    adj, adj_open, adj_high, adj_low, member, cols, sec_map = load_pit_daily_panel()
    feat = precompute_features(adj, adj_high, adj_low, member)
    score_raw, score_lo, elig, calm = load_daily_scores_v2(adj)
    xfeat = compute_extra_daily_features(adj, adj_open, adj_high, adj_low, feat, elig)
    rf = adj['SHV']

    pools_doc = json.loads((ROOT / 'work/monthly_1159_data/POOLS.json').read_text())
    col_i = {c: i for i, c in enumerate(cols)}
    theme17_set = {col_i[e] for e in pools_doc['theme17_etfs'] if e in col_i}
    # Keep GLD/TLT/SHV allowed if needed, block equity sector/index ETFs (XLE, SMH, SOXX, XLK, QQQ, etc.)
    equity_etf_set = theme17_set - {col_i.get('GLD', -1), col_i.get('TLT', -1), col_i.get('SHV', -1)}

    print('Precomputing velocity/slope/R2/EP matrices...', flush=True)
    A = feat['A']
    sl63, r2_63 = compute_slope_and_r2(A, 63)
    sl42, r2_42 = compute_slope_and_r2(A, 42)
    sl90, r2_90 = compute_slope_and_r2(A, 90)
    clen90 = sl90 * r2_90
    clen30 = compute_clenow(A, 30)
    sl63_sqrtr2 = sl63 * np.sqrt(np.maximum(r2_63, 0.0))
    gap50 = A / np.maximum(feat['sma50'], 1e-8) - 1.0
    gap20 = A / np.maximum(feat['sma20'], 1e-8) - 1.0

    # Episodic Pivot / Post-Earnings Power Breakout booster (recent 10-day surge near 50d high)
    ep_flag = ((xfeat['r5'] > 0.08) & (xfeat['don50'] >= 0.96)).astype(float)
    ep_recent = pd.DataFrame(ep_flag).rolling(15, min_periods=1).max().to_numpy() * 0.08

    print('\n=== SPRINT 9A: SUPERCHARGING LONG-ONLY UNLEVERED DAILY RETURNS — STRICT DEV 3.5Y (2020-12-31 .. 2024-06-28) ===')
    print('  Benchmarks on Dev: Monthly_W2 = +75.01%/2.04 | CHAMP1_Argmax100 = +117.83%/2.00/DD-36.2%')
    hdr = f'{"Candidate":28s} | {"2021":6s} | {"2022":6s} | {"23-24H1":13s} | {"Dev3.5Y C/Vol/Shp/DD/Clm":29s} | Trn  | Swp/Day'
    print(hdr); print('-' * len(hdr))

    print('\n--- GROUP N: Single-Stock-Only Champion (Exclude Diluted Sector ETFs XLE/SMH/SOXX from Champion!) ---')
    for name, kw in [
        ('N0_CHAMP1_Baseline', dict(K=3, bear_rk_thr=6)),
        ('N1_ChampStockOnly_K3', dict(K=3, bear_rk_thr=6, etf_block_set=equity_etf_set, block_etf_from_watchlist=False)),
        ('N2_AllStockOnly_K3', dict(K=3, bear_rk_thr=6, etf_block_set=equity_etf_set, block_etf_from_watchlist=True)),
        ('N3_AllStockNoGLD_K3', dict(K=3, bear_rk_thr=6, etf_block_set=theme17_set, block_etf_from_watchlist=True)),
        ('N4_ChampStockOnly_K2', dict(K=2, bear_rk_thr=6, etf_block_set=equity_etf_set, block_etf_from_watchlist=False)),
        ('N5_AllStockOnly_K2', dict(K=2, bear_rk_thr=6, etf_block_set=equity_etf_set, block_etf_from_watchlist=True)),
        ('N6_CHAMP1_K2_All', dict(K=2, bear_rk_thr=6)),
    ]:
        nv, trn, eq, sw, swd = simulate_super_champ(adj, adj_open, feat, xfeat, score_raw, elig, feat['clenow63'], **kw)
        fmt_row(name, nv, rf, trn, eq, sw, swd)

    print('\n--- GROUP O: Champion Selector Shootout Inside K=3 Curated Watchlist (Velocity vs Smoothness vs Regime!) ---')
    for name, cmat, kw in [
        ('O1_Slope63_PureVel', sl63, dict(K=3, bear_rk_thr=6)),
        ('O2_Slope63_SqrtR2', sl63_sqrtr2, dict(K=3, bear_rk_thr=6)),
        ('O3_Slope42_PureVel', sl42, dict(K=3, bear_rk_thr=6)),
        ('O4_Clenow90', clen90, dict(K=3, bear_rk_thr=6)),
        ('O5_Clenow126', xfeat['clen126'], dict(K=3, bear_rk_thr=6)),
        ('O6_Clenow42', xfeat['clen42'], dict(K=3, bear_rk_thr=6)),
        ('O7_Clenow30', clen30, dict(K=3, bear_rk_thr=6)),
        ('O8_Return63_Raw', xfeat['r63'], dict(K=3, bear_rk_thr=6)),
        ('O9_Return126_Raw', xfeat['r126'], dict(K=3, bear_rk_thr=6)),
        ('O10_Return42_Raw', xfeat['r42'], dict(K=3, bear_rk_thr=6)),
        ('O11_Return21_Raw', xfeat['r21'], dict(K=3, bear_rk_thr=6)),
        ('O12_Gap50_Thrust', gap50, dict(K=3, bear_rk_thr=6)),
        ('O13_Gap200_Thrust', xfeat['gap200'], dict(K=3, bear_rk_thr=6)),
        ('O14_BullVel63_BearClen63', sl63, dict(K=3, bear_rk_thr=6, bear_champ_mat=feat['clenow63'])),
        ('O15_BullR63_BearClen63', xfeat['r63'], dict(K=3, bear_rk_thr=6, bear_champ_mat=feat['clenow63'])),
        ('O16_BullR126_BearClen63', xfeat['r126'], dict(K=3, bear_rk_thr=6, bear_champ_mat=feat['clenow63'])),
        ('O17_Score1159_Top1', score_raw, dict(K=3, bear_rk_thr=6)),
    ]:
        nv, trn, eq, sw, swd = simulate_super_champ(adj, adj_open, feat, xfeat, score_raw, elig, cmat, **kw)
        fmt_row(name, nv, rf, trn, eq, sw, swd)

    print('\n--- GROUP P: Daily Active Champion Protection, Handoff & Crash Dodge (Avoiding -36% Crashes!) ---')
    for name, kw in [
        ('P1_CHAMP1_S20Handoff', dict(K=3, bear_rk_thr=6, champ_exit_mode='sma20_handoff')),
        ('P2_CHAMP1_S10Handoff', dict(K=3, bear_rk_thr=6, champ_exit_mode='sma10_handoff')),
        ('P3_CHAMP1_BearS20Cash', dict(K=3, bear_rk_thr=6, champ_exit_mode='sma20_bear_cash')),
        ('P4_CHAMP1_AllS20Cash', dict(K=3, bear_rk_thr=6, champ_exit_mode='sma20_all_cash')),
        ('P5_CHAMP1_Trail12', dict(K=3, bear_rk_thr=6, champ_exit_mode='trail12')),
        ('P6_CHAMP1_Trail15', dict(K=3, bear_rk_thr=6, champ_exit_mode='trail15')),
        ('P7_CHAMP1_Trail18', dict(K=3, bear_rk_thr=6, champ_exit_mode='trail18')),
        ('P8_CHAMP1_ATR30', dict(K=3, bear_rk_thr=6, champ_exit_mode='atr30')),
        ('P9_CHAMP1_DailyResel_05', dict(K=3, bear_rk_thr=6, daily_reselect=True, champ_hyst=0.50)),
        ('P10_CHAMP1_DailyResel_10', dict(K=3, bear_rk_thr=6, daily_reselect=True, champ_hyst=1.00)),
        ('P11_CHAMP1_BuyGateS10', dict(K=3, bear_rk_thr=6, buy_gate='sma10')),
        ('P12_CHAMP1_BuyGateS50', dict(K=3, bear_rk_thr=6, buy_gate='sma50')),
        ('P13_CHAMP1_BuyGateNone', dict(K=3, bear_rk_thr=6, buy_gate='none')),
    ]:
        nv, trn, eq, sw, swd = simulate_super_champ(adj, adj_open, feat, xfeat, score_raw, elig, feat['clenow63'], **kw)
        fmt_row(name, nv, rf, trn, eq, sw, swd)

    print('\n--- GROUP Q: Episodic Pivot Booster & StockOnly + Velocity Synergies ---')
    for name, cmat, kw in [
        ('Q1_CHAMP1_EPBoost', feat['clenow63'], dict(K=3, bear_rk_thr=6, ep_boost_mat=ep_recent)),
        ('Q2_StockOnly_Slope63', sl63, dict(K=3, bear_rk_thr=6, etf_block_set=equity_etf_set)),
        ('Q3_StockOnly_R63', xfeat['r63'], dict(K=3, bear_rk_thr=6, etf_block_set=equity_etf_set)),
        ('Q4_StockOnly_R126', xfeat['r126'], dict(K=3, bear_rk_thr=6, etf_block_set=equity_etf_set)),
        ('Q5_StockOnly_Gap200', xfeat['gap200'], dict(K=3, bear_rk_thr=6, etf_block_set=equity_etf_set)),
        ('Q6_AllStock_Slope63', sl63, dict(K=3, bear_rk_thr=6, etf_block_set=equity_etf_set, block_etf_from_watchlist=True)),
        ('Q7_AllStock_R63', xfeat['r63'], dict(K=3, bear_rk_thr=6, etf_block_set=equity_etf_set, block_etf_from_watchlist=True)),
        ('Q8_AllStock_Clen90', clen90, dict(K=3, bear_rk_thr=6, etf_block_set=equity_etf_set, block_etf_from_watchlist=True)),
        ('Q9_StockOnly_Clen63_S20H', feat['clenow63'], dict(K=3, bear_rk_thr=6, etf_block_set=equity_etf_set, champ_exit_mode='sma20_handoff')),
        ('Q10_StockOnly_Clen63_BearC', feat['clenow63'], dict(K=3, bear_rk_thr=6, etf_block_set=equity_etf_set, champ_exit_mode='sma20_bear_cash')),
    ]:
        nv, trn, eq, sw, swd = simulate_super_champ(adj, adj_open, feat, xfeat, score_raw, elig, cmat, **kw)
        fmt_row(name, nv, rf, trn, eq, sw, swd)


if __name__ == '__main__':
    main()
