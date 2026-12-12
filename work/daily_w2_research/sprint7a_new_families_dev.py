"""Sprint 7A: Exploring Genuinely DIFFERENT High-Return Daily Strategy Families — STRICTLY Dev 3.5Y (2020-12-31 .. 2024-06-28).

All strategies are:
  - 100% genuine every-day stock-picking (ZERO calendar month-end anchor!)
  - 100% unlevered (<= 1.0x gross exposure)
  - Strictly causal Next-Open + 5bps/side transaction cost
  - Zero survivorship bias (PIT Top-32 + Theme17)

Tests FOUR completely distinct strategy families head-to-head on Dev 3.5Y:
  Family A: Two-Stage Hierarchical Daily Leader Sniper (Stage 1 = 1159 Top-M; Stage 2 = Tactical Daily Selector:
            Clenow21/42/63, Acceleration, Donchian20 Breakout, Pullback-in-Leader, RS42, K=1/2/3 & Dynamic K!)
  Family B: Pure Daily Breakout / Qullamaggie / Minervini Engine (100% INDEPENDENT of 1159! SMA20>SMA50 trend template,
            strong 3m/6m leaders, breakout/VCP entry, SMA10/SMA20 trailing stop exit!)
  Family C: Walk-Forward Causal Cross-Sectional Ridge ML Daily Ranker (unconditional & bull/bear regime-conditioned,
            predicting forward 10d/21d risk-adjusted excess return strictly from past data!)
  Family D: Daily Breadth / ATR-Stop / Equity-Curve / Defensive-Sector Crash-Avoidance Overlays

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


def compute_clenow(A: np.ndarray, win: int) -> np.ndarray:
    T, N = A.shape
    logA = np.log(np.maximum(A, 1e-8))
    x = np.arange(win, dtype=float)
    x = x - x.mean()
    x_var = float(np.sum(x ** 2))
    out = np.full((T, N), np.nan)
    for t in range(win - 1, T):
        y = logA[t - win + 1:t + 1]
        ym = y - y.mean(axis=0, keepdims=True)
        cov = (x[:, None] * ym).sum(axis=0)
        slope = cov / x_var
        y_var = (ym ** 2).sum(axis=0)
        r2 = np.where(y_var > 1e-12, (cov ** 2) / (x_var * y_var), 0.0)
        out[t] = (np.exp(np.clip(slope * 252.0, -5.0, 5.0)) - 1.0) * r2
    return out


def compute_extra_daily_features(adj, adj_open, adj_high, adj_low, feat, elig):
    A = adj.to_numpy(float)
    AO = adj_open.to_numpy(float)
    AH = adj_high.to_numpy(float)
    AL = adj_low.to_numpy(float)
    T, N = A.shape
    spy_j = list(adj.columns).index('SPY')

    dfA = pd.DataFrame(A)
    dfH = pd.DataFrame(AH)
    dfL = pd.DataFrame(AL)
    ret1 = dfA.pct_change().to_numpy()
    vol21 = pd.DataFrame(ret1).rolling(21, min_periods=15).std().to_numpy()
    vol63 = pd.DataFrame(ret1).rolling(63, min_periods=40).std().to_numpy()
    vol10 = pd.DataFrame(ret1).rolling(10, min_periods=7).std().to_numpy()

    # True Range & ATR(14) / ATR(20)
    prevC = np.vstack([A[:1], A[:-1]])
    tr = np.maximum(AH - AL, np.maximum(np.abs(AH - prevC), np.abs(AL - prevC)))
    atr20 = pd.DataFrame(tr).rolling(20, min_periods=10).mean().to_numpy()
    atr10 = pd.DataFrame(tr).rolling(10, min_periods=5).mean().to_numpy()

    sma10 = dfA.rolling(10, min_periods=5).mean().to_numpy()
    sma150 = dfA.rolling(150, min_periods=100).mean().to_numpy()
    sma200 = dfA.rolling(200, min_periods=150).mean().to_numpy()
    hi20 = dfH.rolling(20, min_periods=10).max().to_numpy()
    hi50 = dfH.rolling(50, min_periods=25).max().to_numpy()
    hi252 = dfH.rolling(252, min_periods=126).max().to_numpy()

    # RSI(2) & RSI(5)
    up = np.maximum(ret1, 0.0)
    dn = np.maximum(-ret1, 0.0)
    rsi2 = 100.0 - 100.0 / (1.0 + pd.DataFrame(up).rolling(2).mean().to_numpy() / np.maximum(pd.DataFrame(dn).rolling(2).mean().to_numpy(), 1e-8))
    rsi5 = 100.0 - 100.0 / (1.0 + pd.DataFrame(up).rolling(5).mean().to_numpy() / np.maximum(pd.DataFrame(dn).rolling(5).mean().to_numpy(), 1e-8))

    # Clenow at faster horizons (21d, 42d) + 126d
    clen21 = compute_clenow(A, 21)
    clen42 = compute_clenow(A, 42)
    clen126 = compute_clenow(A, 126)

    with np.errstate(divide='ignore', invalid='ignore'):
        r5 = (dfA / dfA.shift(5) - 1.0).to_numpy()
        r10 = (dfA / dfA.shift(10) - 1.0).to_numpy()
        r21 = feat['r21']
        r42 = feat['r42']
        r63 = feat['r63']
        r126 = (dfA / dfA.shift(126) - 1.0).to_numpy()
        r252 = (dfA / dfA.shift(252) - 1.0).to_numpy()
        accel = r21 - r63 / 3.0
        don20 = A / np.maximum(hi20, 1e-8)
        don50 = A / np.maximum(hi50, 1e-8)
        dist252 = A / np.maximum(hi252, 1e-8)
        rs42 = r42 - r42[:, spy_j:spy_j + 1]
        rs63 = r63 - r63[:, spy_j:spy_j + 1]
        id_ret = A / np.maximum(AO, 1e-8) - 1.0
        on_ret = np.full((T, N), np.nan); on_ret[1:] = AO[1:] / np.maximum(A[:-1], 1e-8) - 1.0
        id21 = pd.DataFrame(id_ret).rolling(21, min_periods=15).sum().to_numpy()
        on21 = pd.DataFrame(on_ret).rolling(21, min_periods=15).sum().to_numpy()
        vcp = -(atr10 / np.maximum(atr20, 1e-8))
        gap200 = A / np.maximum(sma200, 1e-8) - 1.0
        ibs = (A - AL) / np.maximum(AH - AL, 1e-8)

        # Daily market breadth: fraction of eligible stocks > SMA50 and > SMA20
        breadth50 = np.zeros(T)
        breadth20 = np.zeros(T)
        for t in range(T):
            m = elig[t] & np.isfinite(A[t]) & np.isfinite(feat['sma50'][t])
            if m.sum() > 0:
                breadth50[t] = float((A[t, m] > feat['sma50'][t, m]).mean())
                breadth20[t] = float((A[t, m] > feat['sma20'][t, m]).mean())

    return dict(
        ret1=ret1, vol10=vol10, vol21=vol21, vol63=vol63, atr10=atr10, atr20=atr20,
        sma10=sma10, sma150=sma150, sma200=sma200, hi20=hi20, hi50=hi50, hi252=hi252,
        rsi2=rsi2, rsi5=rsi5, clen21=clen21, clen42=clen42, clen126=clen126,
        r5=r5, r10=r10, r21=r21, r42=r42, r63=r63, r126=r126, r252=r252,
        accel=accel, don20=don20, don50=don50, dist252=dist252, rs42=rs42, rs63=rs63,
        id21=id21, on21=on21, vcp=vcp, gap200=gap200, ibs=ibs,
        breadth50=breadth50, breadth20=breadth20,
    )


def exec_weights_daily(adj, adj_open, tw_fn, start_date='2020-12-31', end_date='2024-06-28', fee_bps=5.0):
    """Generic strictly causal Next-Open + fee_bps backtest harness.
    tw_fn(t, state) -> target weight dict {col_idx: w} or None (no trade).
    """
    fee = fee_bps / 10000.0
    idx = adj.index
    A = adj.to_numpy(float)
    AO = adj_open.to_numpy(float)
    col_i = {c: i for i, c in enumerate(adj.columns)}
    shv_j, tlt_j, gld_j = col_i['SHV'], col_i['TLT'], col_i['GLD']
    safe_set = {shv_j, tlt_j, gld_j}

    t0 = idx.get_loc(pd.Timestamp(start_date))
    t1 = idx.get_loc(pd.Timestamp(end_date))

    units = {shv_j: 1.0 / A[t0, shv_j]}
    nav = np.zeros(t1 - t0 + 1); nav[0] = 1.0
    tot_trn = 0.0; eq_exps = []
    state = {'nav_hist': [1.0], 'n_swaps': 0, 'swap_days': set(), 'units': units, 'eq_cl': 1.0}
    pend_tw = tw_fn(t0, state, is_init=True)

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
            state['units'] = units
            if 'on_fill' in state:
                state['on_fill'](t, AO)
            pend_tw = None

        eq_cl = sum(u * A[t, j] for j, u in units.items())
        nav[step] = eq_cl
        state['eq_cl'] = eq_cl
        state['nav_hist'].append(eq_cl)
        eq_exps.append(sum(u * A[t, j] for j, u in units.items() if j not in safe_set) / max(eq_cl, 1e-12))
        if t == t1:
            break
        pend_tw = tw_fn(t, state, is_init=False)

    s_nav = pd.Series(nav, index=idx[t0:t1 + 1])
    yrs = (t1 - t0) / 252.0
    return s_nav, tot_trn / max(yrs, 1e-6), float(np.mean(eq_exps)), state['n_swaps'], len(state['swap_days'])


def make_safe_picker(feat, col_i):
    shv_j, tlt_j, gld_j = col_i['SHV'], col_i['TLT'], col_i['GLD']
    A, sma20, r21 = feat['A'], feat['sma20'], feat['r21']
    def pick(t):
        bj, br = shv_j, 0.0
        for sj in (tlt_j, gld_j):
            rv = r21[t, sj]
            if np.isfinite(rv) and rv > br and A[t, sj] > sma20[t, sj]:
                br, bj = rv, sj
        return bj
    return pick


# ======================================================================================
# FAMILY A: TWO-STAGE HIERARCHICAL DAILY LEADER SNIPER (Stage 1: 1159 Top-M; Stage 2: Daily Tactical!)
# ======================================================================================
def run_family_a(adj, adj_open, feat, xfeat, score_raw, elig, *,
                 stage1_M=5, K=2, stage2_mat=None, stage2_name='clen63',
                 buy_sma20=True, exit_rk=8, s2_gap_hyst=0.0, bear_rk_exit=6,
                 w_alpha=0.90, w_bounds=(0.05, 0.80), w_mat=None,
                 dyn_k1_clen_thr=0.0, cooldown_days=3,
                 breadth_cut=0.0, nav_ma_cut=0, atr_stop_mult=0.0,
                 start_date='2020-12-31', end_date='2024-06-28'):
    col_i = {c: i for i, c in enumerate(adj.columns)}
    spy_j = col_i['SPY']
    A = feat['A']; sma20 = feat['sma20']; sma50 = feat['sma50']
    clen63 = feat['clenow63']
    pick_safe = make_safe_picker(feat, col_i)
    S2 = stage2_mat if stage2_mat is not None else clen63
    WM = w_mat if w_mat is not None else clen63

    active = {}   # j -> {peak_px, entry_t}
    cooldown = {}

    def on_fill(t, AO):
        for j, info in active.items():
            if info['peak_px'] <= 0:
                info['peak_px'] = AO[t, j]
                info['entry_t'] = t

    def tw_fn(t, state, is_init=False):
        state['on_fill'] = on_fill
        for j, info in active.items():
            if info['peak_px'] > 0 and A[t, j] > info['peak_px']:
                info['peak_px'] = A[t, j]

        m = elig[t] & np.isfinite(score_raw[t])
        c = np.flatnonzero(m)
        if len(c) == 0:
            return None
        rk_all = [int(c[i]) for i in np.argsort(score_raw[t, c])[::-1]]
        rk_map = {j: i + 1 for i, j in enumerate(rk_all)}

        # Stage 1 pool: Top-M by 1159 passing optional SMA20 gate
        s1_raw = rk_all[:stage1_M]
        s1_buy = [j for j in s1_raw if (not buy_sma20 or A[t, j] > sma20[t, j]) and np.isfinite(S2[t, j])]
        # Sort Stage 1 by Stage 2 tactical signal!
        s2_ranked = sorted(s1_buy, key=lambda j: S2[t, j], reverse=True)

        spy_bull = A[t, spy_j] > sma50[t, spy_j]
        changed = is_init

        if is_init:
            for j in s2_ranked[:K]:
                active[j] = {'peak_px': -1.0, 'entry_t': t + 1}
        else:
            # 1. Exits: dropped out of Stage 1 exit_rk, bear_rk_exit, or ATR trailing stop
            for j, info in list(active.items()):
                ex = False
                if rk_map.get(j, 999) > exit_rk:
                    ex = True
                elif bear_rk_exit > 0 and (not spy_bull) and A[t, j] < sma20[t, j] and rk_map.get(j, 999) > bear_rk_exit:
                    ex = True
                elif atr_stop_mult > 0 and info['peak_px'] > 0 and np.isfinite(xfeat['atr20'][t, j]):
                    if A[t, j] < info['peak_px'] - atr_stop_mult * xfeat['atr20'][t, j]:
                        ex = True
                if ex:
                    active.pop(j, None)
                    cooldown[j] = t + cooldown_days
                    changed = True; state['n_swaps'] += 1; state['swap_days'].add(t)

            # 2. Tactical Stage-2 swap inside Stage 1 Top-M (if better Stage-2 leader emerges!)
            if len(active) == K and s2_ranked:
                best_in = next((x for x in s2_ranked if x not in active and cooldown.get(x, -1) <= t), None)
                if best_in is not None:
                    worst_h = min(active.keys(), key=lambda j: S2[t, j] if np.isfinite(S2[t, j]) else -999.0)
                    w_val = S2[t, worst_h] if np.isfinite(S2[t, worst_h]) else -999.0
                    if S2[t, best_in] - w_val >= s2_gap_hyst and s2_gap_hyst > 0:
                        active.pop(worst_h, None)
                        cooldown[worst_h] = t + cooldown_days
                        active[best_in] = {'peak_px': -1.0, 'entry_t': t + 1}
                        changed = True; state['n_swaps'] += 1; state['swap_days'].add(t)

            # 3. Fill empty slots from Stage 2 ranked leaders
            if len(active) < K:
                for x in s2_ranked:
                    if len(active) >= K: break
                    if x in active or cooldown.get(x, -1) > t: continue
                    active[x] = {'peak_px': -1.0, 'entry_t': t + 1}
                    changed = True; state['n_swaps'] += 1; state['swap_days'].add(t)

        # Market breadth / equity-curve regime throttle
        eff_mult = 1.0
        if breadth_cut > 0 and xfeat['breadth50'][t] < breadth_cut and not spy_bull:
            eff_mult = min(eff_mult, 0.40)
        if nav_ma_cut > 0 and len(state['nav_hist']) >= nav_ma_cut and not spy_bull:
            ma_n = float(np.mean(state['nav_hist'][-nav_ma_cut:]))
            if state['eq_cl'] < ma_n:
                eff_mult = min(eff_mult, 0.50)

        prev_mult = state.get('prev_mult', 1.0)
        if abs(eff_mult - prev_mult) > 1e-4:
            changed = True
            state['prev_mult'] = eff_mult

        if not changed:
            return None

        act_l = list(active.keys())
        if not act_l:
            return {pick_safe(t): 1.0}

        # Optional Dynamic K=1 concentration when #1 leader has huge Clenow advantage in Bull!
        if dyn_k1_clen_thr > 0 and spy_bull and len(act_l) >= 2:
            vals = [(j, WM[t, j] if np.isfinite(WM[t, j]) else -9.0) for j in act_l]
            vals.sort(key=lambda x: x[1], reverse=True)
            if vals[0][1] - vals[1][1] >= dyn_k1_clen_thr and vals[0][1] > 1.0:
                tw_eq = {vals[0][0]: 0.85}
                rem = 0.15 / (len(vals) - 1)
                for j, _ in vals[1:]:
                    tw_eq[j] = rem
            else:
                ws = softmax_weights([WM[t, j] for j in act_l], w_alpha, w_bounds[0], w_bounds[1])
                tw_eq = {j: float(w) for j, w in zip(act_l, ws)}
        elif len(act_l) == 1 or w_alpha <= 0:
            tw_eq = {j: 1.0 / len(act_l) for j in act_l}
        else:
            ws = softmax_weights([WM[t, j] for j in act_l], w_alpha, w_bounds[0], w_bounds[1])
            tw_eq = {j: float(w) for j, w in zip(act_l, ws)}

        slot_f = len(act_l) / K
        eff = slot_f * eff_mult
        tw = {j: w * eff for j, w in tw_eq.items() if w * eff > 1e-4}
        idle = max(0.0, 1.0 - sum(tw.values()))
        if idle > 1e-4:
            sj = pick_safe(t)
            tw[sj] = tw.get(sj, 0.0) + idle
        return tw

    return exec_weights_daily(adj, adj_open, tw_fn, start_date=start_date, end_date=end_date)


# ======================================================================================
# FAMILY B: PURE DAILY BREAKOUT / QULLAMAGGIE / MINERVINI ENGINE (ZERO 1159!)
# ======================================================================================
def run_family_b_breakout(adj, adj_open, feat, xfeat, elig, *,
                          K=3, rank_mode='mom126_clen', stop_mode='sma10',
                          breakout_thr=0.97, max_vol_ratio=1.2, w_alpha=0.80,
                          start_date='2020-12-31', end_date='2024-06-28'):
    col_i = {c: i for i, c in enumerate(adj.columns)}
    A = feat['A']; sma10 = xfeat['sma10']; sma20 = feat['sma20']; sma50 = feat['sma50']
    clen63 = feat['clenow63']; don20 = xfeat['don20']; don50 = xfeat['don50']
    pick_safe = make_safe_picker(feat, col_i)

    active = {}
    cooldown = {}

    def on_fill(t, AO):
        for j, info in active.items():
            if info['entry_px'] <= 0:
                info['entry_px'] = AO[t, j]
                info['peak_px'] = AO[t, j]

    def score_b(t, j):
        if rank_mode == 'mom126_clen':
            return 0.5 * (xfeat['r126'][t, j] / max(xfeat['vol63'][t, j], 0.005)) + 0.5 * clen63[t, j] * 10.0
        elif rank_mode == 'r63_r126_va':
            return (xfeat['r63'][t, j] + xfeat['r126'][t, j]) / max(xfeat['vol63'][t, j], 0.005)
        elif rank_mode == 'clen126_rs':
            return xfeat['clen126'][t, j] + 2.0 * xfeat['rs63'][t, j]
        elif rank_mode == 'gap200_clen63':
            return 3.0 * xfeat['gap200'][t, j] + clen63[t, j]
        raise ValueError(rank_mode)

    def tw_fn(t, state, is_init=False):
        state['on_fill'] = on_fill
        for j, info in active.items():
            if info['peak_px'] > 0 and A[t, j] > info['peak_px']:
                info['peak_px'] = A[t, j]

        m = elig[t] & np.isfinite(A[t]) & np.isfinite(sma50[t]) & np.isfinite(xfeat['r126'][t])
        cands = []
        for j in np.flatnonzero(m):
            # Stage 2 Uptrend Template: Close > SMA20 > SMA50 & breakout near 20d/50d high
            if A[t, j] > sma20[t, j] and sma20[t, j] > sma50[t, j] and don20[t, j] >= breakout_thr:
                if xfeat['vol10'][t, j] <= max_vol_ratio * max(xfeat['vol63'][t, j], 1e-4):
                    sc = score_b(t, int(j))
                    if np.isfinite(sc):
                        cands.append((int(j), sc))
        cands.sort(key=lambda x: x[1], reverse=True)
        changed = is_init

        if is_init:
            for j, _ in cands[:K]:
                active[j] = {'entry_px': -1.0, 'peak_px': -1.0}
        else:
            # Classic Qullamaggie / Trend-Follower Trailing Stop Exit!
            for j, info in list(active.items()):
                ex = False
                if stop_mode == 'sma10' and A[t, j] < sma10[t, j]:
                    ex = True
                elif stop_mode == 'sma20' and A[t, j] < sma20[t, j]:
                    ex = True
                elif stop_mode == 'sma20_or_atr3' and (A[t, j] < sma20[t, j] or (info['peak_px'] > 0 and A[t, j] < info['peak_px'] - 3.0 * xfeat['atr20'][t, j])):
                    ex = True
                elif stop_mode == 'sma10_or_hard8' and (A[t, j] < sma10[t, j] or (info['entry_px'] > 0 and A[t, j] < info['entry_px'] * 0.92)):
                    ex = True
                if ex:
                    active.pop(j, None)
                    cooldown[j] = t + 3
                    changed = True; state['n_swaps'] += 1; state['swap_days'].add(t)

            if len(active) < K:
                for j, _ in cands:
                    if len(active) >= K: break
                    if j in active or cooldown.get(j, -1) > t: continue
                    active[j] = {'entry_px': -1.0, 'peak_px': -1.0}
                    changed = True; state['n_swaps'] += 1; state['swap_days'].add(t)

        if not changed:
            return None
        act_l = list(active.keys())
        if not act_l:
            return {pick_safe(t): 1.0}
        ws = softmax_weights([clen63[t, j] for j in act_l], w_alpha, 0.08, 0.75) if len(act_l) > 1 else [1.0]
        sf = len(act_l) / K
        tw = {j: float(w) * sf for j, w in zip(act_l, ws)}
        idle = max(0.0, 1.0 - sum(tw.values()))
        if idle > 1e-4:
            sj = pick_safe(t); tw[sj] = tw.get(sj, 0.0) + idle
        return tw

    return exec_weights_daily(adj, adj_open, tw_fn, start_date=start_date, end_date=end_date)


# ======================================================================================
# FAMILY C: WALK-FORWARD CAUSAL CROSS-SECTIONAL RIDGE ML DAILY RANKER!
# ======================================================================================
def build_causal_ml_score(adj, feat, xfeat, score_raw, elig, *,
                          horizon=15, ridge_alpha=50.0, regime_split=False,
                          start_date='2020-12-31', end_date='2024-06-28'):
    """Strictly causal expanding-window cross-sectional Ridge regression refit every 21 trading days.
    Uses ONLY realized returns strictly completed BEFORE day t (end_date_of_label <= t - 1)!
    """
    A = feat['A']
    T, N = A.shape
    idx = adj.index
    spy_j = list(adj.columns).index('SPY')
    t0 = idx.get_loc(pd.Timestamp(start_date))
    t1 = idx.get_loc(pd.Timestamp(end_date))

    # Build 10 clean cross-sectionally standardized features across full panel (from 2019-06 onward)
    raw_feats = [
        score_raw,
        feat['clenow63'],
        xfeat['clen42'],
        xfeat['clen126'],
        xfeat['gap200'],
        xfeat['dist252'],
        xfeat['rs63'],
        xfeat['id21'] - xfeat['on21'],
        xfeat['vcp'],
        xfeat['r21'] / np.maximum(xfeat['vol21'], 0.005),
    ]
    F = len(raw_feats)
    # Cross-sectional z-score each day over eligible stocks (or non-NaN stocks before t0)
    X_std = np.full((T, N, F), np.nan)
    for t in range(max(0, t0 - 300), t1 + 1):
        m = elig[t] if t >= t0 else np.isfinite(A[t])
        for f_i, fm in enumerate(raw_feats):
            v = fm[t]
            valid = m & np.isfinite(v)
            if valid.sum() >= 5:
                mu = float(np.mean(v[valid]))
                sd = float(np.std(v[valid]))
                if sd > 1e-8:
                    X_std[t, valid, f_i] = np.clip((v[valid] - mu) / sd, -3.0, 3.0)

    # Realized forward horizon excess return over SPY, risk-adjusted by vol21
    fwd_y = np.full((T, N), np.nan)
    spy_fwd = np.full(T, np.nan)
    spy_fwd[:-horizon] = A[horizon:, spy_j] / np.maximum(A[:-horizon, spy_j], 1e-8) - 1.0
    for t in range(T - horizon):
        r_h = A[t + horizon] / np.maximum(A[t], 1e-8) - 1.0 - spy_fwd[t]
        fwd_y[t] = np.clip(r_h / np.maximum(xfeat['vol21'][t] * np.sqrt(horizon), 0.02), -3.0, 3.0)

    spy_bull_arr = A[:, spy_j] > feat['sma50'][:, spy_j]
    pred_score = np.full((T, N), np.nan)
    w_bull = np.zeros(F); w_bull[0] = 1.0
    w_bear = np.zeros(F); w_bear[0] = 1.0

    # Fit strictly causally every 21 days using ONLY samples with label_end = s + horizon <= t - 1
    for t in range(t0, t1 + 1):
        if (t - t0) % 21 == 0:
            # Sample every 5th day in causal past [t0 - 252 .. t - horizon - 1] to avoid serial overlap bias
            s_min = max(t0 - 252, 260)
            s_max = t - horizon - 1
            if s_max > s_min + 30:
                if not regime_split:
                    Xs, ys = [], []
                    for s in range(s_min, s_max + 1, 5):
                        m = (elig[s] if s >= t0 else np.isfinite(A[s])) & np.isfinite(fwd_y[s]) & np.isfinite(X_std[s]).all(axis=1)
                        if m.sum() >= 5:
                            Xs.append(X_std[s, m]); ys.append(fwd_y[s, m])
                    if Xs:
                        Xm = np.vstack(Xs); ym = np.concatenate(ys)
                        w = np.linalg.solve(Xm.T @ Xm + ridge_alpha * np.eye(F), Xm.T @ ym)
                        # Normalize weight vector L2
                        w = w / max(np.linalg.norm(w), 1e-8)
                        w_bull = w_bear = w
                else:
                    for is_b in (True, False):
                        Xs, ys = [], []
                        for s in range(s_min, s_max + 1, 5):
                            if bool(spy_bull_arr[s]) != is_b: continue
                            m = (elig[s] if s >= t0 else np.isfinite(A[s])) & np.isfinite(fwd_y[s]) & np.isfinite(X_std[s]).all(axis=1)
                            if m.sum() >= 5:
                                Xs.append(X_std[s, m]); ys.append(fwd_y[s, m])
                        if len(Xs) >= 10:
                            Xm = np.vstack(Xs); ym = np.concatenate(ys)
                            w = np.linalg.solve(Xm.T @ Xm + ridge_alpha * np.eye(F), Xm.T @ ym)
                            w = w / max(np.linalg.norm(w), 1e-8)
                            if is_b: w_bull = w
                            else: w_bear = w
        w_cur = w_bull if spy_bull_arr[t] else w_bear
        valid = elig[t] & np.isfinite(X_std[t]).all(axis=1)
        if valid.any():
            pred_score[t, valid] = X_std[t, valid] @ w_cur
    return pred_score


def main():
    adj, adj_open, adj_high, adj_low, member, cols, sec_map = load_pit_daily_panel()
    feat = precompute_features(adj, adj_high, adj_low, member)
    score_raw, score_lo, elig, calm = load_daily_scores_v2(adj)
    xfeat = compute_extra_daily_features(adj, adj_open, adj_high, adj_low, feat, elig)
    rf = adj['SHV']

    print('=== SPRINT 7A: FOUR GENUINELY DIFFERENT DAILY STRATEGY FAMILIES — STRICT DEV 3.5Y (2020-12-31 .. 2024-06-28) ===')
    print('  Benchmarks on Dev: Monthly_W2 = +75.01%/2.04 | PD2 (current best daily) = +86.80%/1.93')
    hdr = f'{"Candidate":28s} | {"2021":6s} | {"2022":6s} | {"23-24H1":13s} | {"Dev3.5Y C/Vol/Shp/DD/Clm":29s} | Trn  | Swp/Day'
    print(hdr); print('-' * len(hdr))

    print('\n--- FAMILY A: Two-Stage Hierarchical Daily Leader Sniper (Stage 1: 1159 Top-M -> Stage 2: Daily Tactical!) ---')
    fam_a = [
        ('A1_Top5_K2_Clen63_h05', dict(stage1_M=5, K=2, stage2_mat=feat['clenow63'], exit_rk=8, s2_gap_hyst=0.50, w_alpha=0.80, w_bounds=(0.15,0.85))),
        ('A2_Top5_K2_Clen42_h05', dict(stage1_M=5, K=2, stage2_mat=xfeat['clen42'], exit_rk=8, s2_gap_hyst=0.50, w_alpha=0.80, w_bounds=(0.15,0.85))),
        ('A3_Top5_K2_Clen21_h05', dict(stage1_M=5, K=2, stage2_mat=xfeat['clen21'], exit_rk=8, s2_gap_hyst=0.50, w_alpha=0.80, w_bounds=(0.15,0.85))),
        ('A4_Top6_K2_Clen63_h05', dict(stage1_M=6, K=2, stage2_mat=feat['clenow63'], exit_rk=9, s2_gap_hyst=0.50, w_alpha=0.80, w_bounds=(0.15,0.85))),
        ('A5_Top4_K1_Clen63_h08', dict(stage1_M=4, K=1, stage2_mat=feat['clenow63'], exit_rk=6, s2_gap_hyst=0.80, w_alpha=0.0)),
        ('A6_Top3_K1_Clen63_h05', dict(stage1_M=3, K=1, stage2_mat=feat['clenow63'], exit_rk=6, s2_gap_hyst=0.50, w_alpha=0.0)),
        ('A7_Top5_K2_Don20_h03', dict(stage1_M=5, K=2, stage2_mat=xfeat['don20'], exit_rk=8, s2_gap_hyst=0.03, w_alpha=0.80, w_bounds=(0.15,0.85))),
        ('A8_Top5_K2_Accel_h05', dict(stage1_M=5, K=2, stage2_mat=xfeat['accel'], exit_rk=8, s2_gap_hyst=0.05, w_alpha=0.80, w_bounds=(0.15,0.85))),
        ('A9_Top5_K2_RS42_h08', dict(stage1_M=5, K=2, stage2_mat=xfeat['rs42'], exit_rk=8, s2_gap_hyst=0.08, w_alpha=0.80, w_bounds=(0.15,0.85))),
        ('A10_Top5_K2_ID21_h05', dict(stage1_M=5, K=2, stage2_mat=xfeat['id21'], exit_rk=8, s2_gap_hyst=0.05, w_alpha=0.80, w_bounds=(0.15,0.85))),
        ('A11_Top5_K3_Clen63_DynK1', dict(stage1_M=5, K=3, stage2_mat=feat['clenow63'], exit_rk=8, s2_gap_hyst=0.50, w_alpha=0.90, w_bounds=(0.05,0.80), dyn_k1_clen_thr=0.80)),
        ('A12_Top6_K3_Clen63_h04', dict(stage1_M=6, K=3, stage2_mat=feat['clenow63'], exit_rk=9, s2_gap_hyst=0.40, w_alpha=0.90, w_bounds=(0.05,0.80))),
        ('A13_Top6_K3_Clen42_h04', dict(stage1_M=6, K=3, stage2_mat=xfeat['clen42'], exit_rk=9, s2_gap_hyst=0.40, w_alpha=0.90, w_bounds=(0.05,0.80), w_mat=xfeat['clen42'])),
        ('A14_Top6_K3_Clen63_Brd25', dict(stage1_M=6, K=3, stage2_mat=feat['clenow63'], exit_rk=9, s2_gap_hyst=0.40, w_alpha=0.90, w_bounds=(0.05,0.80), breadth_cut=0.25)),
        ('A15_Top6_K3_Clen63_ATR35', dict(stage1_M=6, K=3, stage2_mat=feat['clenow63'], exit_rk=9, s2_gap_hyst=0.40, w_alpha=0.90, w_bounds=(0.05,0.80), atr_stop_mult=3.5)),
    ]
    for name, kw in fam_a:
        nv, trn, eq, sw, swd = run_family_a(adj, adj_open, feat, xfeat, score_raw, elig, **kw)
        fmt_row(name, nv, rf, trn, eq, sw, swd)

    print('\n--- FAMILY B: Pure Daily Breakout / Qullamaggie / Minervini Engine (100% INDEPENDENT of 1159!) ---')
    fam_b = [
        ('B1_Qulla_K3_MomClen_S10', dict(K=3, rank_mode='mom126_clen', stop_mode='sma10', breakout_thr=0.96)),
        ('B2_Qulla_K3_MomClen_S20', dict(K=3, rank_mode='mom126_clen', stop_mode='sma20', breakout_thr=0.96)),
        ('B3_Qulla_K2_MomClen_S20', dict(K=2, rank_mode='mom126_clen', stop_mode='sma20', breakout_thr=0.96)),
        ('B4_Qulla_K3_Gap200_S20', dict(K=3, rank_mode='gap200_clen63', stop_mode='sma20', breakout_thr=0.96)),
        ('B5_Qulla_K3_Clen126_S20', dict(K=3, rank_mode='clen126_rs', stop_mode='sma20', breakout_thr=0.96)),
        ('B6_Qulla_K3_R63R126_S20', dict(K=3, rank_mode='r63_r126_va', stop_mode='sma20', breakout_thr=0.95)),
        ('B7_Qulla_K3_Gap200_ATR3', dict(K=3, rank_mode='gap200_clen63', stop_mode='sma20_or_atr3', breakout_thr=0.95)),
    ]
    for name, kw in fam_b:
        nv, trn, eq, sw, swd = run_family_b_breakout(adj, adj_open, feat, xfeat, elig, **kw)
        fmt_row(name, nv, rf, trn, eq, sw, swd)

    print('\n--- FAMILY C: Walk-Forward Causal Cross-Sectional Ridge ML Daily Ranker ---')
    from sprint6b_plateau_dev import simulate_v6b
    ml15 = build_causal_ml_score(adj, feat, xfeat, score_raw, elig, horizon=15, ridge_alpha=50.0, regime_split=False)
    ml21 = build_causal_ml_score(adj, feat, xfeat, score_raw, elig, horizon=21, ridge_alpha=50.0, regime_split=False)
    ml15_reg = build_causal_ml_score(adj, feat, xfeat, score_raw, elig, horizon=15, ridge_alpha=80.0, regime_split=True)
    # Also test hybrid: 70% 1159_raw + 30% causal ML z-score scaled to 1159 range (~0.15)
    ml_hyb1 = score_raw + 0.08 * ml15
    ml_hyb2 = score_raw + 0.08 * ml15_reg
    for name, sm, d_thr in [
        ('C1_ML_Ridge15_pure', ml15, 0.35),
        ('C2_ML_Ridge21_pure', ml21, 0.35),
        ('C3_ML_RegimeRidge15_pure', ml15_reg, 0.35),
        ('C4_1159_plus_ML15_hyb', ml_hyb1, 0.08),
        ('C5_1159_plus_RegML15_hyb', ml_hyb2, 0.08),
    ]:
        nv, trn, eq, sw, swd = simulate_v6b(adj, adj_open, feat, sm, elig,
                                            bear_rk_thr=6, score_gap_delta=d_thr, min_hold=1,
                                            bull_alpha=0.90, bull_bounds=(0.05,0.80),
                                            bear_alpha=0.90, bear_bounds=(0.05,0.80))
        fmt_row(name, nv, rf, trn, eq, sw, swd)


if __name__ == '__main__':
    main()
