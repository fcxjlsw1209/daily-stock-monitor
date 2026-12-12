"""Sprint 5A: Daily-Native Alpha Factor Scan + True Daily Execution Engine (STRICTLY Dev 3.5Y: 2020-12-31 .. 2024-06-28).

100% GENUINE EVERY-DAY STOCK-PICKING — ZERO calendar month-end anchor!
Evaluates and can pick/rotate stocks on EVERY trading day t (Next-Open + 5bps/side, 100% unlevered <= 1.0x).

Part 1: Test upgraded DAILY_1159_SCORES (with causal daily Round 1073 lower_overlap) + 12 economically grounded
        daily-native alpha factors (skip-5d momentum, 52w-high proximity, Frog-in-the-Pan ID, 63d Info Ratio vs SPY,
        63d Sortino, Clenow63/126, intraday momentum id21/id63, vol contraction, relative strength vs SPY).
Part 2: Test daily execution architectures (ScoreGap hysteresis across delta/min_hold, reweight_every=0 vs 10,
        2-day confirmation, no-chase filter, EMA score smoothing, K=2 vs K=3 vs Dynamic K, Daily RelStop + Pyramid).

STRICT ANTI-OVERFITTING: ZERO data after 2024-06-28 is touched!
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'work/daily_w2_research'
sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(ROOT / 'work/monthly_1159_optimization'))

from explore_dev import load_pit_daily_panel, precompute_features, softmax_weights
from run_10y_sharpe_study import stats


def load_daily_scores_v2(adj: pd.DataFrame):
    npz = np.load(OUT_DIR / 'DAILY_1159_SCORES.npz', allow_pickle=True)
    dates = pd.to_datetime(npz['dates'])
    cols = list(npz['cols'])
    sc_raw = npz['score']
    sc_lo = npz['score_lo'] if 'score_lo' in npz else sc_raw
    elig = npz['elig']
    calm = npz['calm']

    idx_map = {d: i for i, d in enumerate(dates)}
    col_map = {c: i for i, c in enumerate(cols)}
    T, N = adj.shape
    out_raw = np.full((T, N), np.nan)
    out_lo = np.full((T, N), np.nan)
    out_el = np.zeros((T, N), dtype=bool)
    out_calm = np.zeros(T, dtype=bool)

    r_idx = np.array([idx_map[d] for d in adj.index], dtype=int)
    out_calm = calm[r_idx].astype(bool)
    for j, c in enumerate(adj.columns):
        if c in col_map:
            cj = col_map[c]
            out_raw[:, j] = sc_raw[r_idx, cj]
            out_lo[:, j] = sc_lo[r_idx, cj]
            out_el[:, j] = elig[r_idx, cj]
    return out_raw, out_lo, out_el, out_calm


def cs_rank_centered(mat: np.ndarray, elig: np.ndarray) -> np.ndarray:
    """Cross-sectional percentile rank centered in [-0.5, 0.5] strictly over eligible stocks each day."""
    T, N = mat.shape
    out = np.full((T, N), np.nan)
    for t in range(T):
        m = elig[t] & np.isfinite(mat[t])
        cnt = int(m.sum())
        if cnt < 3:
            continue
        vals = mat[t, m]
        order = np.argsort(vals)
        ranks = np.empty(cnt, dtype=float)
        ranks[order] = (np.arange(cnt, dtype=float) + 0.5) / cnt - 0.5
        out[t, m] = ranks
    return out


def ema_2d(mat: np.ndarray, span: int) -> np.ndarray:
    if span <= 1:
        return mat.copy()
    return pd.DataFrame(mat).ewm(span=span, min_periods=1).mean().to_numpy()


def build_daily_native_signals(adj: pd.DataFrame, adj_open: pd.DataFrame, adj_high: pd.DataFrame, adj_low: pd.DataFrame,
                               feat: dict, score_raw: np.ndarray, score_lo: np.ndarray, elig: np.ndarray) -> dict[str, np.ndarray]:
    A = adj.to_numpy(dtype=float)
    AO = adj_open.to_numpy(dtype=float)
    AH = adj_high.to_numpy(dtype=float)
    AL = adj_low.to_numpy(dtype=float)
    T, N = A.shape
    spy_j = list(adj.columns).index('SPY')

    ret1 = np.full((T, N), np.nan)
    ret1[1:] = A[1:] / A[:-1] - 1.0
    spy_ret1 = ret1[:, spy_j:spy_j + 1]
    ex_ret1 = ret1 - spy_ret1

    # 1. Skip-5d momentum (r(t-63..t-5)/vol63, r(t-126..t-5)/vol63, r(t-252..t-5)/vol63)
    df_a = pd.DataFrame(A)
    df_r1 = pd.DataFrame(ret1)
    df_ex = pd.DataFrame(ex_ret1)
    vol63 = df_r1.rolling(63, min_periods=40).std().to_numpy()
    vol21 = df_r1.rolling(21, min_periods=15).std().to_numpy()
    vol10 = df_r1.rolling(10, min_periods=8).std().to_numpy()

    with np.errstate(divide='ignore', invalid='ignore'):
        r63_s5 = (df_a.shift(5) / df_a.shift(63) - 1.0).to_numpy()
        r126_s5 = (df_a.shift(5) / df_a.shift(126) - 1.0).to_numpy()
        r252_s5 = (df_a.shift(5) / df_a.shift(252) - 1.0).to_numpy()
        r21_s3 = (df_a.shift(3) / df_a.shift(21) - 1.0).to_numpy()
        r3 = (df_a / df_a.shift(3) - 1.0).to_numpy()
        r5 = (df_a / df_a.shift(5) - 1.0).to_numpy()

        mom63_s5_va = r63_s5 / np.maximum(vol63, 1e-4)
        mom126_s5_va = r126_s5 / np.maximum(vol63, 1e-4)
        mom252_s5_va = r252_s5 / np.maximum(vol63, 1e-4)

        # 2. 52-week High Proximity (George & Hwang 2004): Close / High_252
        hi252 = pd.DataFrame(AH).rolling(252, min_periods=126).max().to_numpy()
        dist_52w = A / np.maximum(hi252, 1e-8)

        # 3. Information Ratio vs SPY (63d and 126d) — massive bear-market leader finder!
        ir63 = (df_ex.rolling(63, min_periods=40).mean() / df_ex.rolling(63, min_periods=40).std().clip(lower=1e-4)).to_numpy()
        ir126 = (df_ex.rolling(126, min_periods=80).mean() / df_ex.rolling(126, min_periods=80).std().clip(lower=1e-4)).to_numpy()
        ir21 = (df_ex.rolling(21, min_periods=15).mean() / df_ex.rolling(21, min_periods=15).std().clip(lower=1e-4)).to_numpy()

        # 4. Sortino 63d (return / downside vol)
        down_sq = np.where(ret1 < 0, ret1 ** 2, 0.0)
        down_vol63 = np.sqrt(pd.DataFrame(down_sq).rolling(63, min_periods=40).mean().to_numpy())
        sortino63 = df_r1.rolling(63, min_periods=40).mean().to_numpy() / np.maximum(down_vol63, 1e-4)

        # 5. Frog-in-the-Pan Information Discreteness (Da, Gurun, Warachka 2014):
        # Continuous smooth positive trends: (% pos days - % neg days) over 63d and 126d
        pos_f63 = pd.DataFrame((ret1 > 0).astype(float)).rolling(63, min_periods=40).mean().to_numpy()
        neg_f63 = pd.DataFrame((ret1 < 0).astype(float)).rolling(63, min_periods=40).mean().to_numpy()
        fip63 = (pos_f63 - neg_f63) * np.sign(feat['r63'])
        # Wait: higher FIP = smoother trend in the direction of momentum; combine with sign(r63):
        # Actually we want POSITIVE momentum that is smooth: r63 > 0 & high % pos days -> simply (pos_f63 - neg_f63)
        smooth_up63 = pos_f63 - neg_f63
        pos_f126 = pd.DataFrame((ret1 > 0).astype(float)).rolling(126, min_periods=80).mean().to_numpy()
        neg_f126 = pd.DataFrame((ret1 < 0).astype(float)).rolling(126, min_periods=80).mean().to_numpy()
        smooth_up126 = pos_f126 - neg_f126

        # 6. Intraday vs Overnight persistence (Lou, Polk, Skouras 2019)
        id_ret = A / np.maximum(AO, 1e-8) - 1.0
        on_ret = np.full((T, N), np.nan)
        on_ret[1:] = AO[1:] / np.maximum(A[:-1], 1e-8) - 1.0
        id21 = pd.DataFrame(id_ret).rolling(21, min_periods=15).sum().to_numpy()
        on21 = pd.DataFrame(on_ret).rolling(21, min_periods=15).sum().to_numpy()
        id63 = pd.DataFrame(id_ret).rolling(63, min_periods=40).sum().to_numpy()
        id_minus_on21 = id21 - on21

        # 7. Gap200 (Close / SMA200 - 1) & Vol contraction (-vol21/vol63)
        sma200 = df_a.rolling(200, min_periods=150).mean().to_numpy()
        gap200 = A / np.maximum(sma200, 1e-8) - 1.0
        vol_sqz = -(vol21 / np.maximum(vol63, 1e-4))
        ibs = (A - AL) / np.maximum(AH - AL, 1e-8)

        # 8. Clenow 126 (log-linear slope * R^2 over 126d, vectorized)
        logA = np.log(np.maximum(A, 1e-8))
        x126 = np.arange(126, dtype=float)
        x126 = x126 - x126.mean()
        x126_var = np.sum(x126 ** 2)
        clen126 = np.full((T, N), np.nan)
        for t in range(125, T):
            y = logA[t - 125:t + 1]
            ym = y - y.mean(axis=0, keepdims=True)
            cov = (x126[:, None] * ym).sum(axis=0)
            slope = cov / x126_var
            y_var = (ym ** 2).sum(axis=0)
            r2 = np.where(y_var > 1e-12, (cov ** 2) / (x126_var * y_var), 0.0)
            clen126[t] = (np.exp(slope * 252.0) - 1.0) * r2

    # Build centered cross-sectional ranks strictly over eligible stocks
    rk = {
        'raw_1159': score_raw,
        'lo_1159': score_lo,
        'rk_1159': cs_rank_centered(score_raw, elig),
        'rk_1159_lo': cs_rank_centered(score_lo, elig),
        'rk_mom63_s5': cs_rank_centered(mom63_s5_va, elig),
        'rk_mom126_s5': cs_rank_centered(mom126_s5_va, elig),
        'rk_mom252_s5': cs_rank_centered(mom252_s5_va, elig),
        'rk_52w': cs_rank_centered(dist_52w, elig),
        'rk_ir63': cs_rank_centered(ir63, elig),
        'rk_ir126': cs_rank_centered(ir126, elig),
        'rk_ir21': cs_rank_centered(ir21, elig),
        'rk_sort63': cs_rank_centered(sortino63, elig),
        'rk_smooth63': cs_rank_centered(smooth_up63, elig),
        'rk_smooth126': cs_rank_centered(smooth_up126, elig),
        'rk_clen63': cs_rank_centered(feat['clenow63'], elig),
        'rk_clen126': cs_rank_centered(clen126, elig),
        'rk_gap200': cs_rank_centered(gap200, elig),
        'rk_id21': cs_rank_centered(id21, elig),
        'rk_id63': cs_rank_centered(id63, elig),
        'rk_id_on': cs_rank_centered(id_minus_on21, elig),
        'rk_sqz': cs_rank_centered(vol_sqz, elig),
        'r3': r3,
        'r5': r5,
        'ibs': ibs,
        'clen126': clen126,
        'dist_52w': dist_52w,
        'ir63': ir63,
    }
    return rk


def simulate_daily_v5(
    adj, adj_open, feat, smat, elig, sigs, *,
    start_date='2020-12-31',
    end_date='2024-06-28',
    K=3,
    ema_span=1,                  # smooth daily score with EMA(span)
    buy_gate='sma20',            # none, sma20, sma50, no_chase6, sma20_nochase6, clen_pos
    exit_mode='score_gap',       # score_gap, rank_buf
    score_gap_delta=0.08,
    max_swaps_day=1,             # 1 or K (allow multiple swaps in one day if warranted)
    confirm_days=1,              # require swap condition for N consecutive days
    buffer_rank=5,
    min_hold=5,
    rel_stop=0.0,
    trail_stop=0.0,
    cooldown_days=3,
    weight_mode='clenow_always', # equal, clenow_bull, clenow_always, score_always, clen126_always
    w_alpha=0.35,
    w_bounds=(0.18, 0.52),
    reweight_every=0,            # 0 = LET WINNERS RUN (only reweight on swaps/pyramid!); >0 = periodic
    pyramid_spread=0.0,          # e.g. 0.12 -> boost #1 winner when it leads worst held by >= spread & > SMA10
    pyramid_cap=0.62,
    fee_bps=5.0,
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
    sma10 = pd.DataFrame(A).rolling(10, min_periods=5).mean().to_numpy()
    sma20 = feat['sma20']
    sma50 = feat['sma50']
    clen63 = feat['clenow63']
    clen126 = sigs['clen126']
    r3 = sigs['r3']
    ibs = sigs['ibs']

    S = ema_2d(smat, ema_span) if ema_span > 1 else smat

    t_start = idx.get_loc(pd.Timestamp(start_date))
    t_end = idx.get_loc(pd.Timestamp(end_date))

    def pick_safe_j(t: int) -> int:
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
        if buy_gate == 'no_chase6': return bool(not np.isfinite(r3[t, j]) or r3[t, j] < 0.06)
        if buy_gate == 'sma20_nochase6': return bool(A[t, j] > sma20[t, j] and (not np.isfinite(r3[t, j]) or r3[t, j] < 0.06))
        if buy_gate == 'sma20_nochase8': return bool(A[t, j] > sma20[t, j] and (not np.isfinite(r3[t, j]) or r3[t, j] < 0.08))
        if buy_gate == 'clen_pos': return bool(np.isfinite(clen63[t, j]) and clen63[t, j] > 0.0)
        raise ValueError(buy_gate)

    def get_ranked_all(t: int) -> list[int]:
        m = elig[t] & np.isfinite(S[t])
        cands = np.flatnonzero(m)
        if len(cands) == 0:
            return []
        return [int(cands[i]) for i in np.argsort(S[t, cands])[::-1]]

    def get_weights(syms: list[int], t: int) -> dict[int, float]:
        if not syms:
            return {}
        if len(syms) == 1 or weight_mode == 'equal':
            ws = np.full(len(syms), 1.0 / len(syms))
        elif weight_mode == 'clenow_always' or (weight_mode == 'clenow_bull' and A[t, spy_j] > sma50[t, spy_j]):
            ws = softmax_weights([clen63[t, j] for j in syms], w_alpha, w_bounds[0], w_bounds[1])
        elif weight_mode == 'clen126_always':
            ws = softmax_weights([clen126[t, j] for j in syms], w_alpha, w_bounds[0], w_bounds[1])
        elif weight_mode == 'score_always':
            vals = [S[t, j] * 10.0 for j in syms]
            ws = softmax_weights(vals, w_alpha, w_bounds[0], w_bounds[1])
        else:
            ws = np.full(len(syms), 1.0 / len(syms))
        return {j: float(w) for j, w in zip(syms, ws)}

    units: dict[int, float] = {shv_j: 1.0 / A[t_start, shv_j]}
    nav_vals = np.zeros(t_end - t_start + 1)
    nav_vals[0] = 1.0
    total_turnover = 0.0
    eq_exposures = []
    n_swaps = 0
    swap_days: set[int] = set()

    active: dict[int, dict] = {}
    cooldown: dict[int, int] = {}
    pend_tw: dict[int, float] | None = None
    swap_streak: dict[tuple[int, int], int] = {}
    pyramided_id: int | None = None

    # Initial pick at t_start
    rk0 = get_ranked_all(t_start)
    buy0 = [j for j in rk0 if passes_buy_gate(t_start, j)][:K]
    for j in buy0:
        active[j] = {'entry_t': t_start + 1, 'entry_px': -1.0, 'peak_px': -1.0, 'spy_en': -1.0}
    eq_w0 = get_weights(buy0, t_start)
    eq_f0 = len(buy0) / K if buy0 else 0.0
    tw0 = {j: w * eq_f0 for j, w in eq_w0.items()}
    if 1.0 - sum(tw0.values()) > 1e-4:
        sj0 = pick_safe_j(t_start)
        tw0[sj0] = tw0.get(sj0, 0.0) + (1.0 - sum(tw0.values()))
    pend_tw = tw0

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
        eq_val = sum(u * A[t, j] for j, u in units.items() if j not in safe_set)
        eq_exposures.append(eq_val / max(eq_cl, 1e-12))

        if t == t_end:
            break

        for j, info in active.items():
            if A[t, j] > info['peak_px']:
                info['peak_px'] = A[t, j]

        rk_all = get_ranked_all(t)
        rk_buy = [j for j in rk_all if passes_buy_gate(t, j)]
        rk_buy_map = {j: i + 1 for i, j in enumerate(rk_buy)}
        safe_j = pick_safe_j(t)
        changed = False
        new_swaps = 0

        # 1. Daily Stops (always active regardless of min_hold)
        for j, info in list(active.items()):
            st_hit = False
            if info['entry_px'] > 0:
                if rel_stop > 0:
                    s_ret = A[t, j] / info['entry_px'] - 1.0
                    m_ret = A[t, spy_j] / info['spy_en'] - 1.0
                    if (s_ret - m_ret) <= -rel_stop:
                        st_hit = True
                if trail_stop > 0 and A[t, j] <= info['peak_px'] * (1.0 - trail_stop):
                    st_hit = True
            rk_hit = False
            if exit_mode == 'rank_buf' and (t - info['entry_t']) >= min_hold:
                if rk_buy_map.get(j, 999) > buffer_rank:
                    rk_hit = True
            if st_hit or rk_hit:
                active.pop(j, None)
                if cooldown_days > 0:
                    cooldown[j] = t + cooldown_days
                changed = True
                n_swaps += 1
                new_swaps += 1

        # 2. Daily Score-Gap Hysteresis Swap (can swap 1 or up to max_swaps_day slots!)
        if exit_mode == 'score_gap' and len(active) == K and rk_buy:
            new_streak = {}
            for _ in range(max_swaps_day):
                elig_held = [j for j, info in active.items() if (t - info['entry_t']) >= min_hold]
                if not elig_held:
                    break
                worst_j = min(elig_held, key=lambda j: S[t, j] if np.isfinite(S[t, j]) else -999.0)
                best_in = next((c for c in rk_buy if c not in active and cooldown.get(c, -1) <= t), None)
                if best_in is None:
                    break
                w_sc = S[t, worst_j] if np.isfinite(S[t, worst_j]) else -999.0
                if S[t, best_in] - w_sc >= score_gap_delta:
                    key = (worst_j, best_in)
                    cnt = swap_streak.get(key, 0) + 1
                    new_streak[key] = cnt
                    if cnt >= confirm_days:
                        active.pop(worst_j, None)
                        active[best_in] = {'entry_t': t + 1, 'entry_px': -1.0, 'peak_px': -1.0, 'spy_en': -1.0}
                        if cooldown_days > 0:
                            cooldown[worst_j] = t + cooldown_days
                        changed = True
                        n_swaps += 1
                        new_swaps += 1
                        pyramided_id = None
                    else:
                        break
                else:
                    break
            swap_streak = new_streak

        # 3. Fill empty slots DAILY
        if len(active) < K:
            for c in rk_buy:
                if len(active) >= K: break
                if c in active or cooldown.get(c, -1) > t: continue
                active[c] = {'entry_t': t + 1, 'entry_px': -1.0, 'peak_px': -1.0, 'spy_en': -1.0}
                changed = True
                n_swaps += 1
                new_swaps += 1
                pyramided_id = None

        if new_swaps > 0:
            swap_days.add(t)

        # 4. Optional Daily Winner Pyramiding (when no swap happened, shift weight toward runaway leader!)
        pyr_tw = None
        if pyramid_spread > 0 and not changed and len(active) >= 2:
            rets_en = {j: (A[t, j] / info['entry_px'] - 1.0) for j, info in active.items() if info['entry_px'] > 0}
            if len(rets_en) == len(active):
                best_h = max(rets_en, key=rets_en.get)
                worst_h = min(rets_en, key=rets_en.get)
                if (rets_en[best_h] - rets_en[worst_h]) >= pyramid_spread and A[t, best_h] > sma10[t, best_h] and pyramided_id != best_h:
                    # Boost best_h to pyramid_cap, split remainder equally among others
                    rem = (1.0 - pyramid_cap) / (len(active) - 1)
                    pyr_tw = {j: (pyramid_cap if j == best_h else rem) for j in active}
                    pyramided_id = best_h
                    changed = True

        if reweight_every > 0 and step % reweight_every == 0:
            changed = True

        if changed:
            act_l = list(active.keys())
            if pyr_tw is not None:
                eq_w = pyr_tw
            else:
                eq_w = get_weights(act_l, t)
            slot_f = len(act_l) / K if act_l else 0.0
            tw = {j: w * slot_f for j, w in eq_w.items() if w * slot_f > 1e-4}
            idle = max(0.0, 1.0 - sum(tw.values()))
            if idle > 1e-4:
                tw[safe_j] = tw.get(safe_j, 0.0) + idle
            pend_tw = tw

    s_nav = pd.Series(nav_vals, index=idx[t_start:t_end + 1])
    years = (t_end - t_start) / 252.0
    return s_nav, total_turnover / max(years, 1e-6), float(np.mean(eq_exposures)), n_swaps, len(swap_days)


def fmt_row(name, nav, rf, trn, eq, sw, sw_days):
    r21 = float(nav.loc['2021-12-31'] / nav.loc['2020-12-31'] - 1.0)
    r22 = float(nav.loc['2022-12-30'] / nav.loc['2021-12-31'] - 1.0)
    mB = stats(nav, rf, '2022-12-30', '2024-06-28')
    mD = stats(nav, rf, '2020-12-31', '2024-06-28')
    flag = ' ***BEAT W2***' if mD['cagr'] > 0.7577 else (' *BEAT 1159*' if mD['cagr'] > 0.7395 else '')
    print(
        f'{name:28s} | {r21:+5.1%} | {r22:+5.1%} | {mB["cagr"]:+6.1%}/{mB["sharpe"]:4.2f} | '
        f'{mD["cagr"]:+6.2%}/{mD["vol"]:4.1%}/{mD["sharpe"]:5.3f}/{mD["dd"]:+5.1%}/{mD["calmar"]:4.2f} | '
        f'{trn:4.1f} | {sw:3d}/{sw_days:3d}{flag}',
        flush=True,
    )
    return mD


def main():
    adj, adj_open, adj_high, adj_low, member, cols, sec_map = load_pit_daily_panel()
    feat = precompute_features(adj, adj_high, adj_low, member)
    score_raw, score_lo, elig, calm = load_daily_scores_v2(adj)
    sigs = build_daily_native_signals(adj, adj_open, adj_high, adj_low, feat, score_raw, score_lo, elig)
    rf = adj['SHV']

    print('=== SPRINT 5A: TRUE EVERY-DAY STOCK-PICKING — STRICT DEV 3.5Y (2020-12-31 .. 2024-06-28) ===')
    print('  Target to BEAT: Monthly_1159 = +73.95%/2.010 | Monthly_W2 = +75.77%/2.048 (DD -24.3%)')
    hdr = f'{"Candidate":28s} | {"2021":6s} | {"2022":6s} | {"23-24H1":13s} | {"Dev3.5Y C/Vol/Shp/DD/Clm":29s} | Trn  | Swp/Day'
    print(hdr)
    print('-' * len(hdr))

    print('\n--- PART 1: Execution Mechanics on 1159 vs 1159_LO (ScoreGap, reweight_every=0, min_hold, delta, EMA, confirm) ---')
    p1 = [
        ('E0_Raw1159_Gap08_rew10', score_raw, dict(score_gap_delta=0.08, min_hold=5, reweight_every=10)),
        ('E1_Raw1159_Gap08_rew0', score_raw, dict(score_gap_delta=0.08, min_hold=5, reweight_every=0)),
        ('E2_LO1159_Gap08_rew0', score_lo, dict(score_gap_delta=0.08, min_hold=5, reweight_every=0)),
        ('E3_LO1159_Gap08_h10_rew0', score_lo, dict(score_gap_delta=0.08, min_hold=10, reweight_every=0)),
        ('E4_LO1159_Gap08_h15_rew0', score_lo, dict(score_gap_delta=0.08, min_hold=15, reweight_every=0)),
        ('E5_LO1159_Gap08_h20_rew0', score_lo, dict(score_gap_delta=0.08, min_hold=20, reweight_every=0)),
        ('E6_LO1159_Gap05_h15_rew0', score_lo, dict(score_gap_delta=0.05, min_hold=15, reweight_every=0)),
        ('E7_LO1159_Gap05_h20_rew0', score_lo, dict(score_gap_delta=0.05, min_hold=20, reweight_every=0)),
        ('E8_LO1159_Gap12_h10_rew0', score_lo, dict(score_gap_delta=0.12, min_hold=10, reweight_every=0)),
        ('E9_LO1159_Gap08_EMA3_rew0', score_lo, dict(score_gap_delta=0.08, min_hold=5, ema_span=3, reweight_every=0)),
        ('E10_LO1159_Gap08_EMA5_rew0', score_lo, dict(score_gap_delta=0.08, min_hold=5, ema_span=5, reweight_every=0)),
        ('E11_LO1159_Gap06_cf2_rew0', score_lo, dict(score_gap_delta=0.06, min_hold=5, confirm_days=2, reweight_every=0)),
        ('E12_LO1159_Gap08_noGate_h15', score_lo, dict(buy_gate='none', score_gap_delta=0.08, min_hold=15, reweight_every=0)),
        ('E13_LO1159_Gap08_noGate_h20', score_lo, dict(buy_gate='none', score_gap_delta=0.08, min_hold=20, reweight_every=0)),
        ('E14_LO1159_Gap05_noGate_h20', score_lo, dict(buy_gate='none', score_gap_delta=0.05, min_hold=20, reweight_every=0)),
        ('E15_LO1159_Gap08_noCh6_rew0', score_lo, dict(buy_gate='sma20_nochase6', score_gap_delta=0.08, min_hold=5, reweight_every=0)),
        ('E16_LO1159_Gap08_multiSwp', score_lo, dict(score_gap_delta=0.08, min_hold=5, max_swaps_day=3, reweight_every=0)),
        ('E17_LO1159_Gap08_Pyr12', score_lo, dict(score_gap_delta=0.08, min_hold=5, reweight_every=0, pyramid_spread=0.12, pyramid_cap=0.62)),
        ('E18_LO1159_Gap08_a55_rew0', score_lo, dict(score_gap_delta=0.08, min_hold=5, reweight_every=0, w_alpha=0.55, w_bounds=(0.12, 0.62))),
        ('E19_LO1159_K2_Gap08_h15', score_lo, dict(K=2, score_gap_delta=0.08, min_hold=15, reweight_every=0, w_alpha=0.35, w_bounds=(0.25, 0.75))),
        ('E20_LO1159_K2_noGate_h20', score_lo, dict(K=2, buy_gate='none', score_gap_delta=0.05, min_hold=20, reweight_every=0, w_alpha=0.35, w_bounds=(0.25, 0.75))),
    ]
    for name, sm, kw in p1:
        nav, trn, eq, sw, swd = simulate_daily_v5(adj, adj_open, feat, sm, elig, sigs, **kw)
        fmt_row(name, nav, rf, trn, eq, sw, swd)

    print('\n--- PART 2: Standalone Daily-Native Factors (ScoreGap delta=0.12, h10, buy_gate=sma20, reweight_every=0) ---')
    factors_to_test = [
        ('F1_1159_LO_rk', sigs['rk_1159_lo']),
        ('F2_Mom63_skip5_VA', sigs['rk_mom63_s5']),
        ('F3_Mom126_skip5_VA', sigs['rk_mom126_s5']),
        ('F4_Mom252_skip5_VA', sigs['rk_mom252_s5']),
        ('F5_52wHigh_Prox', sigs['rk_52w']),
        ('F6_InfoRatio63_SPY', sigs['rk_ir63']),
        ('F7_InfoRatio126_SPY', sigs['rk_ir126']),
        ('F8_InfoRatio21_SPY', sigs['rk_ir21']),
        ('F9_Sortino63', sigs['rk_sort63']),
        ('F10_SmoothUp63_FIP', sigs['rk_smooth63']),
        ('F11_SmoothUp126_FIP', sigs['rk_smooth126']),
        ('F12_Clenow63', sigs['rk_clen63']),
        ('F13_Clenow126', sigs['rk_clen126']),
        ('F14_Gap200', sigs['rk_gap200']),
        ('F15_Intraday21', sigs['rk_id21']),
        ('F16_Intraday63', sigs['rk_id63']),
        ('F17_ID_minus_ON21', sigs['rk_id_on']),
    ]
    for name, fm in factors_to_test:
        nav, trn, eq, sw, swd = simulate_daily_v5(adj, adj_open, feat, fm, elig, sigs,
            buy_gate='sma20', exit_mode='score_gap', score_gap_delta=0.12, min_hold=10, reweight_every=0)
        fmt_row(name, nav, rf, trn, eq, sw, swd)

    print('\n--- PART 3: Multi-Factor Daily-Native Blends (1159_LO + Fresh Daily Leaders) ---')
    blends = [
        ('B1_70_1159LO_30_IR63', 0.70 * sigs['rk_1159_lo'] + 0.30 * sigs['rk_ir63']),
        ('B2_70_1159LO_30_52w', 0.70 * sigs['rk_1159_lo'] + 0.30 * sigs['rk_52w']),
        ('B3_70_1159LO_30_Mom126s5', 0.70 * sigs['rk_1159_lo'] + 0.30 * sigs['rk_mom126_s5']),
        ('B4_70_1159LO_30_Sort63', 0.70 * sigs['rk_1159_lo'] + 0.30 * sigs['rk_sort63']),
        ('B5_70_1159LO_30_Clen126', 0.70 * sigs['rk_1159_lo'] + 0.30 * sigs['rk_clen126']),
        ('B6_60_1159LO_20IR63_20_52w', 0.60 * sigs['rk_1159_lo'] + 0.20 * sigs['rk_ir63'] + 0.20 * sigs['rk_52w']),
        ('B7_60_1159LO_20IR63_20ID63', 0.60 * sigs['rk_1159_lo'] + 0.20 * sigs['rk_ir63'] + 0.20 * sigs['rk_id63']),
        ('B8_50_1159LO_25IR126_25_52w', 0.50 * sigs['rk_1159_lo'] + 0.25 * sigs['rk_ir126'] + 0.25 * sigs['rk_52w']),
        ('B9_50_IR63_25_52w_25_Sm63', 0.50 * sigs['rk_ir63'] + 0.25 * sigs['rk_52w'] + 0.25 * sigs['rk_smooth63']),
        ('B10_40_1159_20IR63_20M126_20_52w', 0.40 * sigs['rk_1159_lo'] + 0.20 * sigs['rk_ir63'] + 0.20 * sigs['rk_mom126_s5'] + 0.20 * sigs['rk_52w']),
    ]
    for name, bm in blends:
        nav, trn, eq, sw, swd = simulate_daily_v5(adj, adj_open, feat, bm, elig, sigs,
            buy_gate='sma20', exit_mode='score_gap', score_gap_delta=0.10, min_hold=10, reweight_every=0)
        fmt_row(name, nav, rf, trn, eq, sw, swd)


if __name__ == '__main__':
    main()
