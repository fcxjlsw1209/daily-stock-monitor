"""Daily Strategy Research Inspired by Monthly 1159 + W2 — STRICTLY Dev Split ONLY (2021-01-04 .. 2024-06-28).

CRITICAL RESEARCH DISCIPLINE:
- Zero survivorship bias: every trading day t only sees the exact point-in-time Top-32 US-listed
  stocks known at the prior completed month-end + 17 fixed Theme ETFs (49 eligible assets).
- Strictly causal execution: signals evaluated at close of day t, executed at open of day t+1
  with realistic 5 bps/side (10 bps round-trip) transaction cost.
- 100% unlevered (total weight <= 1.0x). Idle/defensive capital parked in SHV or trending TLT/GLD.
- Development split ONLY:
    * Dev_A : 2021-01-04 .. 2022-12-30 (2021 bull + 2022 bear)
    * Dev_B : 2022-12-30 .. 2024-06-28 (2023-2024 AI bull)
    * Dev   : 2021-01-04 .. 2024-06-28 (3.5 years)
  NO data after 2024-06-28 (neither Val 2024-07..2026-09 nor OOS 2026 Q4) is accessed here.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'work/monthly_1159_data'
OUT_DIR = ROOT / 'work/daily_w2_research'
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'work/monthly_1159_optimization'))
from run_10y_sharpe_study import load_10y_data, stats
from validate_round3_orig122m import simulate_k
from explore_first88_round3 import load_extra_panel


def load_pit_daily_panel():
    """Load exact aligned daily OHLCV + PIT monthly Top-32+Theme17 eligibility matrix + SHV."""
    pdir = DATA_DIR / 'panel'
    adj = pd.read_csv(pdir / 'adj.csv.gz', index_col=0, parse_dates=True)
    op = pd.read_csv(pdir / 'open.csv.gz', index_col=0, parse_dates=True)
    cl = pd.read_csv(pdir / 'close.csv.gz', index_col=0, parse_dates=True)
    hi = pd.read_csv(pdir / 'high.csv.gz', index_col=0, parse_dates=True)
    lo = pd.read_csv(pdir / 'low.csv.gz', index_col=0, parse_dates=True)
    sec_df = pd.read_csv(pdir / 'sectors.csv.gz', index_col=0)
    sec_map = {c: str(sec_df[c].dropna().iloc[-1]) for c in sec_df.columns if len(sec_df[c].dropna())}

    # Ensure SHV is in adj / op / cl
    if 'SHV' not in adj.columns:
        shv = pd.read_csv(DATA_DIR / 'raw_prices/SHV.csv.gz', index_col=0, parse_dates=True)
        adj['SHV'] = shv['Adj Close'].reindex(adj.index).ffill()
        op['SHV'] = shv['Open'].reindex(adj.index).ffill()
        cl['SHV'] = shv['Close'].reindex(adj.index).ffill()
        hi['SHV'] = shv['High'].reindex(adj.index).ffill()
        lo['SHV'] = shv['Low'].reindex(adj.index).ffill()

    # Adjusted open/high/low (exact split/dividend parity with adj close)
    ratio = (adj / cl).replace([np.inf, -np.inf], np.nan)
    adj_open = (op * ratio).ffill()
    adj_high = (hi * ratio).ffill()
    adj_low = (lo * ratio).ffill()

    pools_doc = json.loads((DATA_DIR / 'POOLS.json').read_text())
    pools_32 = pools_doc['pools_32']
    theme17 = list(pools_doc['theme17_etfs'])
    pool_dates = sorted(pd.Timestamp(d) for d in pools_32.keys())

    # Build strict causal PIT membership boolean matrix (for each day t >= 2020-12-31, use latest pool_date <= t)
    cols = list(adj.columns)
    col_to_i = {c: i for i, c in enumerate(cols)}
    member = np.zeros((len(adj.index), len(cols)), dtype=bool)
    p_ptr = -1
    for t_i, dt in enumerate(adj.index):
        while p_ptr + 1 < len(pool_dates) and pool_dates[p_ptr + 1] <= dt:
            p_ptr += 1
        if p_ptr >= 0:
            p_key = str(pool_dates[p_ptr].date())
            active_syms = list(pools_32[p_key]) + theme17
            for s in active_syms:
                j = col_to_i.get(s)
                if j is not None:
                    member[t_i, j] = True

    return adj, adj_open, adj_high, adj_low, member, cols, sec_map


def precompute_features(adj: pd.DataFrame, adj_high: pd.DataFrame, adj_low: pd.DataFrame, member: np.ndarray):
    """Precompute vectorized causal daily features strictly using data <= t."""
    A = adj.to_numpy(dtype=float)
    H = adj_high.to_numpy(dtype=float)
    L = adj_low.to_numpy(dtype=float)
    T, N = A.shape
    cols = list(adj.columns)
    spy_j = cols.index('SPY')

    rets = np.full((T, N), np.nan)
    rets[1:] = A[1:] / A[:-1] - 1.0
    spy_r = rets[:, spy_j]

    # Rolling returns
    def pct_chg(k):
        out = np.full((T, N), np.nan)
        out[k:] = A[k:] / A[:-k] - 1.0
        return out

    r5 = pct_chg(5)
    r10 = pct_chg(10)
    r21 = pct_chg(21)
    r42 = pct_chg(42)
    r63 = pct_chg(63)
    r126 = pct_chg(126)
    r252 = pct_chg(252)

    # Skipped long momentum: P[t-42] / P[t-252] - 1 (exact 1159 numerator!)
    r252_42 = np.full((T, N), np.nan)
    r252_42[252:] = A[210:-42] / A[:-252] - 1.0

    # Skipped medium momentum: P[t-21] / P[t-126] - 1
    r126_21 = np.full((T, N), np.nan)
    r126_21[126:] = A[105:-21] / A[:-126] - 1.0

    # Rolling SMAs & ATR14 & 252d High
    df_a = pd.DataFrame(A)
    sma10 = df_a.rolling(10).mean().to_numpy()
    sma20 = df_a.rolling(20).mean().to_numpy()
    sma50 = df_a.rolling(50).mean().to_numpy()
    sma100 = df_a.rolling(100).mean().to_numpy()
    sma200 = df_a.rolling(200).mean().to_numpy()
    hi252 = df_a.rolling(252).max().to_numpy()

    # True Range & ATR14 (as fraction of close)
    tr = np.full((T, N), np.nan)
    tr[1:] = np.maximum.reduce([H[1:] - L[1:], np.abs(H[1:] - A[:-1]), np.abs(L[1:] - A[:-1])])
    atr14 = pd.DataFrame(tr).rolling(14).mean().to_numpy()

    # Vectorized Clenow63 & Clenow126 (R^2 * annualized log slope) and 1159 agree_only co-downside vol63!
    logA = np.log(np.where(A > 0, A, np.nan))
    clenow63 = np.full((T, N), np.nan)
    clenow126 = np.full((T, N), np.nan)
    agree_vol63 = np.full((T, N), np.nan)
    vol63 = np.full((T, N), np.nan)
    updn63 = np.full((T, N), np.nan)

    def calc_clenow_mat(win: int):
        out = np.full((T, N), np.nan)
        x = np.arange(win, dtype=float)
        xc = x - x.mean()
        denom = float(np.dot(xc, xc))
        # Compute from index >= 1400 (~2019-07) onward to save time (Dev starts 2021-01-04 ~ index 1763)
        start_t = max(win, 1500)
        for t in range(start_t, T):
            Y = logA[t - win + 1:t + 1]
            ym = np.mean(Y, axis=0)
            Yc = Y - ym
            slope = (xc @ Yc) / denom
            ss_tot = np.sum(Yc * Yc, axis=0)
            resid = Yc - np.outer(xc, slope)
            ss_res = np.sum(resid * resid, axis=0)
            r2 = np.maximum(0.0, 1.0 - ss_res / np.maximum(ss_tot, 1e-12))
            out[t] = slope * 252.0 * r2
        return out

    clenow63 = calc_clenow_mat(63)
    clenow126 = calc_clenow_mat(126)

    # 1159 agree_only co-downside semivariance over 63 sessions (from t=1500 onward)
    for t in range(1500, T):
        R = rets[t - 62:t + 1]  # (63, N)
        rs = spy_r[t - 62:t + 1][:, None]  # (63, 1)
        Rm = np.mean(R, axis=0, keepdims=True)
        Rc = R - Rm
        Ex = R - rs
        Exc = Ex - np.mean(Ex, axis=0, keepdims=True)
        # Ordinary variance + agree_only downside increment (exact 1159 concept!)
        ord_var = np.sum(Rc * Rc, axis=0) / 62.0
        agree_neg = (Rc < 0.0) & (Exc < 0.0)
        agree_pos = (Rc >= 0.0) & (Exc >= 0.0)
        w_agree = np.where(agree_neg, 1.5, np.where(agree_pos, 0.5, 1.0))
        adj_var = np.sum(w_agree * Rc * Rc, axis=0) / 62.0
        vol63[t] = np.sqrt(np.maximum(ord_var, 1e-8) * 252.0)
        agree_vol63[t] = np.sqrt(np.maximum(adj_var, 1e-8) * 252.0)
        up = np.sqrt(np.mean(np.maximum(R, 0.0) ** 2, axis=0))
        dn = np.sqrt(np.mean(np.minimum(R, 0.0) ** 2, axis=0))
        updn63[t] = up / np.maximum(dn, 1e-4)

    # Precompute cross-sectional percentile ranks ONLY within eligible PIT members!
    def cs_rank(mat: np.ndarray, elig_mask: np.ndarray) -> np.ndarray:
        out = np.full((T, N), np.nan)
        for t in range(1500, T):
            m = elig_mask[t] & np.isfinite(mat[t])
            cnt = int(m.sum())
            if cnt < 5:
                continue
            vals = mat[t, m]
            order = np.argsort(vals)
            ranks = np.empty(cnt, dtype=float)
            ranks[order] = np.linspace(0.0, 1.0, cnt)
            out[t, m] = ranks
        return out

    base_elig = member & np.isfinite(A) & (A > 0) & np.isfinite(r252_42) & np.isfinite(clenow63) & np.isfinite(agree_vol63)

    # Risk-adjusted momentum ratios
    ra_252_42 = r252_42 / np.maximum(agree_vol63, 0.08)
    ra_126_21 = r126_21 / np.maximum(agree_vol63, 0.08)
    ra_63 = r63 / np.maximum(agree_vol63, 0.08)
    rel_63 = r63 - r63[:, spy_j:spy_j + 1]
    hi52_prox = A / np.maximum(hi252, 1e-6)

    rk_ra252_42 = cs_rank(ra_252_42, base_elig)
    rk_ra126_21 = cs_rank(ra_126_21, base_elig)
    rk_ra63 = cs_rank(ra_63, base_elig)
    rk_clen63 = cs_rank(clenow63, base_elig)
    rk_clen126 = cs_rank(clenow126, base_elig)
    rk_rel63 = cs_rank(rel_63, base_elig)
    rk_updn63 = cs_rank(updn63, base_elig)
    rk_hi52 = cs_rank(hi52_prox, base_elig)
    rk_r252_42 = cs_rank(r252_42, base_elig)
    rk_inv_agreev = cs_rank(-agree_vol63, base_elig)

    # 5 Clean Alpha Scores (translating 1159 + W2 philosophy to daily!)
    scores = {
        # S1: Direct 1159-Lite daily (skipped 252-42 risk-adjusted + low agree_only downside vol)
        'S1_1159Lite': 0.55 * rk_ra252_42 + 0.25 * rk_ra126_21 + 0.20 * rk_inv_agreev,
        # S2: 1159 + W2 Clenow63 fusion
        'S2_Clenow1159': 0.50 * rk_ra252_42 + 0.50 * rk_clen63,
        # S3: Multi-horizon Clenow (63d + 126d) + 1159 co-downside
        'S3_DualClenow': 0.35 * rk_ra252_42 + 0.35 * rk_clen63 + 0.30 * rk_clen126,
        # S4: Clenow + Relative Strength + Co-downside
        'S4_RelQuality': 0.35 * rk_ra252_42 + 0.35 * rk_clen63 + 0.30 * rk_rel63,
        # S5: Pure Trend Quality + 52w High + Up/Down Vol Asymmetry
        'S5_TrendAsym': 0.35 * rk_clen63 + 0.25 * rk_clen126 + 0.20 * rk_hi52 + 0.20 * rk_updn63,
    }

    return {
        'A': A, 'H': H, 'L': L, 'rets': rets, 'member': member, 'base_elig': base_elig,
        'r5': r5, 'r10': r10, 'r21': r21, 'r42': r42, 'r63': r63, 'r126': r126, 'r252_42': r252_42,
        'sma10': sma10, 'sma20': sma20, 'sma50': sma50, 'sma100': sma100, 'sma200': sma200,
        'atr14': atr14, 'clenow63': clenow63, 'vol63': vol63, 'scores': scores,
    }


def softmax_weights(vals: np.ndarray, alpha: float = 0.35, lo: float = 0.15, hi: float = 0.52) -> np.ndarray:
    v = np.asarray(vals, dtype=float)
    n = len(v)
    if n <= 1:
        return np.ones(n)
    sd = float(np.std(v))
    if not np.isfinite(sd) or sd < 1e-9:
        return np.full(n, 1.0 / n)
    z = (v - np.mean(v)) / max(sd, 1e-6)
    w = np.exp(alpha * np.clip(z, -2.0, 2.0))
    w = np.clip(w / w.sum(), lo, hi)
    return w / w.sum()


def simulate_daily_strategy(
    adj: pd.DataFrame,
    adj_open: pd.DataFrame,
    feat: dict,
    sec_map: dict[str, str],
    *,
    start_date: str = '2020-12-31',
    end_date: str = '2024-06-28',
    score_name: str = 'S2_Clenow1159',
    engine: str = 'rank_buffer',    # rank_buffer, tranche, pullback_trend
    K: int = 3,                     # number of holdings
    buffer_rank: int = 8,           # exit if rank > buffer_rank (for rank_buffer)
    min_hold_days: int = 5,         # min holding days before rank exit (anti-churn!)
    rebal_every: int = 5,           # for tranche / periodic rebalance
    n_tranches: int = 4,            # for tranche: number of overlapping tranches
    elig_gate: str = 'r252_42_pos', # r252_42_pos, above_sma50, above_sma200, both
    stock_stop_kind: str = 'none',  # none, atr3, atr35, trail12, trail15, sma50
    cooldown_days: int = 5,
    max_per_sector: int = 99,       # e.g. 2 to prevent 3/3 single-sector blowup
    weight_mode: str = 'clenow_bull',  # equal, clenow_bull
    def_mode: str = 'tlt_gld',      # shv, tlt_gld (trending TLT/GLD > SMA20 & r21 > 0 else SHV)
    bear_cap: float = 1.0,          # max equity weight when SPY < SMA50 (e.g. 1.0 or 0.50)
    ca_shock: float = 0.0,          # >0 enables daily portfolio Crisis-Alpha (e.g. 0.10 = 21d DD <= -10% & SPY < SMA50 -> 50% safe)
    ca_hold_days: int = 10,         # min days to hold crisis hedge or until SPY > SMA20 (2d)
    pullback_entry: bool = False,   # for pullback_trend: enter Top-B only on short dip (r5 < 0 or C < SMA10)
    fee_bps: float = 5.0,
):
    fee = fee_bps / 10000.0
    idx = adj.index
    cols = list(adj.columns)
    col_i = {c: i for i, c in enumerate(cols)}
    spy_j = col_i['SPY']
    shv_j = col_i['SHV']
    tlt_j = col_i['TLT']
    gld_j = col_i['GLD']

    A = feat['A']
    AO = adj_open.to_numpy(dtype=float)
    sc_mat = feat['scores'][score_name]
    elig_base = feat['base_elig']
    r5 = feat['r5']
    r21 = feat['r21']
    r252_42 = feat['r252_42']
    sma10 = feat['sma10']
    sma20 = feat['sma20']
    sma50 = feat['sma50']
    sma200 = feat['sma200']
    atr14 = feat['atr14']
    clen63 = feat['clenow63']

    t_start = idx.get_loc(pd.Timestamp(start_date))
    t_end = idx.get_loc(pd.Timestamp(end_date))

    def pick_safe_j(t: int) -> int:
        if def_mode == 'shv':
            return shv_j
        best_j = shv_j
        best_r = 0.0
        for sj in (tlt_j, gld_j):
            rv = r21[t, sj]
            if np.isfinite(rv) and rv > best_r and A[t, sj] > sma20[t, sj]:
                best_r = rv
                best_j = sj
        return best_j

    def eligible_ranked(t: int) -> list[int]:
        m = elig_base[t] & np.isfinite(sc_mat[t])
        if elig_gate == 'r252_42_pos':
            m = m & (r252_42[t] > 0.0)
        elif elig_gate == 'above_sma50':
            m = m & (r252_42[t] > 0.0) & (A[t] > sma50[t])
        elif elig_gate == 'above_sma200':
            m = m & (r252_42[t] > 0.0) & (A[t] > sma200[t])
        elif elig_gate == 'both':
            m = m & (r252_42[t] > 0.0) & (A[t] > sma50[t]) & (A[t] > sma200[t])
        cands = np.flatnonzero(m)
        if len(cands) == 0:
            return []
        order = np.argsort(sc_mat[t, cands])[::-1]
        return [int(cands[i]) for i in order]

    # Portfolio state: map col_index -> units
    units: dict[int, float] = {shv_j: 1.0 / A[t_start, shv_j]}
    nav_vals = np.zeros(t_end - t_start + 1)
    nav_vals[0] = 1.0
    total_turnover = 0.0
    eq_exposures = []
    n_rebal_days = 0

    # Active equity slots state (for rank_buffer / pullback_trend)
    active_slots: dict[int, dict] = {}  # j -> {entry_t, peak_px, entry_atr}
    cooldown: dict[int, int] = {}       # j -> unblock_t
    # Tranches state (for engine == 'tranche')
    tranches: list[dict[int, float]] = [{} for _ in range(n_tranches)]

    # Daily crisis-alpha state
    nav_hist = [1.0]
    ca_hedged = False
    ca_hedge_since = -999
    ca_rest_streak = 0

    pend_target_w: dict[int, float] | None = None

    for step, t in enumerate(range(t_start + 1, t_end + 1), 1):
        # 1. Execute pending target weights at today's open AO[t]
        if pend_target_w is not None:
            eq_op = sum(u * AO[t, j] for j, u in units.items())
            all_j = set(units) | set(pend_target_w)
            old_v = {j: units.get(j, 0.0) * AO[t, j] for j in all_j}
            ea = eq_op
            traded = 0.0
            for _ in range(6):
                traded = sum(abs(ea * pend_target_w.get(j, 0.0) - old_v.get(j, 0.0)) for j in all_j)
                ea = eq_op - traded * fee
            total_turnover += traded / max(eq_op, 1e-12)
            units = {j: (ea * w) / AO[t, j] for j, w in pend_target_w.items() if w > 1e-6}
            # Initialize peak prices for newly entered equity slots
            for j, info in active_slots.items():
                if info['peak_px'] <= 0:
                    info['peak_px'] = AO[t, j]
                    info['entry_t'] = t
            n_rebal_days += 1
            pend_target_w = None

        # 2. Mark-to-market at close A[t]
        eq_cl = sum(u * A[t, j] for j, u in units.items())
        nav_vals[step] = eq_cl
        nav_hist.append(eq_cl)
        safe_set = {shv_j, tlt_j, gld_j}
        eq_val = sum(u * A[t, j] for j, u in units.items() if j not in safe_set)
        eq_exposures.append(eq_val / max(eq_cl, 1e-12))

        if t == t_end:
            break

        # Update peaks for active slots
        for j, info in active_slots.items():
            if A[t, j] > info['peak_px']:
                info['peak_px'] = A[t, j]

        # 3. Compute tomorrow's target weights strictly from data <= t
        spy_bull = A[t, spy_j] > sma50[t, spy_j]
        ranked = eligible_ranked(t)
        rank_map = {j: rk + 1 for rk, j in enumerate(ranked)}
        safe_j = pick_safe_j(t)

        # Crisis-alpha check (21-session trailing peak drawdown <= -ca_shock & SPY < SMA50)
        if ca_shock > 0:
            win_peak = max(nav_hist[-22:])
            dd21 = eq_cl / win_peak - 1.0
            if not ca_hedged and dd21 <= -ca_shock and not spy_bull:
                ca_hedged = True
                ca_hedge_since = t
                ca_rest_streak = 0
            elif ca_hedged:
                if A[t, spy_j] > sma20[t, spy_j]:
                    ca_rest_streak += 1
                else:
                    ca_rest_streak = 0
                if (t - ca_hedge_since >= ca_hold_days and ca_rest_streak >= 2) or spy_bull:
                    ca_hedged = False

        # Determine equity scale
        eq_cap = 1.0 if spy_bull else bear_cap
        if ca_hedged:
            eq_cap = min(eq_cap, 0.50)

        need_rebal = False

        if engine == 'tranche':
            # Rotate one tranche every `rebal_every` days (and on day 1 initialize all tranches)
            if step == 1:
                chosen = []
                sec_cnt: dict[str, int] = {}
                for j in ranked:
                    sc = sec_map.get(cols[j], cols[j])
                    if sec_cnt.get(sc, 0) < max_per_sector:
                        chosen.append(j); sec_cnt[sc] = sec_cnt.get(sc, 0) + 1
                    if len(chosen) == K:
                        break
                if chosen:
                    ws = softmax_weights([clen63[t, j] for j in chosen], 0.35, 0.16, 0.52) if (weight_mode == 'clenow_bull' and spy_bull) else np.full(len(chosen), 1.0 / len(chosen))
                    d_w = {j: float(w) for j, w in zip(chosen, ws)}
                    tranches = [dict(d_w) for _ in range(n_tranches)]
                need_rebal = True
            elif (step - 1) % rebal_every == 0:
                slot_idx = ((step - 1) // rebal_every) % n_tranches
                chosen = []
                sec_cnt = {}
                for j in ranked:
                    sc = sec_map.get(cols[j], cols[j])
                    if sec_cnt.get(sc, 0) < max_per_sector:
                        chosen.append(j); sec_cnt[sc] = sec_cnt.get(sc, 0) + 1
                    if len(chosen) == K:
                        break
                if chosen:
                    ws = softmax_weights([clen63[t, j] for j in chosen], 0.35, 0.16, 0.52) if (weight_mode == 'clenow_bull' and spy_bull) else np.full(len(chosen), 1.0 / len(chosen))
                    tranches[slot_idx] = {j: float(w) for j, w in zip(chosen, ws)}
                else:
                    tranches[slot_idx] = {}
                need_rebal = True

            # Also rebalance if crisis-alpha state flipped
            prev_eq_w = eq_val / max(eq_cl, 1e-12)
            if abs(prev_eq_w - eq_cap) > 0.15:
                need_rebal = True

            if need_rebal:
                agg: dict[int, float] = {}
                for tr_d in tranches:
                    for j, w in tr_d.items():
                        agg[j] = agg.get(j, 0.0) + (w / n_tranches) * eq_cap
                idle = max(0.0, 1.0 - sum(agg.values()))
                if idle > 1e-4:
                    agg[safe_j] = agg.get(safe_j, 0.0) + idle
                pend_target_w = agg

        else:
            # rank_buffer or pullback_trend
            # A. Check exits on existing active_slots
            to_exit = []
            for j, info in list(active_slots.items()):
                held = t - info['entry_t']
                rk = rank_map.get(j, 999)
                stopped = False
                if stock_stop_kind == 'atr3' and A[t, j] < info['peak_px'] - 3.0 * info['entry_atr']:
                    stopped = True
                elif stock_stop_kind == 'atr35' and A[t, j] < info['peak_px'] - 3.5 * info['entry_atr']:
                    stopped = True
                elif stock_stop_kind == 'trail12' and A[t, j] <= info['peak_px'] * 0.88:
                    stopped = True
                elif stock_stop_kind == 'trail15' and A[t, j] <= info['peak_px'] * 0.85:
                    stopped = True
                elif stock_stop_kind == 'sma50' and A[t, j] < sma50[t, j]:
                    stopped = True

                rank_exit = (held >= min_hold_days and rk > buffer_rank)
                if stopped or rank_exit:
                    to_exit.append((j, stopped))

            for j, was_stop in to_exit:
                active_slots.pop(j, None)
                if was_stop and cooldown_days > 0:
                    cooldown[j] = t + cooldown_days
                need_rebal = True

            # B. Fill empty slots up to K
            if len(active_slots) < K:
                # Only enter new positions if bull OR bear_cap > 0
                sec_cnt = {}
                for j in active_slots:
                    sc = sec_map.get(cols[j], cols[j])
                    sec_cnt[sc] = sec_cnt.get(sc, 0) + 1
                pool_top = ranked[:buffer_rank] if pullback_entry else ranked
                for j in pool_top:
                    if len(active_slots) >= K:
                        break
                    if j in active_slots:
                        continue
                    if cooldown.get(j, -1) > t:
                        continue
                    sc = sec_map.get(cols[j], cols[j])
                    if sec_cnt.get(sc, 0) >= max_per_sector:
                        continue
                    if pullback_entry:
                        # Short-term dip into top leader: r5 < 0 OR close < SMA10
                        if not (r5[t, j] < 0.0 or A[t, j] < sma10[t, j]):
                            continue
                    active_slots[j] = {'entry_t': t + 1, 'peak_px': -1.0, 'entry_atr': float(atr14[t, j]) if np.isfinite(atr14[t, j]) else A[t, j] * 0.025}
                    sec_cnt[sc] = sec_cnt.get(sc, 0) + 1
                    need_rebal = True

            # C. Also trigger weight refresh on periodic cadence (e.g. every 21d) or regime/CA change
            prev_eq_w = eq_val / max(eq_cl, 1e-12)
            want_eq_w = eq_cap * (len(active_slots) / K) if pullback_entry else (eq_cap if active_slots else 0.0)
            if abs(prev_eq_w - want_eq_w) > 0.12 or (rebal_every > 0 and step % rebal_every == 0):
                need_rebal = True

            if need_rebal:
                tw: dict[int, float] = {}
                act_list = list(active_slots.keys())
                if act_list and want_eq_w > 1e-4:
                    if weight_mode == 'clenow_bull' and spy_bull:
                        ws = softmax_weights([clen63[t, j] for j in act_list], 0.35, 0.16, 0.52)
                    else:
                        ws = np.full(len(act_list), 1.0 / len(act_list))
                    for j, w in zip(act_list, ws):
                        tw[j] = float(w * want_eq_w)
                idle = max(0.0, 1.0 - sum(tw.values()))
                if idle > 1e-4:
                    tw[safe_j] = tw.get(safe_j, 0.0) + idle
                pend_target_w = tw

    s_nav = pd.Series(nav_vals, index=idx[t_start:t_end + 1])
    years = (t_end - t_start) / 252.0
    return s_nav, {
        'ann_turnover': total_turnover / max(years, 1e-6),
        'avg_eq': float(np.mean(eq_exposures)),
        'rebal_days': n_rebal_days,
    }


def main():
    print('Loading PIT daily panel & precomputing causal features...', flush=True)
    adj, adj_open, adj_high, adj_low, member, cols, sec_map = load_pit_daily_panel()
    feat = precompute_features(adj, adj_high, adj_low, member)
    rf = adj['SHV']

    # Compute exact Monthly 1159 & Monthly W2 benchmarks on Dev 3.5Y (2020-12-31 .. 2024-06-28)
    periods, adj10, adj_open10, rets10, _ = load_10y_data()
    sec_map10, _, _, _, _ = load_extra_panel()
    orders10 = [{'date': p['date'], 'symbols': list(p['symbols'])} for p in periods]
    nav_m1159, _, _ = simulate_k(orders10, adj10, adj_open10, rets10, sec_map10, w_mode='equal', ca_mode='none', end_cutoff='2024-06-28')
    nav_mw2, _, _ = simulate_k(orders10, adj10, adj_open10, rets10, sec_map10, w_mode='clenow_bull', lb=63, alpha=0.35, ca_mode='ca_eom', end_cutoff='2024-06-28')
    w2_rets = nav_mw2.loc['2020-12-31':'2024-06-28'].pct_change().dropna()

    print('\n=== BENCHMARKS ON STRICT DEV SPLIT (2020-12-31 .. 2024-06-28, Next-Open 5bps) ===')
    for bname, bnav in [('Monthly_1159_Base', nav_m1159), ('Monthly_W2', nav_mw2), ('SPY', adj['SPY']), ('QQQ', adj['QQQ'])]:
        mA = stats(bnav, rf, '2020-12-31', '2022-12-30')
        mB = stats(bnav, rf, '2022-12-30', '2024-06-28')
        mD = stats(bnav, rf, '2020-12-31', '2024-06-28')
        print(f'{bname:28s} | 21-22:{mA["cagr"]:+6.1%}/{mA["sharpe"]:4.2f} | 23-24H1:{mB["cagr"]:+6.1%}/{mB["sharpe"]:4.2f} | Dev3.5Y: CAGR={mD["cagr"]:+6.2%} Vol={mD["vol"]:4.1%} Shp={mD["sharpe"]:5.3f} ExS={mD["ex_sharpe"]:5.3f} DD={mD["dd"]:+5.1%} Clm={mD["calmar"]:4.2f}')

    candidates = [
        # --- Family D1: Daily Rank-Buffer Leader Rotation (Testing Scores & K/Buffer) ---
        ('D1a_S1_1159Lite_K3_B8', dict(score_name='S1_1159Lite', engine='rank_buffer', K=3, buffer_rank=8, min_hold_days=5, rebal_every=21)),
        ('D1b_S2_Clen1159_K3_B8', dict(score_name='S2_Clenow1159', engine='rank_buffer', K=3, buffer_rank=8, min_hold_days=5, rebal_every=21)),
        ('D1c_S3_DualClen_K3_B8', dict(score_name='S3_DualClenow', engine='rank_buffer', K=3, buffer_rank=8, min_hold_days=5, rebal_every=21)),
        ('D1d_S4_RelQual_K3_B8', dict(score_name='S4_RelQuality', engine='rank_buffer', K=3, buffer_rank=8, min_hold_days=5, rebal_every=21)),
        ('D1e_S5_TrendAsym_K3_B8', dict(score_name='S5_TrendAsym', engine='rank_buffer', K=3, buffer_rank=8, min_hold_days=5, rebal_every=21)),
        ('D1f_S2_K4_B10', dict(score_name='S2_Clenow1159', engine='rank_buffer', K=4, buffer_rank=10, min_hold_days=5, rebal_every=21)),
        ('D1g_S2_K5_B12', dict(score_name='S2_Clenow1159', engine='rank_buffer', K=5, buffer_rank=12, min_hold_days=5, rebal_every=21)),
        ('D1h_S2_K3_B6_h10', dict(score_name='S2_Clenow1159', engine='rank_buffer', K=3, buffer_rank=6, min_hold_days=10, rebal_every=21)),
        ('D1i_S2_K3_B10_h10', dict(score_name='S2_Clenow1159', engine='rank_buffer', K=3, buffer_rank=10, min_hold_days=10, rebal_every=21)),
        ('D1j_S2_K3_B8_sec2', dict(score_name='S2_Clenow1159', engine='rank_buffer', K=3, buffer_rank=8, min_hold_days=5, rebal_every=21, max_per_sector=2)),
        ('D1k_S2_K4_B10_sec2', dict(score_name='S2_Clenow1159', engine='rank_buffer', K=4, buffer_rank=10, min_hold_days=5, rebal_every=21, max_per_sector=2)),
        # --- Family D2: Overlapping Rolling Tranches (Smooth Timing!) ---
        ('D2a_S2_Tr4x5d_K3', dict(score_name='S2_Clenow1159', engine='tranche', K=3, rebal_every=5, n_tranches=4)),
        ('D2b_S2_Tr3x7d_K3', dict(score_name='S2_Clenow1159', engine='tranche', K=3, rebal_every=7, n_tranches=3)),
        ('D2c_S3_Tr4x5d_K3', dict(score_name='S3_DualClenow', engine='tranche', K=3, rebal_every=5, n_tranches=4)),
        ('D2d_S1_Tr4x5d_K3', dict(score_name='S1_1159Lite', engine='tranche', K=3, rebal_every=5, n_tranches=4)),
        ('D2e_S2_Tr4x5d_K3_CA10', dict(score_name='S2_Clenow1159', engine='tranche', K=3, rebal_every=5, n_tranches=4, ca_shock=0.10)),
        ('D2f_S2_Tr4x5d_K3_bear50', dict(score_name='S2_Clenow1159', engine='tranche', K=3, rebal_every=5, n_tranches=4, bear_cap=0.50)),
        ('D2g_S3_Tr4x5d_K3_CA10', dict(score_name='S3_DualClenow', engine='tranche', K=3, rebal_every=5, n_tranches=4, ca_shock=0.10)),
        # --- Family D3: Daily Rank-Buffer + Trailing Stop / Trend Exit + Crisis-Alpha ---
        ('D3a_S2_K3_B8_CA10', dict(score_name='S2_Clenow1159', engine='rank_buffer', K=3, buffer_rank=8, min_hold_days=5, rebal_every=21, ca_shock=0.10)),
        ('D3b_S2_K3_B8_trail15', dict(score_name='S2_Clenow1159', engine='rank_buffer', K=3, buffer_rank=8, min_hold_days=5, rebal_every=21, stock_stop_kind='trail15')),
        ('D3c_S2_K3_B8_atr35', dict(score_name='S2_Clenow1159', engine='rank_buffer', K=3, buffer_rank=8, min_hold_days=5, rebal_every=21, stock_stop_kind='atr35')),
        ('D3d_S2_K3_B8_sma50ex', dict(score_name='S2_Clenow1159', engine='rank_buffer', K=3, buffer_rank=8, min_hold_days=5, rebal_every=21, elig_gate='above_sma50', stock_stop_kind='sma50')),
        ('D3e_S2_K3_B8_bear50', dict(score_name='S2_Clenow1159', engine='rank_buffer', K=3, buffer_rank=8, min_hold_days=5, rebal_every=21, bear_cap=0.50)),
        ('D3f_S2_K4_B10_CA10', dict(score_name='S2_Clenow1159', engine='rank_buffer', K=4, buffer_rank=10, min_hold_days=5, rebal_every=21, ca_shock=0.10)),
        ('D3g_S3_K3_B8_CA10', dict(score_name='S3_DualClenow', engine='rank_buffer', K=3, buffer_rank=8, min_hold_days=5, rebal_every=21, ca_shock=0.10)),
        ('D3h_S4_K3_B8_CA10', dict(score_name='S4_RelQuality', engine='rank_buffer', K=3, buffer_rank=8, min_hold_days=5, rebal_every=21, ca_shock=0.10)),
        ('D3i_S2_K3_B8_tr15_CA10', dict(score_name='S2_Clenow1159', engine='rank_buffer', K=3, buffer_rank=8, min_hold_days=5, rebal_every=21, stock_stop_kind='trail15', ca_shock=0.10)),
        # --- Family D5: Daily Pullback Entry into Top-8 Leaders + Ride Trend ---
        ('D5a_S2_PB_K3_B8', dict(score_name='S2_Clenow1159', engine='pullback_trend', K=3, buffer_rank=8, min_hold_days=5, rebal_every=0, pullback_entry=True)),
        ('D5b_S2_PB_K4_B10_CA10', dict(score_name='S2_Clenow1159', engine='pullback_trend', K=4, buffer_rank=10, min_hold_days=5, rebal_every=0, pullback_entry=True, ca_shock=0.10)),
        ('D5c_S3_PB_K4_B10_CA10', dict(score_name='S3_DualClenow', engine='pullback_trend', K=4, buffer_rank=10, min_hold_days=5, rebal_every=0, pullback_entry=True, ca_shock=0.10)),
    ]

    print('\n=== DAILY STRATEGY CANDIDATES ON STRICT DEV SPLIT (2020-12-31 .. 2024-06-28) ===')
    hdr = f'{"Candidate":26s} | {"21-22 CAGR/Shp":14s} | {"23-24H1 CAGR/Shp":16s} | {"Dev3.5Y CAGR/Vol/Shp/ExS/DD/Clm":36s} | Turn | Eq  | CorrW2'
    print(hdr)
    print('-' * len(hdr))
    rows = []
    for name, kw in candidates:
        nav, info = simulate_daily_strategy(adj, adj_open, feat, sec_map, start_date='2020-12-31', end_date='2024-06-28', **kw)
        mA = stats(nav, rf, '2020-12-31', '2022-12-30')
        mB = stats(nav, rf, '2022-12-30', '2024-06-28')
        mD = stats(nav, rf, '2020-12-31', '2024-06-28')
        r_d = nav.pct_change().dropna()
        corr_w2 = float(r_d.corr(w2_rets.reindex(r_d.index)))
        print(
            f'{name:26s} | {mA["cagr"]:+5.1%}/{mA["sharpe"]:4.2f}   | {mB["cagr"]:+6.1%}/{mB["sharpe"]:4.2f}     | '
            f'{mD["cagr"]:+6.2%}/{mD["vol"]:4.1%}/{mD["sharpe"]:5.3f}/{mD["ex_sharpe"]:5.3f}/{mD["dd"]:+5.1%}/{mD["calmar"]:4.2f} | '
            f'{info["ann_turnover"]:4.1f} | {info["avg_eq"]:3.0%} | {corr_w2:5.2f}'
        )
        rows.append({'name': name, 'params': kw, 'mA': mA, 'mB': mB, 'mD': mD, 'info': info, 'corr_w2': corr_w2})

    (OUT_DIR / 'DEV_ROUND1.json').write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    main()
