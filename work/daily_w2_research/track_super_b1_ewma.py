"""Production daily tracker for Dual-Layer All-Weather Champions:
  1. SUPER8_B1_EWMA  (19.5Y +39.04% / Sh 1.381 / DD -31.6% | 07-16 +13.52% | 16-26 +66.63%)
  2. SUPER3_B1_EWMA  (19.5Y +41.24% / Sh 1.262 / DD -36.2% | 07-16 +13.54% | 16-26 +71.65%)

Architecture (strictly causal, zero leverage, verified across 19.5Y: 2007-2026):
  - Slow Regime Gate (evaluated at month-end close):
      slow_ok = (SUPER 12M return > P2 12M return) AND (EWMA(Corr21d, hl=21) < 0.62)
      -> If False (non-momentum / QE era like 2009-2016): switch to P2 (40% U3 + 35% M2 + 25% R1).
  - Fast Crash Gate (evaluated at week-end close):
      fast_ok = (SUPER NAV > MA63(SUPER NAV)) OR (Macro_Lights >= 2/3)
      where Macro_Lights counts: XLU/SPY < MA63, XLY/XLP > MA63, HYG/IEF > MA63.
      -> If slow_ok AND NOT fast_ok (acute momentum crash like 2008 / 2026 Q4):
         switch to R1_Safe (QQQ RSI(2) dip sniper + 50% GLD / 50% IEF with <MA63 -> SHV filter).
  - Active Attack (slow_ok AND fast_ok):
      100% SUPER8_VT44 or SUPER3 live stock-picking engine.

Outputs:
  - work/daily_w2_research/SUPER_B1_EWMA_LIVE.json
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[2]
DAILY_RES_DIR = ROOT / 'work/daily_w2_research'
sys.path.insert(0, str(DAILY_RES_DIR))

from research_non_momentum_etf import (
    CACHE_PKL, TICKERS, load_data, sim_weights, make_empty_w, week_ends, month_ends, compute_rsi
)


def filter_safe_havens(w_df: pd.DataFrame, close: pd.DataFrame, ma_len: int = 63) -> pd.DataFrame:
    """Redirect any GLD/TLT/IEF slice below its MA63 into SHV cash."""
    w = w_df.copy()
    for asset in ('GLD', 'TLT', 'IEF'):
        if asset in w.columns:
            bad = (close[asset] < close[asset].rolling(ma_len).mean()).fillna(False)
            red = w[asset].where(bad, 0.0)
            w[asset] = w[asset].where(~bad, 0.0)
            w['SHV'] = w['SHV'] + red
    return w

OUT_JSON = DAILY_RES_DIR / 'SUPER_B1_EWMA_LIVE.json'
EXTRA_V2_PKL = DAILY_RES_DIR / 'b1_v2_extra_etf.pkl'
EXTRA_V2_TICKERS = ['UUP', 'DBA', '^VIX3M']
CTA_POOL = ['GLD', 'IEF', 'TLT', 'UUP', 'DBC', 'DBA']
SECS9 = ['XLK', 'XLV', 'XLF', 'XLE', 'XLI', 'XLY', 'XLP', 'XLU', 'XLB']

# Verified 19.5Y full-cycle reference metrics (2007-06-01 -> 2026-12-21, audited)
VERIFIED_20Y = {
    'SUPER8_B1_EWMA': {
        'cagr_19_5y': 0.3904, 'sharpe_19_5y': 1.381, 'dd_19_5y': -0.316,
        'cagr_07_16': 0.1352, 'dd_07_16': -0.222,
        'cagr_16_26': 0.6663, 'y2008': 0.009, 'y2022': 1.126, 'q4_26': -0.115,
    },
    'SUPER3_B1_EWMA': {
        'cagr_19_5y': 0.4124, 'sharpe_19_5y': 1.262, 'dd_19_5y': -0.362,
        'cagr_07_16': 0.1354, 'dd_07_16': -0.222,
        'cagr_16_26': 0.7165, 'y2008': 0.009, 'y2022': 0.787, 'q4_26': -0.083,
    },
    # True Next-Open MOO + 5bps 19.5Y audited champions (Sprint 8: 2007-06-01 -> 2026-12-21)
    'SUPER8_B1_V2': {
        'cagr_19_5y': 0.3431, 'sharpe_19_5y': 1.163, 'dd_19_5y': -0.340,
        'cagr_07_16': 0.1190, 'dd_07_16': -0.340,
        'cagr_16_26': 0.5800, 'cagr_16_26_9': 0.6392, 'y2008': -0.110, 'y2022': 0.505, 'q4_26': -0.214,
    },
    'COMBO_A_AW': {
        'cagr_19_5y': 0.2957, 'sharpe_19_5y': 1.195, 'dd_19_5y': -0.274,
        'cagr_07_16': 0.1150, 'dd_07_16': -0.274,
        'cagr_16_26': 0.4810, 'cagr_16_26_9': 0.5270, 'y2008': -0.084, 'y2022': 0.426, 'q4_26': -0.179,
    },
}


def refresh_etf_ohlc(target_as_of: str | None = None, refresh: bool = True) -> dict[str, pd.DataFrame]:
    data = load_data()
    if not refresh:
        return data
    last_dt = data['Close'].index[-1]
    if target_as_of and str(last_dt.date()) >= target_as_of:
        return data

    start_dl = (last_dt - timedelta(days=10)).strftime('%Y-%m-%d')
    end_dl = (datetime.now(timezone.utc) + timedelta(days=2)).strftime('%Y-%m-%d')
    try:
        raw = yf.download(TICKERS, start=start_dl, end=end_dl, auto_adjust=True, progress=False)
        if len(raw) > 0 and 'Close' in raw:
            for k in ('Close', 'High', 'Low'):
                sub = raw[k].reindex(columns=TICKERS)
                new_rows = sub.loc[sub.index > data[k].index[-1]]
                if target_as_of:
                    new_rows = new_rows.loc[new_rows.index <= pd.Timestamp(target_as_of)]
                if len(new_rows) > 0:
                    data[k] = pd.concat([data[k], new_rows]).ffill()
            pd.to_pickle(data, CACHE_PKL)
    except Exception as exc:
        print(f'[b1-ewma] Warning: incremental ETF refresh skipped ({exc})', flush=True)
    return data


def refresh_v2_extra_etf(idx: pd.DatetimeIndex, target_as_of: str | None = None, refresh: bool = True) -> dict[str, pd.DataFrame]:
    """Load or incrementally refresh supplemental V2 tickers (UUP, DBA, ^VIX3M)."""
    data = None
    if EXTRA_V2_PKL.exists():
        data = pd.read_pickle(EXTRA_V2_PKL)
        if not ('AdjClose' in data and 'RawClose' in data and all(t in data['AdjClose'].columns for t in EXTRA_V2_TICKERS)):
            data = None

    if data is None:
        raw = yf.download(EXTRA_V2_TICKERS, start='2004-01-01', auto_adjust=False, progress=False, threads=True)
        adj_c = raw['Adj Close'].reindex(columns=EXTRA_V2_TICKERS).ffill(limit=5)
        raw_c = raw['Close'].reindex(columns=EXTRA_V2_TICKERS).ffill(limit=5)
        data = {'AdjClose': adj_c, 'RawClose': raw_c}
        pd.to_pickle(data, EXTRA_V2_PKL)
    elif refresh:
        last_dt = data['AdjClose'].index[-1]
        if not (target_as_of and str(last_dt.date()) >= target_as_of):
            start_dl = (last_dt - timedelta(days=10)).strftime('%Y-%m-%d')
            end_dl = (datetime.now(timezone.utc) + timedelta(days=2)).strftime('%Y-%m-%d')
            try:
                raw = yf.download(EXTRA_V2_TICKERS, start=start_dl, end=end_dl, auto_adjust=False, progress=False, threads=True)
                if len(raw) > 0 and 'Adj Close' in raw:
                    for key, yf_col in [('AdjClose', 'Adj Close'), ('RawClose', 'Close')]:
                        sub = raw[yf_col].reindex(columns=EXTRA_V2_TICKERS)
                        new_rows = sub.loc[sub.index > data[key].index[-1]]
                        if target_as_of:
                            new_rows = new_rows.loc[new_rows.index <= pd.Timestamp(target_as_of)]
                        if len(new_rows) > 0:
                            data[key] = pd.concat([data[key], new_rows]).ffill(limit=5)
                    pd.to_pickle(data, EXTRA_V2_PKL)
            except Exception as exc:
                print(f'[b1-v2] Warning: extra ETF refresh skipped ({exc})', flush=True)

    return {
        'AdjClose': data['AdjClose'].reindex(idx).ffill(limit=5),
        'RawClose': data['RawClose'].reindex(idx).ffill(limit=5),
    }


def _build_macro_cta_weights(
    c_all: pd.DataFrame,
    pool: list[str],
    top_k: int,
    rebal_set: set,
    ma_filter: int = 63,
    mom_windows: tuple[int, ...] = (21, 63, 126),
) -> tuple[pd.DataFrame, list[dict]]:
    """Weekly/Monthly defensive Macro CTA allocator (Top-K > MA63 & > SHV, InvVol weighted, SHV fallback)."""
    cols = list(dict.fromkeys(pool + ['SHV']))
    w = pd.DataFrame(0.0, index=c_all.index, columns=cols)
    rets = c_all[pool].pct_change(fill_method=None)
    vol = rets.rolling(21).std() * np.sqrt(252.0)
    score = pd.DataFrame(0.0, index=c_all.index, columns=pool)
    for win in mom_windows:
        r_p = c_all[pool].pct_change(win, fill_method=None)
        r_s = c_all['SHV'].pct_change(win, fill_method=None)
        score = score + r_p.sub(r_s, axis=0) / len(mom_windows)
    ma = c_all[pool].rolling(ma_filter).mean()
    above_ma = c_all[pool] > ma

    cur = {'SHV': 1.0}
    for dt in c_all.index:
        if dt in rebal_set:
            sc = score.loc[dt]
            ab = above_ma.loc[dt]
            v = vol.loc[dt]
            qual = [s for s in pool if pd.notna(sc[s]) and pd.notna(v[s]) and sc[s] > 0.0 and bool(ab[s])]
            qual.sort(key=lambda s: float(sc[s]), reverse=True)
            chosen = qual[:top_k]
            if not chosen:
                cur = {'SHV': 1.0}
            else:
                iv = np.array([1.0 / max(float(v[s]), 0.04) for s in chosen])
                ws = iv / iv.sum()
                fill_frac = len(chosen) / float(top_k)
                cur = {s: float(wt * fill_frac) for s, wt in zip(chosen, ws)}
                if fill_frac < 0.999:
                    cur['SHV'] = cur.get('SHV', 0.0) + (1.0 - fill_frac)
        for k, val in cur.items():
            w.at[dt, k] = val

    # Live diagnostics on last day
    last_dt = c_all.index[-1]
    diag = []
    for s in pool:
        sc_v = float(score.at[last_dt, s]) if pd.notna(score.at[last_dt, s]) else None
        px_v = float(c_all.at[last_dt, s]) if pd.notna(c_all.at[last_dt, s]) else None
        ma_v = float(ma.at[last_dt, s]) if pd.notna(ma.at[last_dt, s]) else None
        ab_v = bool(above_ma.at[last_dt, s]) if pd.notna(above_ma.at[last_dt, s]) else False
        diag.append({
            'symbol': s,
            'close': round(px_v, 2) if px_v is not None else None,
            'ma63': round(ma_v, 2) if ma_v is not None else None,
            'above_ma63': ab_v,
            'avg_ex_mom': round(sc_v, 4) if sc_v is not None else None,
            'qualified': bool(ab_v and sc_v is not None and sc_v > 0.0),
        })
    diag.sort(key=lambda x: x['avg_ex_mom'] if x['avg_ex_mom'] is not None else -999.0, reverse=True)
    return w, diag


def _roll_avg_corr(rets_mat: np.ndarray, idx: pd.DatetimeIndex, win: int, winsor: float | None = None) -> pd.Series:
    out = pd.Series(index=idx, dtype=float)
    for i in range(win, len(idx)):
        sub = rets_mat[i - win:i]
        if np.isfinite(sub).all():
            if winsor is not None:
                sub = np.clip(sub, -winsor, winsor)
            cm = np.corrcoef(sub, rowvar=False)
            n = cm.shape[0]
            out.iloc[i] = (cm.sum() - n) / (n * (n - 1))
    return out


def _clean_weights(row: pd.Series) -> dict[str, float]:
    d = {str(k): round(float(v), 4) for k, v in row.items() if float(v) > 1e-4}
    tot = sum(d.values())
    if tot > 0 and abs(tot - 1.0) > 1e-4:
        d = {k: round(v / tot, 4) for k, v in d.items()}
    return d


def compute_super_b1_ewma_live(super_daily: dict | None = None, refresh: bool = True) -> dict:
    if super_daily is None:
        sup_fp = DAILY_RES_DIR / 'SUPER_DAILY_LIVE.json'
        if not sup_fp.exists():
            raise FileNotFoundError(f'Missing {sup_fp}; run track_super_daily.py first.')
        super_daily = json.loads(sup_fp.read_text())

    nav_fp = DAILY_RES_DIR / 'SUPER_DAILY_NAV.csv'
    if not nav_fp.exists():
        raise FileNotFoundError(f'Missing {nav_fp}; run track_super_daily.py first.')
    nav_df = pd.read_csv(nav_fp, index_col=0, parse_dates=True)
    target_as_of = str(nav_df.index[-1].date())

    data = refresh_etf_ohlc(target_as_of=target_as_of, refresh=refresh)
    c = data['Close']
    # Align up to common latest session
    common_end = min(c.index[-1], nav_df.index[-1])
    c = c.loc[:common_end]
    nav_df = nav_df.loc[:common_end]
    idx = c.index

    # Calendar month-ends and week-ends (note: on a live mid-month / mid-week day,
    # only completed month-ends and week-ends trigger transitions; Friday = week-end)
    me_list = month_ends(idx)
    we_list = week_ends(idx)
    # Only treat the very last index date as month-end/week-end if the NEXT actual NYSE trading session
    # is in the next month / next ISO week (properly handles holiday-shortened weeks like Thu 12/31 before New Year's Day!).
    last_dt = idx[-1]
    next_sess = None
    try:
        import exchange_calendars as xcals
        xnys = xcals.get_calendar('XNYS')
        next_sess = pd.Timestamp(xnys.next_session(last_dt).date())
    except Exception:
        next_sess = last_dt + pd.offsets.BDay(1)
    me_set = set(me_list.tolist())
    if last_dt in me_set and next_sess.month == last_dt.month:
        me_set.discard(last_dt)
    we_set = set(we_list.tolist())
    if last_dt in we_set and next_sess.isocalendar()[:2] == last_dt.isocalendar()[:2]:
        we_set.discard(last_dt)

    # 1. Macro Intermarket Ratios (all 63d MA)
    xlu_spy = c['XLU'] / c['SPY']
    xly_xlp = c['XLY'] / c['XLP']
    hyg_ief = c['HYG'] / c['IEF']
    tip_ief = c['TIP'] / c['IEF']
    dbc_tlt = c['DBC'] / c['TLT']

    ma_xlu = xlu_spy.rolling(63).mean()
    ma_cyc = xly_xlp.rolling(63).mean()
    ma_crd = hyg_ief.rolling(63).mean()
    ma_tip = tip_ief.rolling(63).mean()
    ma_dbc = dbc_tlt.rolling(63).mean()

    v_xlu = (xlu_spy < ma_xlu).astype(int)
    v_cyc = (xly_xlp > ma_cyc).astype(int)
    v_crd = (hyg_ief > ma_crd).astype(int)
    macro_score = v_xlu + v_cyc + v_crd
    v_inf = ((tip_ief > ma_tip).astype(int) + (dbc_tlt > ma_dbc).astype(int)) >= 2

    # 2. Robust Sector Correlation (EWMA of 21d avg pairwise corr, hl=21) + Winsorized 126d reference
    rv = c[SECS9].pct_change(fill_method=None).to_numpy()
    c21 = _roll_avg_corr(rv, idx, 21)
    ewma_c21 = c21.ewm(halflife=21).mean()
    win126 = _roll_avg_corr(rv, idx, 126, winsor=0.02)

    # 3. Defense Engines: R1, R1_Safe, U3, M2, P2
    rsi2_qqq = compute_rsi(c['QQQ'], 2)
    sma200_qqq = c['QQQ'].rolling(200).mean()
    w_r1 = make_empty_w(c)
    in_r = False
    for dt in idx:
        if not in_r and ((c.loc[dt, 'QQQ'] > sma200_qqq.loc[dt] and rsi2_qqq.loc[dt] < 15.0)
                         or (c.loc[dt, 'QQQ'] <= sma200_qqq.loc[dt] and rsi2_qqq.loc[dt] < 5.0)):
            in_r = True
        elif in_r and rsi2_qqq.loc[dt] > 70.0:
            in_r = False
        if in_r:
            w_r1.loc[dt, 'QQQ'] = 0.5
            w_r1.loc[dt, 'SMH'] = 0.5
        else:
            w_r1.loc[dt, 'GLD'] = 0.5
            w_r1.loc[dt, 'IEF'] = 0.5

    w_u3 = make_empty_w(c)
    cw = {'XLK': 0.5, 'SMH': 0.5}
    for dt in idx:
        if dt in we_set and pd.notna(ma_xlu.loc[dt]):
            cw = {'XLK': 0.5, 'SMH': 0.5} if xlu_spy.loc[dt] < ma_xlu.loc[dt] else {'GLD': 0.4, 'TLT': 0.3, 'SHV': 0.3}
        for k, v in cw.items():
            w_u3.loc[dt, k] = v

    w_m2 = make_empty_w(c)
    cw = {'QQQ': 1.0}
    for dt in idx:
        if dt in me_set and pd.notna(ma_xlu.loc[dt]):
            sc = int(macro_score.loc[dt])
            inf = bool(v_inf.loc[dt])
            if sc == 3:
                cw = {'XLK': 0.5, 'SMH': 0.5} if not inf else {'QQQ': 0.4, 'SMH': 0.3, 'XLE': 0.3}
            elif sc == 2:
                cw = {'QQQ': 0.5, 'XLK': 0.25, 'GLD': 0.25} if not inf else {'QQQ': 0.4, 'XLE': 0.3, 'GLD': 0.3}
            elif sc == 1:
                cw = {'XLV': 0.3, 'GLD': 0.35, 'TLT': 0.35} if not inf else {'XLE': 0.3, 'GLD': 0.4, 'SHV': 0.3}
            else:
                cw = {'GLD': 0.4, 'TLT': 0.4, 'SHV': 0.2} if not inf else {'GLD': 0.45, 'XLE': 0.25, 'SHV': 0.30}
        for k, v in cw.items():
            w_m2.loc[dt, k] = v

    w_p2 = 0.40 * w_u3 + 0.35 * w_m2 + 0.25 * w_r1
    w_r1_safe = filter_safe_havens(w_r1, c, 63)

    eq_p2, _, _ = sim_weights(c, w_p2, '2020-12-31')
    eq_r1s, _, _ = sim_weights(c, w_r1_safe, '2020-12-31')

    # 4. Evaluate Dual-Layer State Machine for SUPER8_VT44 & SUPER3 over live 6Y history
    common_idx = nav_df.index.intersection(eq_p2.index)
    p2_al = eq_p2.reindex(common_idx).ffill()
    r1s_al = eq_r1s.reindex(common_idx).ffill()
    ms_al = macro_score.reindex(common_idx).ffill()
    ewma_al = ewma_c21.reindex(common_idx).ffill()

    strategies_out = {}
    eq_curves: dict[str, pd.Series] = {}
    for out_key, base_key, label in [
        ('SUPER8_B1_EWMA', 'SUPER8_VT44', '全天候高夏普冠军 (SUPER8_VT44 + 慢层P2/EWMA + 快防R1_Safe)'),
        ('SUPER3_B1_EWMA', 'SUPER3', '全天候极致收益冠军 (SUPER3 + 慢层P2/EWMA + 快防R1_Safe)'),
    ]:
        sa = nav_df[base_key].reindex(common_idx).ffill()
        edge12 = (sa / p2_al) / (sa / p2_al).shift(252) - 1.0
        ec_ma63 = sa.rolling(63).mean()
        ec_rel63 = sa / ec_ma63 - 1.0

        # Causal state machine (initial state = STK in 2020-12-31 since 2020 momentum was strong)
        r_stk = sa.pct_change(fill_method=None).fillna(0.0)
        r_slw = p2_al.pct_change(fill_method=None).fillna(0.0)
        r_fst = r1s_al.pct_change(fill_method=None).fillna(0.0)

        cur_slow = True
        cur_fast = True
        state = 'STK'
        state_entry_dt = common_idx[0]
        nav = 1.0
        nav_vals = [1.0]
        recent_switches = []
        prev_day_state = 'STK'

        for i in range(1, len(common_idx)):
            dt = common_idx[i]
            prev_day_state = state
            r_d = r_stk.iloc[i] if state == 'STK' else (r_slw.iloc[i] if state == 'SLOW' else r_fst.iloc[i])
            nav *= (1.0 + r_d)

            if dt in me_set and pd.notna(edge12.iloc[i]) and pd.notna(ewma_al.iloc[i]):
                cur_slow = bool(edge12.iloc[i] > 0.0 and ewma_al.iloc[i] < 0.62)
            if dt in we_set and pd.notna(ec_ma63.iloc[i]) and pd.notna(ms_al.iloc[i]):
                cur_fast = bool((sa.iloc[i] > ec_ma63.iloc[i]) or (ms_al.iloc[i] >= 2))

            nxt = 'STK' if (cur_slow and cur_fast) else ('SLOW' if not cur_slow else 'FAST')
            if nxt != state:
                nav *= (1.0 - 0.0010)
                recent_switches.append({
                    'signal_date': str(dt.date()),
                    'from': state,
                    'to': nxt,
                    'edge12_vs_p2': round(float(edge12.iloc[i]), 4) if pd.notna(edge12.iloc[i]) else None,
                    'ewma_corr21': round(float(ewma_al.iloc[i]), 4) if pd.notna(ewma_al.iloc[i]) else None,
                    'ec_vs_ma63': round(float(ec_rel63.iloc[i]), 4) if pd.notna(ec_rel63.iloc[i]) else None,
                    'macro_lights': int(ms_al.iloc[i]),
                })
                state = nxt
                state_entry_dt = dt
            nav_vals.append(nav)

        eq_ser = pd.Series(nav_vals, index=common_idx)
        eq_curves[out_key] = eq_ser
        # Compute 6Y & YTD & Q4 live stats
        yrs_6 = (common_idx[-1] - common_idx[0]).days / 365.25
        r_6 = eq_ser.pct_change(fill_method=None).dropna()
        cagr_6 = float((eq_ser.iloc[-1] / eq_ser.iloc[0]) ** (1.0 / yrs_6) - 1.0)
        sh_6 = float((r_6.mean() * 252.0) / max(r_6.std() * np.sqrt(252.0), 1e-12))
        dd_6 = float((eq_ser / eq_ser.cummax() - 1.0).min())
        ytd_base = eq_ser.loc[:f'{common_idx[-1].year - 1}-12-31'].iloc[-1]
        ytd_ret = float(eq_ser.iloc[-1] / ytd_base - 1.0)
        q4_sub = eq_ser.loc['2026-09-30':]
        q4_ret = float(q4_sub.iloc[-1] / q4_sub.iloc[0] - 1.0) if len(q4_sub) >= 2 else 0.0

        # Active target weights for NEXT OPEN
        base_lv = super_daily['strategies'][base_key]['live']
        if state == 'STK':
            target_w = {k: round(float(v), 4) for k, v in base_lv['next_open_order']['target_weights'].items() if float(v) > 1e-4}
            sub_action = base_lv['next_open_order']['action']
            sub_reason = base_lv['next_open_order']['reason']
        elif state == 'SLOW':
            target_w = _clean_weights(w_p2.loc[last_dt])
            prev_w = _clean_weights(w_p2.loc[idx[-2]])
            sub_action = 'REBALANCE' if target_w != prev_w else 'HOLD'
            sub_reason = 'SLOW_P2_REBAL' if sub_action == 'REBALANCE' else 'HOLD'
        else:  # FAST -> R1_Safe
            target_w = _clean_weights(w_r1_safe.loc[last_dt])
            prev_w = _clean_weights(w_r1_safe.loc[idx[-2]])
            sub_action = 'REBALANCE' if target_w != prev_w else 'HOLD'
            sub_reason = 'FAST_R1_SAFE_REBAL' if sub_action == 'REBALANCE' else 'HOLD'

        if state != prev_day_state:
            next_action = 'REBALANCE'
            next_reason = f'REGIME_SWITCH_{prev_day_state}_TO_{state}'
        else:
            next_action = sub_action
            next_reason = sub_reason

        state_ret = float(eq_ser.iloc[-1] / eq_ser.loc[state_entry_dt] - 1.0)

        strategies_out[out_key] = {
            'name': out_key,
            'base_stock_engine': base_key,
            'label': label,
            'metrics_20y_verified': VERIFIED_20Y[out_key],
            'metrics_6y_live': {
                'cagr': round(cagr_6, 4),
                'sharpe': round(sh_6, 3),
                'dd': round(dd_6, 4),
                'multiple': round(float(eq_ser.iloc[-1]), 2),
                'ytd': round(ytd_ret, 4),
                'q4_2026': round(q4_ret, 4),
            },
            'live': {
                'regime': state,
                'regime_since': str(state_entry_dt.date()),
                'regime_return': round(state_ret, 4),
                'slow_gate_ok': cur_slow,
                'fast_gate_ok': cur_fast,
                'live_12m_edge_vs_p2': round(float(edge12.iloc[-1]), 4),
                'live_ec_vs_ma63': round(float(ec_rel63.iloc[-1]), 4),
                'target_weights': target_w,
                'next_open_order': {
                    'action': next_action,
                    'reason': next_reason,
                    'target_weights': target_w,
                },
                'underlying_stock_signal': {
                    'holdings': base_lv['holdings'],
                    'next_open_weights': base_lv['next_open_order']['target_weights'],
                },
            },
            'recent_switches': recent_switches[-8:],
        }

    # 5. Audited 19.5Y V2 Champions: SUPER8_B1_V2 (#1B: Shock1.8 + 3Tier_Weekly + R1_CTA_K3_VD25)
    #    & COMBO_A_AW (75% SUPER8_B1_V2 + 25% Balanced_AW)
    extra_v2 = refresh_v2_extra_etf(idx, target_as_of=str(last_dt.date()), refresh=refresh)
    c_ext = pd.concat([c, extra_v2['AdjClose']], axis=1)
    w_cta_k3, cta_diag = _build_macro_cta_weights(c_ext, CTA_POOL, top_k=3, rebal_set=we_set, ma_filter=63)
    w_cta_k2_w, _ = _build_macro_cta_weights(c_ext, CTA_POOL, top_k=2, rebal_set=we_set, ma_filter=63)
    w_cta_k2_m, _ = _build_macro_cta_weights(c_ext, CTA_POOL, top_k=2, rebal_set=me_set, ma_filter=63)

    qqq_vol21 = (c_ext['QQQ'].pct_change(fill_method=None).rolling(21).std() * np.sqrt(252.0)).clip(lower=0.08)
    vix_ratio = (c_ext['^VIX'] / c_ext['^VIX3M']).ffill()

    cols_r1v2 = list(dict.fromkeys(['QQQ', 'SMH'] + CTA_POOL + ['SHV']))
    w_r1_k3_vd25 = pd.DataFrame(0.0, index=idx, columns=cols_r1v2)
    w_r1_k2_vd20 = pd.DataFrame(0.0, index=idx, columns=cols_r1v2)
    dip_on_series = (w_r1['QQQ'] > 0.0)
    for dt in idx:
        v21_d = float(qqq_vol21.at[dt]) if pd.notna(qqq_vol21.at[dt]) else 0.20
        cta3_row = {col: float(w_cta_k3.at[dt, col]) for col in w_cta_k3.columns if w_cta_k3.at[dt, col] > 1e-4}
        cta2_row = {col: float(w_cta_k2_w.at[dt, col]) for col in w_cta_k2_w.columns if w_cta_k2_w.at[dt, col] > 1e-4}
        if bool(dip_on_series.at[dt]):
            sz25 = float(np.clip(0.25 / v21_d, 0.35, 1.0))
            w_r1_k3_vd25.at[dt, 'QQQ'] = 0.5 * sz25
            w_r1_k3_vd25.at[dt, 'SMH'] = 0.5 * sz25
            for k_s, val_s in cta3_row.items():
                w_r1_k3_vd25.at[dt, k_s] = w_r1_k3_vd25.at[dt, k_s] + (1.0 - sz25) * val_s

            sz20 = float(np.clip(0.20 / v21_d, 0.35, 1.0))
            w_r1_k2_vd20.at[dt, 'QQQ'] = 0.5 * sz20
            w_r1_k2_vd20.at[dt, 'SMH'] = 0.5 * sz20
            for k_s, val_s in cta2_row.items():
                w_r1_k2_vd20.at[dt, k_s] = w_r1_k2_vd20.at[dt, k_s] + (1.0 - sz20) * val_s
        else:
            for k_s, val_s in cta3_row.items():
                w_r1_k3_vd25.at[dt, k_s] = val_s
            for k_s, val_s in cta2_row.items():
                w_r1_k2_vd20.at[dt, k_s] = val_s

    # P2_CTA_VolDip20 & Balanced_AW (50% P2_CTA_VolDip20 + 50% R1_CTA_K2_VD20)
    cols_p2v2 = list(dict.fromkeys(['XLK', 'SMH', 'QQQ', 'XLE', 'XLV'] + CTA_POOL + ['SHV']))
    w_u3_cta = pd.DataFrame(0.0, index=idx, columns=cols_p2v2)
    cw_u = {'XLK': 0.5, 'SMH': 0.5}
    for dt in idx:
        if dt in we_set and pd.notna(ma_xlu.at[dt]):
            if xlu_spy.at[dt] < ma_xlu.at[dt]:
                cw_u = {'XLK': 0.5, 'SMH': 0.5}
            else:
                cw_u = {col: float(w_cta_k2_w.at[dt, col]) for col in w_cta_k2_w.columns if w_cta_k2_w.at[dt, col] > 1e-4}
        for k_s, val_s in cw_u.items():
            w_u3_cta.at[dt, k_s] = val_s

    w_m2_cta = pd.DataFrame(0.0, index=idx, columns=cols_p2v2)
    cm_u = {'QQQ': 1.0}
    for dt in idx:
        if dt in me_set and pd.notna(ma_xlu.at[dt]):
            sc = int(macro_score.at[dt])
            inf = bool(v_inf.at[dt])
            cta_d = {col: float(w_cta_k2_m.at[dt, col]) for col in w_cta_k2_m.columns if w_cta_k2_m.at[dt, col] > 1e-4}
            if sc == 3:
                cm_u = {'XLK': 0.5, 'SMH': 0.5} if not inf else {'QQQ': 0.4, 'SMH': 0.3, 'XLE': 0.3}
            elif sc == 2:
                base_d = {'QQQ': 0.5, 'XLK': 0.25} if not inf else {'QQQ': 0.4, 'XLE': 0.3}
                rem_d = 1.0 - sum(base_d.values())
                cm_u = dict(base_d)
                for k_s, val_s in cta_d.items():
                    cm_u[k_s] = cm_u.get(k_s, 0.0) + rem_d * val_s
            elif sc == 1:
                eq_s = 'XLV' if not inf else 'XLE'
                cm_u = {eq_s: 0.30}
                for k_s, val_s in cta_d.items():
                    cm_u[k_s] = cm_u.get(k_s, 0.0) + 0.70 * val_s
            else:
                cm_u = dict(cta_d)
        for k_s, val_s in cm_u.items():
            w_m2_cta.at[dt, k_s] = val_s

    w_p2_cta = 0.40 * w_u3_cta + 0.35 * w_m2_cta + 0.25 * w_r1_k2_vd20.reindex(columns=cols_p2v2, fill_value=0.0)
    w_bal_aw = 0.50 * w_p2_cta + 0.50 * w_r1_k2_vd20.reindex(columns=cols_p2v2, fill_value=0.0)

    eq_r1_k3, _, _ = sim_weights(c_ext[cols_r1v2], w_r1_k3_vd25, '2020-12-31')
    eq_bal_aw, _, _ = sim_weights(c_ext[cols_p2v2], w_bal_aw, '2020-12-31')
    r1_k3_al = eq_r1_k3.reindex(common_idx).ffill()
    bal_aw_al = eq_bal_aw.reindex(common_idx).ffill()
    vr_al = vix_ratio.reindex(common_idx).ffill()

    # Evaluate SUPER8_B1_V2 (SUPER8_VT44_SHOCK18 + 3Tier_Weekly + R1_CTA_K3_VD25)
    v2_base_key = 'SUPER8_VT44_SHOCK18' if 'SUPER8_VT44_SHOCK18' in nav_df.columns else 'SUPER8_VT44'
    sa_v2 = nav_df[v2_base_key].reindex(common_idx).ffill()
    edge12_v2 = (sa_v2 / p2_al) / (sa_v2 / p2_al).shift(252) - 1.0
    ec_ma63_v2 = sa_v2.rolling(63).mean()
    ec_ma21_v2 = sa_v2.rolling(21).mean()
    ec_rel63_v2 = sa_v2 / ec_ma63_v2 - 1.0
    ec_rel21_v2 = sa_v2 / ec_ma21_v2 - 1.0

    r_stk_v2 = sa_v2.pct_change(fill_method=None).fillna(0.0)
    r_slw_v2 = p2_al.pct_change(fill_method=None).fillna(0.0)
    r_fst_v2 = r1_k3_al.pct_change(fill_method=None).fillna(0.0)

    cur_slow_v2 = True
    state_v2 = 'STK'
    state_entry_v2 = common_idx[0]
    nav_v2 = 1.0
    nav_vals_v2 = [1.0]
    recent_sw_v2 = []
    prev_day_state_v2 = 'STK'

    for i in range(1, len(common_idx)):
        dt = common_idx[i]
        prev_day_state_v2 = state_v2
        if state_v2 == 'STK':
            r_d = r_stk_v2.iloc[i]
        elif state_v2 == 'HALF':
            r_d = 0.5 * r_stk_v2.iloc[i] + 0.5 * r_fst_v2.iloc[i]
        elif state_v2 == 'SLOW':
            r_d = r_slw_v2.iloc[i]
        else:
            r_d = r_fst_v2.iloc[i]
        nav_v2 *= (1.0 + r_d)

        if dt in me_set and pd.notna(edge12_v2.iloc[i]) and pd.notna(ewma_al.iloc[i]):
            cur_slow_v2 = bool(edge12_v2.iloc[i] > 0.0 and ewma_al.iloc[i] < 0.62)
        if dt in we_set and pd.notna(ec_ma63_v2.iloc[i]) and pd.notna(ms_al.iloc[i]):
            above63_i = bool(sa_v2.iloc[i] > ec_ma63_v2.iloc[i])
            above21_i = bool(pd.notna(ec_ma21_v2.iloc[i]) and sa_v2.iloc[i] > ec_ma21_v2.iloc[i])
            ms_i = int(ms_al.iloc[i])
            vr_i = float(vr_al.iloc[i]) if pd.notna(vr_al.iloc[i]) else 0.90
            if not cur_slow_v2:
                nxt_v2 = 'SLOW'
            elif above63_i or ms_i >= 2:
                nxt_v2 = 'STK'
            elif above21_i or (ms_i == 1 and vr_i < 0.95):
                nxt_v2 = 'HALF'
            else:
                nxt_v2 = 'FAST'
            if nxt_v2 != state_v2:
                half_step = ({state_v2, nxt_v2} & {'HALF'}) and len({state_v2, nxt_v2} - {'SLOW'}) == 2
                nav_v2 *= (1.0 - (0.0005 if half_step else 0.0010))
                recent_sw_v2.append({
                    'signal_date': str(dt.date()),
                    'from': state_v2,
                    'to': nxt_v2,
                    'edge12_vs_p2': round(float(edge12_v2.iloc[i]), 4) if pd.notna(edge12_v2.iloc[i]) else None,
                    'ewma_corr21': round(float(ewma_al.iloc[i]), 4) if pd.notna(ewma_al.iloc[i]) else None,
                    'ec_vs_ma63': round(float(ec_rel63_v2.iloc[i]), 4) if pd.notna(ec_rel63_v2.iloc[i]) else None,
                    'macro_lights': ms_i,
                    'vix_vix3m': round(vr_i, 3),
                })
                state_v2 = nxt_v2
                state_entry_v2 = dt
        nav_vals_v2.append(nav_v2)

    eq_v2 = pd.Series(nav_vals_v2, index=common_idx)

    def _stats_6y(eq_s: pd.Series) -> dict:
        y_6 = (common_idx[-1] - common_idx[0]).days / 365.25
        rr = eq_s.pct_change(fill_method=None).dropna()
        cg = float((eq_s.iloc[-1] / eq_s.iloc[0]) ** (1.0 / y_6) - 1.0)
        sh = float((rr.mean() * 252.0) / max(rr.std() * np.sqrt(252.0), 1e-12))
        dd = float((eq_s / eq_s.cummax() - 1.0).min())
        ytd_b = eq_s.loc[:f'{common_idx[-1].year - 1}-12-31'].iloc[-1]
        ytd_r = float(eq_s.iloc[-1] / ytd_b - 1.0)
        q4_s = eq_s.loc['2026-09-30':]
        q4_r = float(q4_s.iloc[-1] / q4_s.iloc[0] - 1.0) if len(q4_s) >= 2 else 0.0
        return {
            'cagr': round(cg, 4), 'sharpe': round(sh, 3), 'dd': round(dd, 4),
            'multiple': round(float(eq_s.iloc[-1]), 2), 'ytd': round(ytd_r, 4), 'q4_2026': round(q4_r, 4),
        }

    base_lv_v2 = super_daily['strategies'][v2_base_key]['live']
    stk_tw_v2 = {k_s: round(float(v_s), 4) for k_s, v_s in base_lv_v2['next_open_order']['target_weights'].items() if float(v_s) > 1e-4}
    r1_v2_now = _clean_weights(w_r1_k3_vd25.loc[last_dt])
    r1_v2_prev = _clean_weights(w_r1_k3_vd25.loc[idx[-2]])
    p2_now = _clean_weights(w_p2.loc[last_dt])
    p2_prev = _clean_weights(w_p2.loc[idx[-2]])

    if state_v2 == 'STK':
        tw_v2 = stk_tw_v2
        sub_act_v2 = base_lv_v2['next_open_order']['action']
        sub_rsn_v2 = base_lv_v2['next_open_order']['reason']
    elif state_v2 == 'HALF':
        merged_h: dict[str, float] = {}
        for k_s, v_s in stk_tw_v2.items():
            merged_h[k_s] = merged_h.get(k_s, 0.0) + 0.5 * v_s
        for k_s, v_s in r1_v2_now.items():
            merged_h[k_s] = merged_h.get(k_s, 0.0) + 0.5 * v_s
        tw_v2 = _clean_weights(pd.Series(merged_h))
        r1_chg = (r1_v2_now != r1_v2_prev)
        stk_chg = (base_lv_v2['next_open_order']['action'] != 'HOLD')
        sub_act_v2 = 'REBALANCE' if (r1_chg or stk_chg) else 'HOLD'
        sub_rsn_v2 = '+'.join([x for x in [('STK_' + base_lv_v2['next_open_order']['reason']) if stk_chg else '', 'R1_CTA_REBAL' if r1_chg else ''] if x]) or 'HOLD'
    elif state_v2 == 'SLOW':
        tw_v2 = p2_now
        sub_act_v2 = 'REBALANCE' if p2_now != p2_prev else 'HOLD'
        sub_rsn_v2 = 'SLOW_P2_REBAL' if sub_act_v2 == 'REBALANCE' else 'HOLD'
    else:  # FAST -> R1_CTA_K3_VD25
        tw_v2 = r1_v2_now
        sub_act_v2 = 'REBALANCE' if r1_v2_now != r1_v2_prev else 'HOLD'
        sub_rsn_v2 = 'FAST_R1_CTA_REBAL' if sub_act_v2 == 'REBALANCE' else 'HOLD'

    if state_v2 != prev_day_state_v2:
        nxt_act_v2 = 'REBALANCE'
        nxt_rsn_v2 = f'REGIME_SWITCH_{prev_day_state_v2}_TO_{state_v2}'
    else:
        nxt_act_v2 = sub_act_v2
        nxt_rsn_v2 = sub_rsn_v2

    strategies_out['SUPER8_B1_V2'] = {
        'name': 'SUPER8_B1_V2',
        'base_stock_engine': v2_base_key,
        'label': '19.5Y全天候新冠军 #1B (Shock1.8 + 三档渐进回血 + R1_CTA_K3_VD25)',
        'metrics_20y_verified': VERIFIED_20Y['SUPER8_B1_V2'],
        'metrics_6y_live': _stats_6y(eq_v2),
        'live': {
            'regime': state_v2,
            'regime_since': str(state_entry_v2.date()),
            'regime_return': round(float(eq_v2.iloc[-1] / eq_v2.loc[state_entry_v2] - 1.0), 4),
            'slow_gate_ok': cur_slow_v2,
            'fast_gate_ok': (state_v2 == 'STK'),
            'live_12m_edge_vs_p2': round(float(edge12_v2.iloc[-1]), 4),
            'live_ec_vs_ma63': round(float(ec_rel63_v2.iloc[-1]), 4),
            'live_ec_vs_ma21': round(float(ec_rel21_v2.iloc[-1]), 4),
            'target_weights': tw_v2,
            'next_open_order': {
                'action': nxt_act_v2,
                'reason': nxt_rsn_v2,
                'target_weights': tw_v2,
            },
            'underlying_stock_signal': {
                'holdings': base_lv_v2['holdings'],
                'next_open_weights': base_lv_v2['next_open_order']['target_weights'],
            },
        },
        'recent_switches': recent_sw_v2[-8:],
    }

    # COMBO_A_AW: 75% SUPER8_B1_V2 + 25% Balanced_AW (monthly rebalanced 6Y live curve)
    r_v2_d = eq_v2.pct_change(fill_method=None).fillna(0.0)
    r_aw_d = bal_aw_al.pct_change(fill_method=None).fillna(0.0)
    cw_a, cw_b = 0.75, 0.25
    nav_ca = [1.0]
    for i in range(1, len(common_idx)):
        pr_i = cw_a * r_v2_d.iloc[i] + cw_b * r_aw_d.iloc[i]
        nv = nav_ca[-1] * (1.0 + pr_i)
        cw_a *= (1.0 + r_v2_d.iloc[i])
        cw_b *= (1.0 + r_aw_d.iloc[i])
        tot_w = max(cw_a + cw_b, 1e-12)
        cw_a /= tot_w
        cw_b /= tot_w
        if common_idx[i] in me_set:
            nv *= (1.0 - 0.0005 * (abs(cw_a - 0.75) + abs(cw_b - 0.25)))
            cw_a, cw_b = 0.75, 0.25
        nav_ca.append(nv)
    eq_ca = pd.Series(nav_ca, index=common_idx)

    bal_aw_now = _clean_weights(w_bal_aw.loc[last_dt])
    bal_aw_prev = _clean_weights(w_bal_aw.loc[idx[-2]])
    combo_w_raw: dict[str, float] = {}
    for k_s, v_s in tw_v2.items():
        combo_w_raw[k_s] = combo_w_raw.get(k_s, 0.0) + 0.75 * v_s
    for k_s, v_s in bal_aw_now.items():
        combo_w_raw[k_s] = combo_w_raw.get(k_s, 0.0) + 0.25 * v_s
    tw_ca = _clean_weights(pd.Series(combo_w_raw))
    ca_rebal = (nxt_act_v2 != 'HOLD') or (bal_aw_now != bal_aw_prev) or (last_dt in me_set)
    ca_rsn = '+'.join([x for x in [nxt_rsn_v2 if nxt_act_v2 != 'HOLD' else '', 'BAL_AW_REBAL' if bal_aw_now != bal_aw_prev else '', 'MONTH_END_75_25' if last_dt in me_set else ''] if x]) or 'HOLD'

    strategies_out['COMBO_A_AW'] = {
        'name': 'COMBO_A_AW',
        'base_stock_engine': f'75% SUPER8_B1_V2 + 25% Balanced_AW',
        'label': '19.5Y最高夏普低回撤组合 (75% SUPER8_B1_V2 + 25% Balanced_AW)',
        'metrics_20y_verified': VERIFIED_20Y['COMBO_A_AW'],
        'metrics_6y_live': _stats_6y(eq_ca),
        'live': {
            'regime': f'75%{state_v2}+25%AW',
            'regime_since': str(state_entry_v2.date()),
            'regime_return': round(float(eq_ca.iloc[-1] / eq_ca.loc[state_entry_v2] - 1.0), 4),
            'slow_gate_ok': cur_slow_v2,
            'fast_gate_ok': (state_v2 == 'STK'),
            'live_12m_edge_vs_p2': round(float(edge12_v2.iloc[-1]), 4),
            'live_ec_vs_ma63': round(float(ec_rel63_v2.iloc[-1]), 4),
            'target_weights': tw_ca,
            'next_open_order': {
                'action': 'REBALANCE' if ca_rebal else 'HOLD',
                'reason': ca_rsn,
                'target_weights': tw_ca,
            },
            'underlying_stock_signal': {
                'holdings': base_lv_v2['holdings'],
                'next_open_weights': base_lv_v2['next_open_order']['target_weights'],
            },
        },
        'recent_switches': recent_sw_v2[-8:],
    }

    # Global live sensor dashboard
    gld_ma63 = float(c['GLD'].rolling(63).mean().loc[last_dt])
    ief_ma63 = float(c['IEF'].rolling(63).mean().loc[last_dt])
    tlt_ma63 = float(c['TLT'].rolling(63).mean().loc[last_dt])
    qqq_v21_now = float(qqq_vol21.loc[last_dt]) if pd.notna(qqq_vol21.loc[last_dt]) else 0.20
    vix_c_now = float(c_ext.loc[last_dt, '^VIX']) if pd.notna(c_ext.loc[last_dt, '^VIX']) else None
    vix3m_c_now = float(c_ext.loc[last_dt, '^VIX3M']) if pd.notna(c_ext.loc[last_dt, '^VIX3M']) else None
    vr_now = float(vix_ratio.loc[last_dt]) if pd.notna(vix_ratio.loc[last_dt]) else None
    vt_shk = super_daily['strategies'][v2_base_key]['live']['vt']

    sensors = {
        'ewma_corr21_hl21': round(float(ewma_c21.loc[last_dt]), 4),
        'corr_threshold': 0.62,
        'ewma_corr_ok': bool(ewma_c21.loc[last_dt] < 0.62),
        'winsor126_corr_ref': round(float(win126.loc[last_dt]), 4),
        'macro_lights': int(macro_score.loc[last_dt]),
        'macro_detail': {
            'xlu_spy_vs_ma63': round(float(xlu_spy.loc[last_dt] / ma_xlu.loc[last_dt] - 1.0), 4),
            'xlu_spy_green': bool(v_xlu.loc[last_dt] == 1),
            'xly_xlp_vs_ma63': round(float(xly_xlp.loc[last_dt] / ma_cyc.loc[last_dt] - 1.0), 4),
            'xly_xlp_green': bool(v_cyc.loc[last_dt] == 1),
            'hyg_ief_vs_ma63': round(float(hyg_ief.loc[last_dt] / ma_crd.loc[last_dt] - 1.0), 4),
            'hyg_ief_green': bool(v_crd.loc[last_dt] == 1),
            'inflation_pressure': bool(v_inf.loc[last_dt]),
            'tip_ief_vs_ma63': round(float(tip_ief.loc[last_dt] / ma_tip.loc[last_dt] - 1.0), 4),
            'dbc_tlt_vs_ma63': round(float(dbc_tlt.loc[last_dt] / ma_dbc.loc[last_dt] - 1.0), 4),
        },
        'r1_safe_detail': {
            'qqq_close': round(float(c.loc[last_dt, 'QQQ']), 2),
            'qqq_sma200': round(float(sma200_qqq.loc[last_dt]), 2),
            'qqq_rsi2': round(float(rsi2_qqq.loc[last_dt]), 1),
            'dip_entry_threshold': 15.0 if float(c.loc[last_dt, 'QQQ']) > float(sma200_qqq.loc[last_dt]) else 5.0,
            'dip_active': bool(w_r1.loc[last_dt, 'QQQ'] > 0.0),
            'gld_close': round(float(c.loc[last_dt, 'GLD']), 2),
            'gld_ma63': round(gld_ma63, 2),
            'gld_above_ma63': bool(float(c.loc[last_dt, 'GLD']) >= gld_ma63),
            'ief_close': round(float(c.loc[last_dt, 'IEF']), 2),
            'ief_ma63': round(ief_ma63, 2),
            'ief_above_ma63': bool(float(c.loc[last_dt, 'IEF']) >= ief_ma63),
            'tlt_close': round(float(c.loc[last_dt, 'TLT']), 2),
            'tlt_ma63': round(tlt_ma63, 2),
            'live_weights': _clean_weights(w_r1_safe.loc[last_dt]),
        },
        'v2_sensors': {
            'vix_close': round(vix_c_now, 2) if vix_c_now is not None else None,
            'vix3m_close': round(vix3m_c_now, 2) if vix3m_c_now is not None else None,
            'vix_vix3m_ratio': round(vr_now, 3) if vr_now is not None else None,
            'vix_contango_ok': bool(vr_now is not None and vr_now < 0.95),
            'qqq_vol21': round(qqq_v21_now, 4),
            'dip_scale_if_triggered': round(float(np.clip(0.25 / qqq_v21_now, 0.35, 1.0)), 4),
            'r1_cta_k3_weights': r1_v2_now,
            'balanced_aw_weights': bal_aw_now,
            'cta_pool_diag': cta_diag,
            'shock18_vol5_over_vol63': vt_shk.get('vol5_over_vol63'),
            'shock18_active': bool(vt_shk.get('vol5_over_vol63') is not None and vt_shk['vol5_over_vol63'] > 1.8),
        },
        'p2_live_weights': _clean_weights(w_p2.loc[last_dt]),
        'watchlist_super': super_daily['strategies']['SUPER3']['live']['watchlist'],
        'challenger_super': super_daily['strategies']['SUPER3']['live']['challenger'],
        'vt8_super': super_daily['strategies']['SUPER8_VT44']['live']['vt'],
        'spy_close': super_daily['strategies']['SUPER3']['live']['spy_close'],
        'spy_sma50': super_daily['strategies']['SUPER3']['live']['spy_sma50'],
        'spy_bull': super_daily['strategies']['SUPER3']['live']['bull_regime'],
    }

    # Tracking performance vs SPY & QQQ benchmarks (since daily tracking start 2026-12-11 close & V2 launch 2026-12-18 close)
    eq_curves['SUPER8_B1_V2'] = eq_v2
    eq_curves['COMBO_A_AW'] = eq_ca
    eq_curves['SPY'] = c['SPY'].reindex(common_idx).ffill()
    eq_curves['QQQ'] = c['QQQ'].reindex(common_idx).ffill()

    track_start_str = '2026-12-11'   # Last close before daily tracking cron began (2026-12-12)
    v2_start_str = '2026-12-18'      # Last close before SUPER8_B1_V2 / COMBO_A_AW live tracking
    mtd_anchor = common_idx[common_idx < pd.Timestamp(year=last_dt.year, month=last_dt.month, day=1)][-1]
    ytd_anchor = common_idx[common_idx <= pd.Timestamp(f'{last_dt.year - 1}-12-31')][-1]
    q4_anchor = common_idx[common_idx <= pd.Timestamp('2026-09-30')][-1]
    tr_anchor = common_idx[common_idx <= pd.Timestamp(track_start_str)][-1]
    v2_anchor = common_idx[common_idx <= pd.Timestamp(v2_start_str)][-1]

    def _window_stats(ser: pd.Series, anchor: pd.Timestamp) -> tuple[float, float]:
        sub = ser.loc[anchor:]
        ret = float(sub.iloc[-1] / sub.iloc[0] - 1.0) if len(sub) >= 2 else 0.0
        dd = float((sub / sub.cummax() - 1.0).min()) if len(sub) >= 2 else 0.0
        return round(ret, 4), round(dd, 4)

    perf_rows: dict[str, dict] = {}
    for key in ['SUPER8_B1_V2', 'COMBO_A_AW', 'SUPER8_B1_EWMA', 'SUPER3_B1_EWMA', 'SPY', 'QQQ']:
        ser = eq_curves[key]
        r1d = round(float(ser.iloc[-1] / ser.iloc[-2] - 1.0), 4) if len(ser) >= 2 else 0.0
        r_tr, dd_tr = _window_stats(ser, tr_anchor)
        r_v2, dd_v2 = _window_stats(ser, v2_anchor)
        r_mtd, _ = _window_stats(ser, mtd_anchor)
        r_q4, dd_q4 = _window_stats(ser, q4_anchor)
        r_ytd, _ = _window_stats(ser, ytd_anchor)
        perf_rows[key] = {
            'ret_1d': r1d,
            'since_tracking': r_tr,
            'since_tracking_dd': dd_tr,
            'since_v2': r_v2,
            'since_v2_dd': dd_v2,
            'mtd': r_mtd,
            'q4_2026': r_q4,
            'q4_2026_dd': dd_q4,
            'ytd': r_ytd,
        }
    spy_tr = perf_rows['SPY']['since_tracking']
    qqq_tr = perf_rows['QQQ']['since_tracking']
    spy_v2 = perf_rows['SPY']['since_v2']
    qqq_v2 = perf_rows['QQQ']['since_v2']
    for key, row in perf_rows.items():
        row['vs_spy_tracking'] = round(row['since_tracking'] - spy_tr, 4)
        row['vs_qqq_tracking'] = round(row['since_tracking'] - qqq_tr, 4)
        row['vs_spy_v2'] = round(row['since_v2'] - spy_v2, 4)
        row['vs_qqq_v2'] = round(row['since_v2'] - qqq_v2, 4)

    tracking_performance = {
        'as_of': str(last_dt.date()),
        'tracking_start': str(tr_anchor.date()),
        'v2_start': str(v2_anchor.date()),
        'mtd_anchor': str(mtd_anchor.date()),
        'q4_anchor': str(q4_anchor.date()),
        'ytd_anchor': str(ytd_anchor.date()),
        'rows': perf_rows,
    }

    payload = {
        'generated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
        'as_of': str(last_dt.date()),
        'sensors': sensors,
        'tracking_performance': tracking_performance,
        'strategies': strategies_out,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + '\n')
    return payload


def main() -> None:
    out = compute_super_b1_ewma_live(refresh=True)
    print(f"Updated {OUT_JSON} (as_of={out['as_of']}):")
    for k, st in out['strategies'].items():
        lv = st['live']
        m6 = st['metrics_6y_live']
        w_s = ', '.join(f"{s} {w:.0%}" for s, w in lv['target_weights'].items())
        print(f"  {k:16s} | Regime={lv['regime']:4s} (since {lv['regime_since']}) | 6Y={m6['cagr']:+.1%} YTD={m6['ytd']:+.1%} Q4={m6['q4_2026']:+.1%} | Target={w_s} | Next={lv['next_open_order']['action']}")


if __name__ == '__main__':
    main()
