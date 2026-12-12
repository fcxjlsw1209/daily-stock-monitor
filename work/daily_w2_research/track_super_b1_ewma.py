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
SECS9 = ['XLK', 'XLV', 'XLF', 'XLE', 'XLI', 'XLY', 'XLP', 'XLU', 'XLB']

# Verified 19.5Y full-cycle reference metrics (2007-06-01 -> 2026-12-11, cached audit)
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
    # Only treat the very last index date as month-end if it is actually the last business day of the month,
    # and as week-end if it is Friday (weekday == 4) or next business day is in a new week.
    last_dt = idx[-1]
    me_set = set(me_list.tolist())
    if last_dt in me_set:
        # Check if month is actually completed (next calendar day is month+1 or weekend before month+1)
        next_bday = last_dt + pd.offsets.BDay(1)
        if next_bday.month == last_dt.month:
            me_set.discard(last_dt)
    we_set = set(we_list.tolist())
    if last_dt in we_set and last_dt.weekday() < 4:
        # Mid-week (Mon-Thu): week not closed yet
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

    # Global live sensor dashboard
    gld_ma63 = float(c['GLD'].rolling(63).mean().loc[last_dt])
    ief_ma63 = float(c['IEF'].rolling(63).mean().loc[last_dt])
    tlt_ma63 = float(c['TLT'].rolling(63).mean().loc[last_dt])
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
        'p2_live_weights': _clean_weights(w_p2.loc[last_dt]),
        'watchlist_super': super_daily['strategies']['SUPER3']['live']['watchlist'],
        'challenger_super': super_daily['strategies']['SUPER3']['live']['challenger'],
        'vt8_super': super_daily['strategies']['SUPER8_VT44']['live']['vt'],
        'spy_close': super_daily['strategies']['SUPER3']['live']['spy_close'],
        'spy_sma50': super_daily['strategies']['SUPER3']['live']['spy_sma50'],
        'spy_bull': super_daily['strategies']['SUPER3']['live']['bull_regime'],
    }

    payload = {
        'generated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
        'as_of': str(last_dt.date()),
        'sensors': sensors,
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
