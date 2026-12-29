"""Production live tracker for our two 20-year Full-Cycle ETF Strategies:
  1. QLD_QQQ_3Tier   (Tax-Advantaged IRA/Roth Base: 3Tier_Vol(18%/28% +/-2%) + SMA200 across QLD / QQQ / SHV)
  2. ETF_LTCG_Lock   (Taxable Unlevered Slow Rotation: 7-ETF QQQ/XLK/SMH/IGV/XLV/XLE/GLD, 366d LTCG Lock + -8% TLH)

100% strictly causal (Close[t] -> Open[t+1] + 5bps/side).
Supports --no-refresh (uses local cached 20Y ETF panel) or live Yahoo Finance incremental refresh.

Outputs:
  - work/daily_w2_research/ETF_TAX_STRATEGIES_LIVE.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'work/daily_w2_research'
CACHE_PKL = OUT_DIR / 'etf_tracker_live_panel.pkl'
OUT_JSON = OUT_DIR / 'ETF_TAX_STRATEGIES_LIVE.json'

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(ROOT / 'work/monthly_1159_optimization'))

from run_10y_sharpe_study import stats

TRACKER_SYMS = ['SPY', 'QQQ', 'QLD', 'XLK', 'SMH', 'IGV', 'XLV', 'XLE', 'GLD', 'TLT', 'SHV']
LTCG_POOL = ['QQQ', 'XLK', 'SMH', 'IGV', 'XLV', 'XLE', 'GLD']


def load_or_refresh_etf_panel(refresh: bool = True) -> dict[str, pd.DataFrame]:
    """Load cached 20Y ETF panel or refresh via yfinance. Seeds from existing caches if available."""
    if not refresh and CACHE_PKL.exists():
        return pickle.loads(CACHE_PKL.read_bytes())

    # If refresh=False and CACHE_PKL doesn't exist yet, try merging existing 20Y caches first
    if not refresh and not CACHE_PKL.exists():
        p1 = OUT_DIR / 'etf_qqq_qld_20y.pkl'
        p2 = OUT_DIR / 'etf_taxable_growth_20y.pkl'
        if p1.exists() and p2.exists():
            d1 = pickle.loads(p1.read_bytes())
            d2 = pickle.loads(p2.read_bytes())
            adj = d2['adj'].copy()
            adj_open = d2['adj_open'].copy()
            for sym in ('QLD', 'TLT'):
                if sym in d1['adj'].columns and sym not in adj.columns:
                    adj[sym] = d1['adj'][sym].reindex(adj.index).ffill(limit=5)
                    adj_open[sym] = d1['adj_open'][sym].reindex(adj_open.index).ffill(limit=5)
            adj = adj.reindex(columns=TRACKER_SYMS)
            adj_open = adj_open.reindex(columns=TRACKER_SYMS)
            res = {'adj': adj, 'adj_open': adj_open}
            CACHE_PKL.write_bytes(pickle.dumps(res))
            return res

    print(f'[etf-tracker] Refreshing 20Y daily ETF data ({len(TRACKER_SYMS)} tickers) via yfinance...', flush=True)
    raw = yf.download(TRACKER_SYMS, start='2005-01-01', auto_adjust=False, progress=False, threads=True)
    adj = raw['Adj Close'].reindex(columns=TRACKER_SYMS).ffill(limit=5)
    close = raw['Close'].reindex(columns=TRACKER_SYMS).ffill(limit=5)
    opn = raw['Open'].reindex(columns=TRACKER_SYMS).ffill(limit=5)
    ratio = adj / close.replace(0.0, np.nan)
    adj_open = opn * ratio
    first_shv = adj['SHV'].first_valid_index()
    if first_shv is not None:
        adj.loc[:first_shv, 'SHV'] = adj.loc[first_shv, 'SHV']
        adj_open.loc[:first_shv, 'SHV'] = adj_open.loc[first_shv, 'SHV']
    # Drop trailing rows where QQQ has no price
    valid_idx = adj['QQQ'].dropna().index
    adj = adj.loc[valid_idx]
    adj_open = adj_open.loc[valid_idx]
    res = {'adj': adj, 'adj_open': adj_open}
    CACHE_PKL.write_bytes(pickle.dumps(res))
    return res


def run_qld_qqq_3tier_live(
    adj: pd.DataFrame,
    adj_open: pd.DataFrame,
    start_date: str = '2007-06-01',
    vol_lo: float = 0.18,
    vol_hi: float = 0.28,
    vol_hyst: float = 0.02,
    fee_bps: float = 5.0,
) -> dict:
    """Exact causal simulation + live next-open signal for 3Tier_Vol(18%/28% +/-2%) + SMA200."""
    cols = ['QQQ', 'QLD', 'SHV']
    c2i = {c: i for i, c in enumerate(cols)}
    A = adj[cols].to_numpy(float)
    O = adj_open[cols].to_numpy(float)
    idx = adj.index
    t0 = int(idx.searchsorted(pd.Timestamp(start_date)))
    t1 = len(idx) - 1
    fee = fee_bps / 10000.0

    qqq_s = adj['QQQ']
    q_px = qqq_s.to_numpy(float)
    sma200 = qqq_s.rolling(200).mean().to_numpy(float)
    sma50 = qqq_s.rolling(50).mean().to_numpy(float)
    vol21 = (qqq_s.pct_change().fillna(0.0).rolling(21).std() * np.sqrt(252.0)).to_numpy(float)

    def eval_mode(t: int, prev_mode: str) -> tuple[str, dict[str, float]]:
        v = float(vol21[t]) if np.isfinite(vol21[t]) else 0.20
        above200 = bool(np.isfinite(sma200[t]) and q_px[t] > sma200[t])
        mode = prev_mode
        if mode == 'QLD':
            if v > vol_hi_up_qld(vol_lo, vol_hyst):
                mode = 'QQQ'
        elif mode == 'QQQ':
            if v < vol_lo - vol_hyst and above200:
                mode = 'QLD'
            elif v > vol_hi + vol_hyst:
                mode = 'DEF'
        else:  # DEF
            if v < vol_hi - vol_hyst:
                mode = 'QQQ'
        if mode == 'QLD':
            tw = {'QLD': 1.0}
        elif mode == 'QQQ':
            tw = {'QQQ': 1.0}
        else:
            tw = {'QQQ': 0.5, 'SHV': 0.5} if above200 else {'SHV': 1.0}
        return mode, tw

    def vol_hi_up_qld(vlo, hyst):
        return vlo + hyst

    cur_mode, init_tw = eval_mode(t0, 'QQQ')
    w_cur = np.array([init_tw.get(c, 0.0) for c in cols], dtype=float)
    nav = np.ones(t1 - t0 + 1)
    log: list[dict] = [{
        'signal_date': str(idx[t0].date()),
        'exec_date': str(idx[t0].date()),
        'mode': cur_mode,
        'weights': {k: round(v, 4) for k, v in init_tw.items() if v > 1e-4},
        'vol21': round(float(vol21[t0]), 4),
        'qqq_above_sma200': bool(q_px[t0] > sma200[t0]),
    }]
    last_entry_date = str(idx[t0].date())
    last_entry_nav = 1.0
    n_trades = 0
    cur_tw = dict(init_tw)

    for t in range(t0, t1):
        new_mode, new_tw = eval_mode(t, cur_mode)
        w_next = np.array([new_tw.get(c, 0.0) for c in cols], dtype=float)

        ov = np.where((A[t] > 0) & np.isfinite(O[t + 1]), O[t + 1] / A[t] - 1.0, 0.0)
        intra = np.where((O[t + 1] > 0) & np.isfinite(A[t + 1]), A[t + 1] / O[t + 1] - 1.0, 0.0)
        r_ov = float(np.dot(w_cur, ov))
        w_drifted = w_cur * (1.0 + ov)
        w_drifted /= max(float(w_drifted.sum()), 1e-12)

        turn = float(np.abs(w_next - w_drifted).sum())
        if turn > 0.05:
            n_trades += 1
            cost = turn * fee
            cur_mode = new_mode
            cur_tw = dict(new_tw)
            last_entry_date = str(idx[t + 1].date())
            last_entry_nav = nav[t - t0] * (1.0 + r_ov) * (1.0 - cost)
            log.append({
                'signal_date': str(idx[t].date()),
                'exec_date': str(idx[t + 1].date()),
                'mode': cur_mode,
                'weights': {k: round(v, 4) for k, v in cur_tw.items() if v > 1e-4},
                'vol21': round(float(vol21[t]), 4),
                'qqq_above_sma200': bool(q_px[t] > sma200[t]),
            })
        else:
            w_next = w_drifted
            cost = 0.0
            cur_mode = new_mode

        r_in = float(np.dot(w_next, intra))
        nav[t + 1 - t0] = nav[t - t0] * (1.0 + r_ov) * (1.0 - cost) * (1.0 + r_in)
        w_cur = w_next * (1.0 + intra)
        w_cur /= max(float(w_cur.sum()), 1e-12)

    # Evaluate latest close t1 for tomorrow's next-open action!
    next_mode, next_tw = eval_mode(t1, cur_mode)
    w_next_t1 = np.array([next_tw.get(c, 0.0) for c in cols], dtype=float)
    action = 'SWITCH' if float(np.abs(w_next_t1 - w_cur).sum()) > 0.05 else 'HOLD'

    nav_s = pd.Series(nav, index=idx[t0:t1 + 1])
    rf = adj['SHV']
    m_full = stats(nav_s, rf, start_date, str(idx[t1].date()))
    m_10y = stats(nav_s, rf, '2016-08-17', str(idx[t1].date()))
    yr_cur = idx[t1].year
    prev_yr = nav_s[nav_s.index.year < yr_cur]
    ytd = float(nav_s.iloc[-1] / prev_yr.iloc[-1] - 1.0) if len(prev_yr) > 0 else 0.0
    q4_ret = float(nav_s.iloc[-1] / nav_s.loc['2026-09-30'] - 1.0) if pd.Timestamp('2026-09-30') in nav_s.index else None
    yrs = (idx[t1] - idx[t0]).days / 365.25

    # Human-readable next trigger hint
    if cur_mode == 'DEF':
        trigger_hint = f'当 QQQ 21日波动率回落至 < {(vol_hi - vol_hyst):.0%} 时切回 100% QQQ（当前 {vol21[t1]:.1%}）；或若 QQQ 站上 SMA200 (${sma200[t1]:.2f}) 先恢复 50% QQQ + 50% SHV'
    elif cur_mode == 'QQQ':
        trigger_hint = f'升档 QLD 条件：Vol21 < {(vol_lo - vol_hyst):.0%} 且 QQQ > SMA200 (${sma200[t1]:.2f})；降档防守条件：Vol21 > {(vol_hi + vol_hyst):.0%}'
    else:
        trigger_hint = f'降档回 QQQ 条件：Vol21 > {(vol_lo + vol_hyst):.0%}（当前 {vol21[t1]:.1%}）'

    return {
        'name': 'QLD_QQQ_3Tier',
        'label': '免税/IRA 三档控波切换（Vol 18%/28% ±2% + SMA200）',
        'as_of': str(idx[t1].date()),
        'metrics': {
            'full_19_5y': {k: round(float(m_full[k]), 4) for k in ('cagr', 'sharpe', 'dd', 'calmar', 'vol')},
            'recent_10_3y': {k: round(float(m_10y[k]), 4) for k in ('cagr', 'sharpe', 'dd', 'calmar')},
            'multiple_19_5y': round(float(nav_s.iloc[-1]), 2),
            'ytd': round(ytd, 4),
            'q4_2026': round(q4_ret, 4) if q4_ret is not None else None,
            'trades_per_year': round(n_trades / max(yrs, 0.1), 1),
        },
        'live': {
            'mode': cur_mode,
            'current_weights': {cols[i]: round(float(w_cur[i]), 4) for i in range(len(cols)) if w_cur[i] > 1e-4},
            'entry_date': last_entry_date,
            'trade_return': round(float(nav_s.iloc[-1] / last_entry_nav - 1.0), 4),
            'qqq_close': round(float(q_px[t1]), 2),
            'qqq_sma50': round(float(sma50[t1]), 2),
            'qqq_sma200': round(float(sma200[t1]), 2),
            'qqq_above_sma200': bool(q_px[t1] > sma200[t1]),
            'qqq_vol21': round(float(vol21[t1]), 4),
            'next_open_action': action,
            'next_open_weights': {k: round(v, 4) for k, v in next_tw.items() if v > 1e-4},
            'trigger_hint': trigger_hint,
        },
        'recent_trades': log[-8:],
    }


def run_etf_ltcg_lock_live(
    adj: pd.DataFrame,
    adj_open: pd.DataFrame,
    start_date: str = '2007-06-01',
    ltcg_lock_days: int = 366,
    tlh_loss_thr: float = -0.08,
    fee_bps: float = 5.0,
) -> dict:
    """Exact causal lot-level simulation + live preview for Taxable Unlevered ETF_LTCG_Lock K=1 (7-ETF)."""
    from backtest_taxable_unlevered import sim_ltcg_aware_etf_rotation

    idx = adj.index
    t0 = int(idx.searchsorted(pd.Timestamp(start_date)))
    t1 = len(idx) - 1
    fee = fee_bps / 10000.0

    mom252 = (adj[LTCG_POOL].shift(21) / adj[LTCG_POOL].shift(252) - 1.0)
    mom126 = adj[LTCG_POOL].pct_change(126)
    score = 0.5 * mom252 + 0.5 * mom126

    # Re-run exact pre-tax lot state to extract exact live holding, buy_date, cost basis, and trade log!
    sc0 = score.iloc[t0].dropna().sort_values(ascending=False)
    cur_sym = str(sc0.index[0])
    buy_date = idx[t0]
    buy_px = float(adj.iloc[t0][cur_sym])
    shares = (1.0 - fee) / buy_px
    basis = 1.0
    nav = np.ones(t1 - t0 + 1)
    log: list[dict] = [{
        'signal_date': str(idx[t0].date()),
        'exec_date': str(idx[t0].date()),
        'action': 'INIT',
        'out': None,
        'in': cur_sym,
        'held_days': 0,
        'trade_ret': 0.0,
    }]

    for step, t in enumerate(range(t0, t1)):
        dt, dt_next = idx[t], idx[t + 1]
        if dt.month != dt_next.month:
            sc = score.iloc[t].dropna().sort_values(ascending=False)
            ranked = list(sc.index)
            rk = ranked.index(cur_sym) + 1 if cur_sym in ranked else 999
            cur_px = float(adj.iloc[t][cur_sym])
            cur_ret = cur_px / buy_px - 1.0
            held_days = (dt_next - buy_date).days
            sell_tag = None
            if rk > 1:
                if cur_ret <= tlh_loss_thr:
                    sell_tag = 'TLH_ST_LOSS'
                elif held_days >= ltcg_lock_days:
                    sell_tag = 'LTCG_ROTATE'
            if sell_tag is not None:
                sell_o = float(adj_open.iloc[t + 1][cur_sym])
                proceeds = shares * sell_o * (1.0 - fee)
                real_ret = proceeds / basis - 1.0
                new_sym = str(ranked[0])
                buy_o = float(adj_open.iloc[t + 1][new_sym])
                log.append({
                    'signal_date': str(dt.date()),
                    'exec_date': str(dt_next.date()),
                    'action': sell_tag,
                    'out': cur_sym,
                    'in': new_sym,
                    'held_days': held_days,
                    'trade_ret': round(float(real_ret), 4),
                })
                cur_sym = new_sym
                buy_date = dt_next
                buy_px = buy_o
                basis = proceeds
                shares = proceeds * (1.0 - fee) / buy_o
        nav[step + 1] = shares * float(adj.iloc[t + 1][cur_sym])

    # Compute exact after-tax metrics (35% ST/23.8% LT and 45% ST/33.3% LT) via audited simulator
    end_s = str(idx[t1].date())
    at35_20 = sim_ltcg_aware_etf_rotation(adj, adj_open, LTCG_POOL, start_date, end_s, top_k=1, stcg_rate=0.35, ltcg_rate=0.238, ltcg_lock_days=ltcg_lock_days, tlh_loss_thr=tlh_loss_thr)
    at45_20 = sim_ltcg_aware_etf_rotation(adj, adj_open, LTCG_POOL, start_date, end_s, top_k=1, stcg_rate=0.45, ltcg_rate=0.333, ltcg_lock_days=ltcg_lock_days, tlh_loss_thr=tlh_loss_thr)
    at35_10 = sim_ltcg_aware_etf_rotation(adj, adj_open, LTCG_POOL, '2016-08-17', end_s, top_k=1, stcg_rate=0.35, ltcg_rate=0.238, ltcg_lock_days=ltcg_lock_days, tlh_loss_thr=tlh_loss_thr)

    nav_s = pd.Series(nav, index=idx[t0:t1 + 1])
    rf = adj['SHV']
    m_full = stats(nav_s, rf, start_date, end_s)
    m_10y = stats(nav_s, rf, '2016-08-17', end_s)
    yr_cur = idx[t1].year
    prev_yr = nav_s[nav_s.index.year < yr_cur]
    ytd = float(nav_s.iloc[-1] / prev_yr.iloc[-1] - 1.0) if len(prev_yr) > 0 else 0.0
    q4_ret = float(nav_s.iloc[-1] / nav_s.loc['2026-09-30'] - 1.0) if pd.Timestamp('2026-09-30') in nav_s.index else None

    # Live diagnostics & 7-ETF leaderboard as of t1
    sc_now = score.iloc[t1].dropna().sort_values(ascending=False)
    ranked_now = list(sc_now.index)
    cur_rk = ranked_now.index(cur_sym) + 1 if cur_sym in ranked_now else 999
    cur_px = float(adj.iloc[t1][cur_sym])
    unr_ret = cur_px / buy_px - 1.0
    held_days_now = (idx[t1] - buy_date).days
    ltcg_unlock_date = str((buy_date + pd.Timedelta(days=ltcg_lock_days)).date())
    days_to_ltcg = max(0, ltcg_lock_days - held_days_now)

    pair_tlh_map = {
        'XLK': 'VGT', 'VGT': 'XLK',
        'SMH': 'SOXX', 'SOXX': 'SMH',
        'XLE': 'VDE', 'VDE': 'XLE',
        'XLV': 'VHT', 'VHT': 'XLV',
        'QQQ': 'VUG', 'VUG': 'QQQ',
    }
    twin_sym = pair_tlh_map.get(cur_sym)
    pair_tlh_triggered = bool(cur_rk == 1 and held_days_now < ltcg_lock_days and unr_ret <= tlh_loss_thr and twin_sym is not None)
    if pair_tlh_triggered:
        pair_tlh_preview = f'⚠️ 触发 Pair-TLH 无缝收割税损：{cur_sym} ({unr_ret:+.1%} <= -8%，仍居#1) → 换入孪生标的 {twin_sym}（合规避开 30 天 Wash Sale）'
    elif twin_sym is not None and held_days_now < ltcg_lock_days:
        pair_tlh_preview = f'未触发（若浮亏跌破 -8.0%，可无缝切换至孪生 ETF `{twin_sym}` 收割短期税损并保留敞口）'
    else:
        pair_tlh_preview = '不适用（已满 366 天或无孪生标的）'

    # Month-end preview action (if today were month-end!)
    if cur_rk == 1:
        me_action = 'HOLD（当前持仓仍居 7-ETF 第 1 名）'
    elif unr_ret <= tlh_loss_thr:
        me_action = f'⚠️ 若月末保持此状态：触发 TLH 短期止损换仓（{cur_sym} {unr_ret:+.1%} <= -8%）→ {ranked_now[0]}'
    elif held_days_now >= ltcg_lock_days:
        me_action = f'✅ 若月末保持此状态：已满 366 天 LTCG，月末换仓 {cur_sym} → {ranked_now[0]}'
    else:
        me_action = f'🔒 维持持仓（盈利锁 366 天保护中，还差 {days_to_ltcg} 天解锁 LTCG；月末即使非第 1 名也不卖）'

    leaderboard = []
    for i, sym in enumerate(ranked_now, 1):
        leaderboard.append({
            'rank': i,
            'symbol': sym,
            'score': round(float(sc_now[sym]), 4),
            'mom6m': round(float(mom126.iloc[t1][sym]), 4),
            'mom12_1m': round(float(mom252.iloc[t1][sym]), 4),
            'close': round(float(adj.iloc[t1][sym]), 2),
            'is_held': (sym == cur_sym),
        })

    return {
        'name': 'ETF_LTCG_Lock_K1',
        'label': '应税账户无杠杆 7-ETF 慢轮动（盈利锁 366 天 LTCG + 亏损 -8% TLH）',
        'as_of': end_s,
        'metrics': {
            'full_19_5y_pre': {k: round(float(m_full[k]), 4) for k in ('cagr', 'sharpe', 'dd', 'calmar', 'vol')},
            'recent_10_3y_pre': {k: round(float(m_10y[k]), 4) for k in ('cagr', 'sharpe', 'dd', 'calmar')},
            'after_tax_19_5y_35': {'cagr': round(float(at35_20['end_liq_cagr']), 4), 'mult': round(float(at35_20['end_liq_mult']), 2)},
            'after_tax_19_5y_45': {'cagr': round(float(at45_20['end_liq_cagr']), 4), 'mult': round(float(at45_20['end_liq_mult']), 2)},
            'after_tax_10_3y_35': {'cagr': round(float(at35_10['end_liq_cagr']), 4), 'mult': round(float(at35_10['end_liq_mult']), 2)},
            'total_sells_19_5y': at35_20['n_sells'],
            'ltcg_sells': at35_20['ltcg_sells'],
            'tlh_sells': at35_20['tlh_sells'],
            'ytd': round(ytd, 4),
            'q4_2026': round(q4_ret, 4) if q4_ret is not None else None,
        },
        'live': {
            'held_symbol': cur_sym,
            'held_rank': cur_rk,
            'buy_date': str(buy_date.date()),
            'buy_price': round(buy_px, 2),
            'current_close': round(cur_px, 2),
            'unrealized_return': round(float(unr_ret), 4),
            'held_days': held_days_now,
            'ltcg_unlocked': (held_days_now >= ltcg_lock_days),
            'ltcg_unlock_date': ltcg_unlock_date,
            'days_to_ltcg': days_to_ltcg,
            'leader_symbol': ranked_now[0],
            'month_end_preview': me_action,
            'pair_tlh_twin': twin_sym,
            'pair_tlh_triggered': pair_tlh_triggered,
            'pair_tlh_preview': pair_tlh_preview,
            'leaderboard': leaderboard,
        },
        'recent_trades': log[-8:],
    }


def compute_etf_tax_strategies_live(refresh: bool = True) -> dict:
    data = load_or_refresh_etf_panel(refresh=refresh)
    adj, adj_open = data['adj'], data['adj_open']
    qld_res = run_qld_qqq_3tier_live(adj, adj_open)
    ltcg_res = run_etf_ltcg_lock_live(adj, adj_open)
    payload = {
        'generated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
        'as_of': qld_res['as_of'],
        'qld_qqq_3tier': qld_res,
        'etf_ltcg_lock': ltcg_res,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-refresh', action='store_true', help='Use cached 20Y ETF panel without Yahoo download')
    args = ap.parse_args()
    out = compute_etf_tax_strategies_live(refresh=not args.no_refresh)
    q = out['qld_qqq_3tier']
    l = out['etf_ltcg_lock']
    print(f"[ETF Tracker as_of={out['as_of']}]")
    print(f"  1) QLD_QQQ_3Tier: mode={q['live']['mode']} weights={q['live']['current_weights']} next={q['live']['next_open_action']} | 19.5Y={q['metrics']['full_19_5y']['cagr']:+.1%}/Shp {q['metrics']['full_19_5y']['sharpe']:.3f}/DD {q['metrics']['full_19_5y']['dd']:+.1%}")
    print(f"  2) ETF_LTCG_Lock: held={l['live']['held_symbol']} (#{l['live']['held_rank']}, bought {l['live']['buy_date']}, {l['live']['held_days']}d, {l['live']['unrealized_return']:+.1%}) | leader={l['live']['leader_symbol']} | 19.5Y AT35%={l['metrics']['after_tax_19_5y_35']['cagr']:+.2%} ({l['metrics']['after_tax_19_5y_35']['mult']:.1f}x)")
    print(f"Saved -> {OUT_JSON}")


if __name__ == '__main__':
    main()
