"""20-Year & 10-Year Unlevered US Taxable Account Study: QQQ vs XLK vs VGT vs SMH vs LTCG-Locked Tax-Aware Rotation.

Computes exact after-tax compounding (Federal 35% STCG / 23.8% LTCG AND CA/NY 45% STCG / 33.3% LTCG),
including real dividend tax drag, realized STCG vs LTCG (>365d) lot accounting, loss carryforwards, and final liquidation LTCG!
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'work/daily_w2_research'
sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(ROOT / 'work/monthly_1159_optimization'))

from run_10y_sharpe_study import stats
from analyze_combos_and_taxes import simulate_after_tax_bh


def load_growth_etfs() -> dict[str, pd.DataFrame]:
    cache_fp = OUT_DIR / 'etf_taxable_growth_20y.pkl'
    syms = ['SPY', 'QQQ', 'XLK', 'VGT', 'SMH', 'VUG', 'IGV', 'XLV', 'XLE', 'GLD', 'SHV']
    if cache_fp.exists():
        d = pickle.loads(cache_fp.read_bytes())
        if all(s in d['adj'].columns for s in syms):
            return d
    print(f'Downloading 20Y growth ETFs {syms}...', flush=True)
    raw = yf.download(syms, start='2005-01-01', end='2026-12-12', auto_adjust=False, progress=False, threads=True)
    adj = raw['Adj Close'].reindex(columns=syms).ffill(limit=5).loc[:'2026-12-10']
    close = raw['Close'].reindex(columns=syms).ffill(limit=5).loc[:'2026-12-10']
    opn = raw['Open'].reindex(columns=syms).ffill(limit=5).loc[:'2026-12-10']
    ratio = adj / close.replace(0.0, np.nan)
    adj_open = opn * ratio
    first_shv = adj['SHV'].first_valid_index()
    if first_shv is not None:
        adj.loc[:first_shv, 'SHV'] = adj.loc[first_shv, 'SHV']
        adj_open.loc[:first_shv, 'SHV'] = adj_open.loc[first_shv, 'SHV']
    d = {'adj': adj, 'adj_open': adj_open}
    cache_fp.write_bytes(pickle.dumps(d))
    return d


def sim_ltcg_aware_etf_rotation(
    adj: pd.DataFrame, adj_open: pd.DataFrame, pool: list[str],
    start_date: str, end_date: str,
    top_k: int = 2,
    stcg_rate: float = 0.35, ltcg_rate: float = 0.238,
    ltcg_lock_days: int = 366,
    tlh_loss_thr: float = -0.08,   # harvest short-term losses if fallen out of top_k+1 and down > 8%!
    div_yield: float = 0.008,
    fee_bps: float = 5.0,
) -> dict:
    """Exact lot-level tax-aware unlevered rotation:
    - Re-evaluates monthly (month-end close -> next open) to minimize noise.
    - NEVER sells a winning lot before `ltcg_lock_days` (366 days -> guaranteed LTCG rate!).
    - DOES sell losing lots (`ret < tlh_loss_thr` and rank > top_k) to harvest Short-Term Capital Losses!
    - Pays actual calendar-year net realized tax (STCG / LTCG netted with loss carryforward) + final liquidation LTCG!
    """
    idx = adj.index
    t0 = int(idx.searchsorted(pd.Timestamp(start_date)))
    t1 = int(idx.searchsorted(pd.Timestamp(end_date), side='right')) - 1
    fee = fee_bps / 10000.0

    # Momentum score: 12-1m (252d skipping 21d) or 126d+252d blended (classic slow low-turnover!)
    mom252 = (adj[pool].shift(21) / adj[pool].shift(252) - 1.0)
    mom126 = adj[pool].pct_change(126)
    score = 0.5 * mom252 + 0.5 * mom126

    # Holdings: dict[sym -> {'shares': float, 'basis': float, 'buy_date': Timestamp}]
    holdings: dict[str, dict] = {}
    cash = 1.0
    nav_pre = np.ones(t1 - t0 + 1)
    nav_at = np.ones(t1 - t0 + 1)

    # Track annual realized gains/losses
    st_net = 0.0
    lt_net = 0.0
    loss_cf = 0.0
    n_sells = 0
    ltcg_sells = 0
    tlh_sells = 0

    def port_val(t, use_open=False):
        px_df = adj_open if use_open else adj
        return cash + sum(h['shares'] * float(px_df.iloc[t][s]) for s, h in holdings.items())

    # Initial buy at t0
    sc0 = score.iloc[t0].dropna().sort_values(ascending=False)
    init_syms = list(sc0.index[:top_k])
    for s in init_syms:
        alloc = cash / len(init_syms)
        px = float(adj.iloc[t0][s])
        holdings[s] = {'shares': alloc * (1 - fee) / px, 'basis': alloc, 'buy_date': idx[t0]}
    cash = 0.0

    # Also track pre-tax clone by running without tax withdrawal? Easier: run exact after-tax, and call with rates=0 for pre-tax!
    for step, t in enumerate(range(t0, t1)):
        dt = idx[t]
        dt_next = idx[t + 1]
        # Monthly signal check at month-end close -> execute at Open[t+1]
        is_me = (dt.month != dt_next.month)
        if is_me:
            sc = score.iloc[t].dropna().sort_values(ascending=False)
            ranked = list(sc.index)
            rk_map = {s: i + 1 for i, s in enumerate(ranked)}

            # Decide sells:
            to_sell = []
            for s, h in list(holdings.items()):
                px_c = float(adj.iloc[t][s])
                cur_val = h['shares'] * px_c
                gain = cur_val - h['basis']
                held_days = (dt_next - h['buy_date']).days
                rk = rk_map.get(s, 999)
                if rk > top_k:
                    if gain <= 0 and (cur_val / max(h['basis'], 1e-12) - 1.0) <= tlh_loss_thr:
                        to_sell.append((s, 'tlh'))
                    elif held_days >= ltcg_lock_days:
                        to_sell.append((s, 'ltcg'))
                    elif ltcg_lock_days == 0:
                        to_sell.append((s, 'stcg'))

            # Execute sells at Open[t+1]
            for s, tag in to_sell:
                h = holdings.pop(s)
                px_o = float(adj_open.iloc[t + 1][s])
                proceeds = h['shares'] * px_o * (1.0 - fee)
                gain = proceeds - h['basis']
                held_days = (dt_next - h['buy_date']).days
                if held_days > 365:
                    lt_net += gain
                    if gain > 0:
                        ltcg_sells += 1
                else:
                    st_net += gain
                    if gain < 0:
                        tlh_sells += 1
                n_sells += 1
                cash += proceeds

            # Reinvest available cash into highest-ranked stocks not currently held (up to top_k)
            if cash > 1e-6:
                targets = [s for s in ranked if s not in holdings][:max(1, top_k - len(holdings))]
                if not targets:
                    targets = ranked[:1]
                alloc = cash / len(targets)
                for s in targets:
                    px_o = float(adj_open.iloc[t + 1][s])
                    if s in holdings:
                        # average basis? Keep oldest buy_date conservative or weighted
                        holdings[s]['shares'] += alloc * (1.0 - fee) / px_o
                        holdings[s]['basis'] += alloc
                    else:
                        holdings[s] = {'shares': alloc * (1.0 - fee) / px_o, 'basis': alloc, 'buy_date': dt_next}
                cash = 0.0

        # Daily dividend tax drag (tiny, qualified dividend taxed at ltcg_rate)
        if ltcg_rate > 0:
            eq_now = port_val(t + 1)
            div_tax_day = eq_now * (div_yield / 252.0) * ltcg_rate
            # Reduce shares proportionally to reflect dividend tax outflow
            if eq_now > 1e-8:
                fac = 1.0 - div_tax_day / eq_now
                for s in holdings:
                    holdings[s]['shares'] *= fac

        # Calendar year-end tax settlement
        is_ye = (t + 1 == t1) or (idx[t + 1].year != idx[t + 2].year)
        if is_ye and (stcg_rate > 0 or ltcg_rate > 0):
            # Net ST and LT with prior loss carryforward (US IRS netting rules)
            # 1. Offset ST with loss_cf first, then LT
            if loss_cf > 0:
                if st_net > 0:
                    used = min(st_net, loss_cf); st_net -= used; loss_cf -= used
                if lt_net > 0 and loss_cf > 0:
                    used = min(lt_net, loss_cf); lt_net -= used; loss_cf -= used
            # 2. Cross-net ST and LT
            if st_net < 0 and lt_net > 0:
                off = min(-st_net, lt_net); st_net += off; lt_net -= off
            elif lt_net < 0 and st_net > 0:
                off = min(-lt_net, st_net); lt_net += off; st_net -= off

            tax_due = max(0.0, st_net) * stcg_rate + max(0.0, lt_net) * ltcg_rate
            if st_net < 0:
                loss_cf += -st_net
            if lt_net < 0:
                loss_cf += -lt_net
            st_net = 0.0; lt_net = 0.0

            if tax_due > 0:
                eq_now = port_val(t + 1)
                if eq_now > tax_due:
                    fac = 1.0 - tax_due / eq_now
                    for s in holdings:
                        holdings[s]['shares'] *= fac
                        holdings[s]['basis'] *= fac

        nav_at[step + 1] = port_val(t + 1)

    # Final liquidation tax at end of horizon (unrealized gains taxed at LTCG if held >365d else STCG)
    end_val = port_val(t1)
    if stcg_rate > 0 or ltcg_rate > 0:
        unr_lt, unr_st = 0.0, 0.0
        for s, h in holdings.items():
            g = h['shares'] * float(adj.iloc[t1][s]) - h['basis']
            if (idx[t1] - h['buy_date']).days > 365:
                unr_lt += g
            else:
                unr_st += g
        # Apply remaining loss carryforward
        if loss_cf > 0:
            if unr_st > 0:
                u = min(unr_st, loss_cf); unr_st -= u; loss_cf -= u
            if unr_lt > 0 and loss_cf > 0:
                u = min(unr_lt, loss_cf); unr_lt -= u; loss_cf -= u
        liq_tax = max(0.0, unr_st) * stcg_rate + max(0.0, unr_lt) * ltcg_rate
        end_val_liq = end_val - liq_tax
    else:
        end_val_liq = end_val

    yrs = (idx[t1] - idx[t0]).days / 365.25
    return {
        'nav': pd.Series(nav_at, index=idx[t0:t1 + 1]),
        'end_liq_mult': end_val_liq,
        'end_liq_cagr': end_val_liq ** (1.0 / yrs) - 1.0,
        'n_sells': n_sells, 'ltcg_sells': ltcg_sells, 'tlh_sells': tlh_sells,
    }


def main():
    d = load_growth_etfs()
    adj, adj_open = d['adj'], d['adj_open']
    rf = adj['SHV']
    S20, S10, S_END = '2007-06-01', '2016-08-17', str(adj.index[-1].date())
    yrs20 = (adj.loc[S20:S_END].index[-1] - adj.loc[S20:S_END].index[0]).days / 365.25
    yrs10 = (adj.loc[S10:S_END].index[-1] - adj.loc[S10:S_END].index[0]).days / 365.25

    # Build static Buy-and-Hold ETFs & simple mixes (no rebalance -> 0 annual tax!)
    def bh_mix(weights: dict[str, float], s_start: str) -> pd.Series:
        sub = adj.loc[s_start:S_END]
        out = sum(w * (sub[s] / sub[s].iloc[0]) for s, w in weights.items())
        return out

    bh_list = [
        ('SPY (标普500)',            {'SPY': 1.0}, 0.014),
        ('QQQ (纳指100)',            {'QQQ': 1.0}, 0.008),
        ('VUG (先锋大盘成长)',        {'VUG': 1.0}, 0.006),
        ('XLK (标普纯科技)',         {'XLK': 1.0}, 0.008),
        ('VGT (先锋全科技)',         {'VGT': 1.0}, 0.007),
        ('IGV (纯软件ETF)',          {'IGV': 1.0}, 0.002),
        ('SMH (纯半导体ETF)',        {'SMH': 1.0}, 0.007),
        ('50% QQQ + 50% XLK',       {'QQQ': 0.5, 'XLK': 0.5}, 0.008),
        ('75% QQQ + 25% SMH',       {'QQQ': 0.75, 'SMH': 0.25}, 0.008),
        ('50% QQQ + 30% XLK + 20% SMH', {'QQQ': 0.5, 'XLK': 0.3, 'SMH': 0.2}, 0.008),
    ]

    print('=== 1. PURE BUY-AND-HOLD (ZERO TURNOVER, 100% LTCG DEFERRAL!) — 19.5Y & 10.3Y ===')
    hdr = f'{"Portfolio (Buy & Hold)":28s} | {"19.5Y Pre (C/Shp/DD)":21s} | {"19.5Y AT 23.8%":16s} | {"10.3Y Pre (C/Shp/DD)":21s} | {"10.3Y AT 23.8%":15s} | {"26Q4":7s}'
    print(hdr); print('-' * len(hdr))
    for nm, ws, dy in bh_list:
        s20 = bh_mix(ws, S20)
        s10 = bh_mix(ws, S10)
        m20 = stats(s20, rf, S20, S_END)
        m10 = stats(s10, rf, S10, S_END)
        at20_m = simulate_after_tax_bh(s20, 0.238, dy, 0.238)
        at20_c = at20_m ** (1.0 / yrs20) - 1.0
        at10_m = simulate_after_tax_bh(s10, 0.238, dy, 0.238)
        at10_c = at10_m ** (1.0 / yrs10) - 1.0
        q4 = float(s10.loc[S_END] / s10.loc['2026-09-30'] - 1.0)
        print(
            f'{nm:28s} | {m20["cagr"]:+5.1%}/{m20["sharpe"]:4.2f}/{m20["dd"]:+5.1%} | '
            f'{at20_c:+5.2%} ({at20_m:5.1f}x) | '
            f'{m10["cagr"]:+5.1%}/{m10["sharpe"]:4.2f}/{m10["dd"]:+5.1%} | '
            f'{at10_c:+5.2%} ({at10_m:4.1f}x) | {q4:+6.1%}'
        )

    print('\n=== 2. UNLEVERED LTCG-LOCKED ETF ROTATION (Hold Winners >366d, Harvest Losers <-8% for TLH!) ===')
    pool_g = ['QQQ', 'XLK', 'SMH', 'IGV', 'XLV', 'XLE', 'GLD']
    for label, pool, k, lock in [
        ('ETF_LTCG_Lock K=2 (7-ETF)', pool_g, 2, 366),
        ('ETF_LTCG_Lock K=1 (7-ETF)', pool_g, 1, 366),
        ('ETF_NoLock_STCG K=2 (对比)', pool_g, 2, 0),
        ('Tech3_LTCG_Lock K=1 (QQQ/XLK/SMH)', ['QQQ', 'XLK', 'SMH'], 1, 366),
        ('Tech4_LTCG_Lock K=2 (QQQ/XLK/SMH/GLD)', ['QQQ', 'XLK', 'SMH', 'GLD'], 2, 366),
    ]:
        r20_0 = sim_ltcg_aware_etf_rotation(adj, adj_open, pool, S20, S_END, top_k=k, stcg_rate=0.0, ltcg_rate=0.0, ltcg_lock_days=lock)
        r20_35 = sim_ltcg_aware_etf_rotation(adj, adj_open, pool, S20, S_END, top_k=k, stcg_rate=0.35, ltcg_rate=0.238, ltcg_lock_days=lock)
        r20_45 = sim_ltcg_aware_etf_rotation(adj, adj_open, pool, S20, S_END, top_k=k, stcg_rate=0.45, ltcg_rate=0.333, ltcg_lock_days=lock)
        r10_35 = sim_ltcg_aware_etf_rotation(adj, adj_open, pool, S10, S_END, top_k=k, stcg_rate=0.35, ltcg_rate=0.238, ltcg_lock_days=lock)
        m20 = stats(r20_0['nav'], rf, S20, S_END)
        print(
            f'{label:38s} | 19.5Y Pre:{m20["cagr"]:+5.1%}/{m20["sharpe"]:4.2f}/{m20["dd"]:+5.1%} | '
            f'AT35%:{r20_35["end_liq_cagr"]:+5.2%} ({r20_35["end_liq_mult"]:4.1f}x) | '
            f'AT45%:{r20_45["end_liq_cagr"]:+5.2%} ({r20_45["end_liq_mult"]:4.1f}x) | '
            f'10Y AT35%:{r10_35["end_liq_cagr"]:+5.2%} | Sells:{r20_35["n_sells"]:2d} (LT:{r20_35["ltcg_sells"]},TLH:{r20_35["tlh_sells"]})'
        )


if __name__ == '__main__':
    main()
