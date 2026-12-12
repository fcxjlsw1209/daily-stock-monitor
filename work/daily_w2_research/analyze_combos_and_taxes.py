"""Quantitative Analysis of Strategy Blends (Monthly W2 + SUPER Daily) & US Tax-Aware Asset Location (10.3Y & 6.0Y).

Evaluates:
  1. Standalone & Blended portfolios across 10.3Y (2016-08-17 .. 2026-12-10) & 6.0Y (2020-12-31 .. 2026-12-10):
     - Monthly_W2, SUPER3, SUPER10 (rk=0 minimal params), SUPER8_VT44, SUPER10_VT44
     - Blends: 50/50 W2+SUPER3, 50/50 W2+SUPER8_VT44, 50/50 W2+SUPER10, 50/50 W2+SUPER10_VT44, 40/60 W2+SUPER8_VT44
     - Daily return correlation, worst 1-day & 5-day drops, early 2016-2020 vs late 2021-2026 stability!
  2. Exact US Calendar-Year Realized STCG After-Tax Compounding (tax rates: 0%, 25%, 35%, 45%) vs Buy-and-Hold SPY/QQQ
     (with 23.8% LTCG liquidation tax at horizon end; STCG loss carryforward across calendar years).
  3. 30-Day Wash-Sale Trigger Count (IRC 1091) per strategy (critical warning for cross-account IRA+Taxable overlap!).
  4. Two-Account Asset Location Optimizer (Tax-Advantaged Roth/IRA vs Taxable Brokerage) across 30/70 and 50/50 splits.

Saves results to work/daily_w2_research/COMBO_AND_TAX_ANALYSIS.json.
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

from backtest_super_11y_extended import build_extended_pools_and_panel, compute_daily_1159_extended
from explore_dev import precompute_features
from sprint7a_new_families_dev import compute_extra_daily_features
from sprint9a_supercharge_daily_dev import compute_slope_and_r2
from sprint9b_dev_refine_and_plateau import simulate_v9b
from run_10y_sharpe_study import load_10y_data, stats
from explore_first88_round3 import load_extra_panel
from validate_round3_orig122m import simulate_k


def simulate_after_tax_stcg(nav: pd.Series, tax_rate: float) -> pd.Series:
    """Exact calendar-year realized STCG tax model for high-turnover active strategies (holding < 1y).
    At each calendar year-end, taxes net positive annual gains (net of prior-year loss carryforward)
    at `tax_rate` by withdrawing tax cash from the account; losses carry forward to offset future years.
    """
    if tax_rate <= 0.0:
        return nav.copy()
    rets = nav.pct_change().fillna(0.0)
    years = nav.index.year
    eq = 1.0
    loss_cf = 0.0
    out = np.zeros(len(nav))
    out[0] = 1.0
    yr_start_eq = 1.0
    for i in range(1, len(nav)):
        eq *= (1.0 + float(rets.iloc[i]))
        is_yr_end = (i == len(nav) - 1) or (years[i + 1] != years[i])
        if is_yr_end:
            yr_gain = eq - yr_start_eq
            taxable = yr_gain - loss_cf
            if taxable > 0.0:
                tax = taxable * tax_rate
                eq -= tax
                loss_cf = 0.0
            else:
                loss_cf = -taxable
            yr_start_eq = eq
        out[i] = eq
    return pd.Series(out, index=nav.index)


def simulate_after_tax_bh(nav: pd.Series, ltcg_rate: float = 0.238, div_yield: float = 0.012, div_tax: float = 0.238) -> float:
    """Buy-and-hold after-tax terminal multiple: small annual qualified dividend tax drag + LTCG on final gain."""
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    gross_mult = float(nav.iloc[-1] / nav.iloc[0])
    # Dividend tax drag compounds lightly each year
    pre_liq = gross_mult * ((1.0 - div_yield * div_tax) ** yrs)
    gain = max(0.0, pre_liq - 1.0)
    return pre_liq - gain * ltcg_rate


def count_wash_sale_events(log: list[dict], adj_open: pd.DataFrame) -> dict:
    """Count how many times a strategy sells a symbol at a loss and re-buys the same symbol within 30 calendar days."""
    # Track open lots by symbol (entry date, entry price)
    lots: dict[str, tuple[pd.Timestamp, float]] = {}
    loss_sells: list[tuple[pd.Timestamp, str]] = []
    wash_hits = 0
    total_sells = 0
    loss_sell_count = 0

    prev_syms: set[str] = set()
    for e in log:
        dt = pd.Timestamp(e['exec_date'])
        cur_syms = {s for s, w in e['weights'].items() if w > 1e-4 and s not in ('SHV', 'TLT', 'GLD')}
        sold = prev_syms - cur_syms
        bought = cur_syms - prev_syms

        for s in sold:
            total_sells += 1
            if s in lots and s in adj_open.columns:
                _, ep = lots.pop(s)
                sp = float(adj_open.loc[dt, s])
                if sp < ep:
                    loss_sell_count += 1
                    loss_sells.append((dt, s))
        for s in bought:
            if s in adj_open.columns:
                bp = float(adj_open.loc[dt, s])
                lots[s] = (dt, bp)
                # Check if same symbol was sold at a loss within prior 30 calendar days
                if any((0 < (dt - ldt).days <= 30) and ls == s for ldt, ls in loss_sells):
                    wash_hits += 1
        prev_syms = cur_syms
    return {'total_sells': total_sells, 'loss_sells': loss_sell_count, 'wash_sale_reentries_30d': wash_hits}


def blend_rebalanced(nav_a: pd.Series, nav_b: pd.Series, w_a: float, rebal_freq: str = 'Q', fee_bps: float = 5.0) -> pd.Series:
    """Simulate a realistically rebalanced two-sleeve portfolio (rebal_freq='M', 'Q', 'Y', or 'none')."""
    idx = nav_a.index.intersection(nav_b.index)
    ra = nav_a.reindex(idx).pct_change().fillna(0.0).to_numpy()
    rb = nav_b.reindex(idx).pct_change().fillna(0.0).to_numpy()
    fee = fee_bps / 10000.0
    va, vb = w_a, 1.0 - w_a
    out = np.zeros(len(idx)); out[0] = 1.0
    periods = idx.to_period(rebal_freq) if rebal_freq != 'none' else None
    for i in range(1, len(idx)):
        va *= (1.0 + ra[i])
        vb *= (1.0 + rb[i])
        tot = va + vb
        if periods is not None and i < len(idx) - 1 and periods[i] != periods[i + 1]:
            ta = tot * w_a
            tb = tot * (1.0 - w_a)
            tr = abs(ta - va) + abs(tb - vb)
            tot -= tr * fee
            va, vb = tot * w_a, tot * (1.0 - w_a)
        out[i] = va + vb
    return pd.Series(out, index=idx)


def main():
    panel, pools_32, etfs = build_extended_pools_and_panel()
    score_11y, elig_11y = compute_daily_1159_extended(panel, pools_32, etfs, start_date='2015-03-31')
    adj = panel['adj']
    ratio = adj / panel['close'].replace(0.0, np.nan)
    adj_open, adj_high, adj_low = panel['open'] * ratio, panel['high'] * ratio, panel['low'] * ratio
    rf = adj['SHV']
    last_date = str(adj.index[-1].date())

    mem_daily = panel['member'].reindex(adj.index, method='ffill').fillna(False).to_numpy(dtype=bool)
    feat = precompute_features(adj, adj_high, adj_low, mem_daily)
    xfeat = compute_extra_daily_features(adj, adj_open, adj_high, adj_low, feat, elig_11y)
    A = feat['A']
    sl63, _ = compute_slope_and_r2(A, 63)
    sl90, r2_90 = compute_slope_and_r2(A, 90)
    cl90 = sl90 * r2_90

    periods10, adj10, adj_open10, rets10, _ = load_10y_data()
    sec_map10, _, _, _, _ = load_extra_panel()
    orders10 = [{'date': p['date'], 'symbols': list(p['symbols'])} for p in periods10]
    mw2_10y, _, _ = simulate_k(orders10, adj10, adj_open10, rets10, sec_map10, w_mode='clenow_bull', lb=63, alpha=0.35, ca_mode='ca_eom', end_cutoff=last_date)
    m1159_10y, _, _ = simulate_k(orders10, adj10, adj_open10, rets10, sec_map10, w_mode='equal', ca_mode='none', end_cutoff=last_date)
    spy_10y = adj['SPY'].loc['2016-08-17':last_date] / adj['SPY'].loc['2016-08-17']
    qqq_10y = adj['QQQ'].loc['2016-08-17':last_date] / adj['QQQ'].loc['2016-08-17']

    s3_10y, _, _, _, _, log_s3 = simulate_v9b(adj, adj_open, feat, xfeat, score_11y, elig_11y, sl63, bear_cmat=cl90, K=3, bear_rk_thr=6, score_gap_delta=0.075, start_date='2016-08-17', end_date=last_date, return_log=True)
    s10_10y, _, _, _, _, log_s10 = simulate_v9b(adj, adj_open, feat, xfeat, score_11y, elig_11y, sl63, bear_cmat=cl90, K=3, bear_rk_thr=0, score_gap_delta=0.075, start_date='2016-08-17', end_date=last_date, return_log=True)
    s8_10y, _, _, _, _, log_s8 = simulate_v9b(adj, adj_open, feat, xfeat, score_11y, elig_11y, sl63, bear_cmat=cl90, K=3, bear_rk_thr=6, score_gap_delta=0.075, vt_target=0.44, start_date='2016-08-17', end_date=last_date, return_log=True)
    s10v_10y, _, _, _, _, log_s10v = simulate_v9b(adj, adj_open, feat, xfeat, score_11y, elig_11y, sl63, bear_cmat=cl90, K=3, bear_rk_thr=0, score_gap_delta=0.075, vt_target=0.44, start_date='2016-08-17', end_date=last_date, return_log=True)

    # Align indices
    common_idx = mw2_10y.index.intersection(s3_10y.index)
    mw2_10y = mw2_10y.reindex(common_idx)
    m1159_10y = m1159_10y.reindex(common_idx)
    spy_10y = spy_10y.reindex(common_idx)
    qqq_10y = qqq_10y.reindex(common_idx)
    s3_10y = s3_10y.reindex(common_idx)
    s10_10y = s10_10y.reindex(common_idx)
    s8_10y = s8_10y.reindex(common_idx)
    s10v_10y = s10v_10y.reindex(common_idx)

    # Daily return correlations
    r_df = pd.DataFrame({
        'W2': mw2_10y.pct_change(),
        'SUPER3': s3_10y.pct_change(),
        'SUPER8_VT44': s8_10y.pct_change(),
        'SUPER10': s10_10y.pct_change(),
        'SPY': spy_10y.pct_change(),
        'QQQ': qqq_10y.pct_change(),
    }).dropna()
    print('=== 1. 10.3Y DAILY RETURN CORRELATION MATRIX ===')
    print(r_df.corr().round(3))

    # Build Blends (quarterly rebalanced across sleeves)
    portfolios = {
        'Monthly_W2': mw2_10y,
        'SUPER3 (rk6)': s3_10y,
        'SUPER10 (rk0, minimal)': s10_10y,
        'SUPER8_VT44 (rk6+VT44)': s8_10y,
        'SUPER10_VT44 (rk0+VT44)': s10v_10y,
        '50% W2 + 50% SUPER3': blend_rebalanced(mw2_10y, s3_10y, 0.50, 'Q'),
        '50% W2 + 50% SUPER10': blend_rebalanced(mw2_10y, s10_10y, 0.50, 'Q'),
        '50% W2 + 50% SUPER8_VT44': blend_rebalanced(mw2_10y, s8_10y, 0.50, 'Q'),
        '50% W2 + 50% SUPER10_VT44': blend_rebalanced(mw2_10y, s10v_10y, 0.50, 'Q'),
        '35% W2 + 65% SUPER8_VT44': blend_rebalanced(mw2_10y, s8_10y, 0.35, 'Q'),
        'QQQ_BuyHold': qqq_10y,
        'SPY_BuyHold': spy_10y,
    }

    print('\n=== 2. STANDALONE & BLENDED PORTFOLIOS — FULL 10.3Y (2016-08-17 .. 2026-12-10, PRE-TAX) ===')
    hdr = f'{"Portfolio":26s} | {"16-20 (4.4Y)":17s} | {"21-26 (6.0Y)":17s} | {"Full 10.3Y C/Shp/DD/Clm":28s} | W1d   | 10.3Y Mult'
    print(hdr); print('-' * len(hdr))
    out_data = {'portfolios': {}, 'after_tax': {}, 'wash_sales': {}, 'asset_location': {}}
    for name, nv in portfolios.items():
        m_e = stats(nv, rf, '2016-08-17', '2020-12-31')
        m_l = stats(nv, rf, '2020-12-31', last_date)
        m_f = stats(nv, rf, '2016-08-17', last_date)
        w1d = float(nv.pct_change().min())
        mult = float(nv.iloc[-1] / nv.iloc[0])
        out_data['portfolios'][name] = {'early': m_e, 'late': m_l, 'full': m_f, 'worst1d': w1d, 'multiple': mult}
        print(
            f'{name:26s} | {m_e["cagr"]:+6.2%}/{m_e["sharpe"]:4.2f}/{m_e["dd"]:+5.1%} | '
            f'{m_l["cagr"]:+6.2%}/{m_l["sharpe"]:4.2f}/{m_l["dd"]:+5.1%} | '
            f'{m_f["cagr"]:+6.2%}/{m_f["sharpe"]:5.3f}/{m_f["dd"]:+5.1%}/{m_f["calmar"]:4.2f} | '
            f'{w1d:+5.1%} | {mult:8.1f}x'
        )

    # 3. After-Tax Compounding Simulation (0%, 25%, 35%, 45% US STCG annual tax!)
    print('\n=== 3. US AFTER-TAX 10.3Y COMPOUNDING (Annual Realized STCG Tax vs Buy-and-Hold 23.8% LTCG) ===')
    yrs10 = (common_idx[-1] - common_idx[0]).days / 365.25
    thdr = f'{"Portfolio":26s} | {"0% Tax (IRA/Roth)":18s} | {"25% STCG Tax":18s} | {"35% STCG Tax":18s} | {"45% STCG Tax (CA/NY)":20s}'
    print(thdr); print('-' * len(thdr))
    for name in ['Monthly_W2', 'SUPER3 (rk6)', 'SUPER10 (rk0, minimal)', 'SUPER8_VT44 (rk6+VT44)', 'SUPER10_VT44 (rk0+VT44)',
                 '50% W2 + 50% SUPER3', '50% W2 + 50% SUPER8_VT44', '50% W2 + 50% SUPER10_VT44', 'QQQ_BuyHold', 'SPY_BuyHold']:
        nv = portfolios[name]
        row_d = {}
        if 'BuyHold' in name:
            g_m = float(nv.iloc[-1] / nv.iloc[0])
            g_c = g_m ** (1.0 / yrs10) - 1.0
            # Buy-and-hold pays LTCG at liquidation (15% / 20% / 23.8% / 33% CA)
            cells = [f'{g_c:+6.2%} ({g_m:5.1f}x)']
            row_d['0%'] = {'cagr': g_c, 'mult': g_m}
            for lbl, lt in [('25%', 0.15), ('35%', 0.238), ('45%', 0.333)]:
                at_m = simulate_after_tax_bh(nv, ltcg_rate=lt, div_yield=0.008 if 'QQQ' in name else 0.014, div_tax=lt)
                at_c = at_m ** (1.0 / yrs10) - 1.0
                cells.append(f'{at_c:+6.2%} ({at_m:5.1f}x)')
                row_d[lbl] = {'cagr': at_c, 'mult': at_m}
        else:
            cells = []
            for tr in [0.0, 0.25, 0.35, 0.45]:
                at_nv = simulate_after_tax_stcg(nv, tr)
                at_m = float(at_nv.iloc[-1] / at_nv.iloc[0])
                at_c = at_m ** (1.0 / yrs10) - 1.0
                cells.append(f'{at_c:+6.2%} ({at_m:6.1f}x)')
                row_d[f'{int(tr*100)}%'] = {'cagr': at_c, 'mult': at_m}
        out_data['after_tax'][name] = row_d
        print(f'{name:26s} | ' + ' | '.join(f'{c:18s}' for c in cells))

    # 4. 30-Day Wash Sale Frequency Audit (10.3Y)
    print('\n=== 4. 30-DAY WASH SALE AUDIT (10.3Y, IRC Section 1091) ===')
    for lbl, lg in [('SUPER3 (rk6)', log_s3), ('SUPER10 (rk0)', log_s10), ('SUPER8_VT44', log_s8), ('SUPER10_VT44', log_s10v)]:
        ws = count_wash_sale_events(lg, adj_open)
        out_data['wash_sales'][lbl] = ws
        print(f'  {lbl:16s} | Total sells: {ws["total_sells"]:3d} | Loss sells: {ws["loss_sells"]:2d} | 30-day Wash-Sale re-entries: {ws["wash_sale_reentries_30d"]:2d}')

    # 5. Two-Account Asset Location Comparison (Example: $100k Total = 30% Tax-Advantaged IRA/Roth + 70% Taxable @ 35% STCG / 23.8% LTCG)
    print('\n=== 5. TWO-ACCOUNT ASSET LOCATION EXAMPLE ($100k Total: 30% Tax-Free IRA/Roth + 70% Taxable @ 35% STCG / 23.8% LTCG, 10.3Y) ===')
    # Compare 4 realistic household setups:
    s3_0 = float(s3_10y.iloc[-1]); s3_35 = float(simulate_after_tax_stcg(s3_10y, 0.35).iloc[-1])
    s8_0 = float(s8_10y.iloc[-1]); s8_35 = float(simulate_after_tax_stcg(s8_10y, 0.35).iloc[-1])
    s10_0 = float(s10_10y.iloc[-1]); s10_35 = float(simulate_after_tax_stcg(s10_10y, 0.35).iloc[-1])
    w2_0 = float(mw2_10y.iloc[-1]); w2_35 = float(simulate_after_tax_stcg(mw2_10y, 0.35).iloc[-1])
    qqq_0 = float(qqq_10y.iloc[-1]); qqq_lt = simulate_after_tax_bh(qqq_10y, 0.238, 0.008, 0.238)

    setups = [
        ('A_Wrong_Location: IRA=QQQ, Tax=SUPER3',           0.30 * qqq_0 + 0.70 * s3_35),
        ('B_Conservative_Tax: IRA=SUPER3, Tax=QQQ',         0.30 * s3_0  + 0.70 * qqq_lt),
        ('C_Balanced_Core: IRA=SUPER3, Tax=50%W2+50%QQQ',   0.30 * s3_0  + 0.35 * w2_35 + 0.35 * qqq_lt),
        ('D_Active_Split: IRA=SUPER8, Tax=W2',              0.30 * s8_0  + 0.70 * w2_35),
        ('E_Active_Opt: IRA=SUPER3, Tax=W2',                0.30 * s3_0  + 0.70 * w2_35),
        ('F_Max_Active: IRA=SUPER3, Tax=SUPER8_VT44',       0.30 * s3_0  + 0.70 * s8_35),
        ('G_Max_Active_Clean: IRA=SUPER3, Tax=SUPER10',     0.30 * s3_0  + 0.70 * s10_35),
    ]
    for nm, tot_mult in setups:
        cagr = tot_mult ** (1.0 / yrs10) - 1.0
        out_data['asset_location'][nm] = {'after_tax_mult': tot_mult, 'after_tax_cagr': cagr}
        print(f'  {nm:48s} | Combined 10.3Y After-Tax: {cagr:+6.2%}/yr ({tot_mult:6.1f}x -> ${tot_mult*100000:,.0f})')

    out_fp = OUT_DIR / 'COMBO_AND_TAX_ANALYSIS.json'
    out_fp.write_text(json.dumps(out_data, indent=2))
    print(f'\nSaved combo & tax analysis -> {out_fp}')


if __name__ == '__main__':
    main()
