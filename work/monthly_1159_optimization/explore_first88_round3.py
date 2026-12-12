"""Round 3 Exploration — STRICTLY first88 ONLY (2016-08-17 .. 2023-11-30).

Explores completely distinct, economically grounded 1.0x unlevered mechanisms:
  - Family G: Sector-Aware Weighting (2+1 -> 25/25/50 sector-equal; 3/3 same-sector diversification)
  - Family H: Trend Quality, Risk-Adjusted, Correlation, Volume/CMF, and Short-Term Pullback Weighting
  - Family I: Smarter Intramonth Crisis-Alpha (tiered shock, basket-breakdown trigger, V-bounce smart restore, overbought scale-in)
  - Family J: Clean Synergies strictly selected on first88 (both e53 and r35)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'work/monthly_1159_optimization'
sys.path.insert(0, str(OUT_DIR))
from run_10y_sharpe_study import load_10y_data, stats
from explore_first88_round1 import load_first88_orders, pick_safe_asset


def load_extra_panel():
    sec_df = pd.read_csv(ROOT / 'work/monthly_1159_data/panel/sectors.csv.gz', index_col=0)
    sec_map = {col: str(sec_df[col].dropna().iloc[-1]) for col in sec_df.columns if len(sec_df[col].dropna())}
    # Add BA, C, HSBC (2016-2020 extra tickers)
    sec_map.update({'BA': 'Industrials', 'C': 'Financials', 'HSBC': 'Financials', 'SMH': 'Technology', 'SOXX': 'Technology', 'VGT': 'Technology', 'ARKK': 'Technology', 'XLE': 'Energy'})
    vol_df = pd.read_csv(ROOT / 'work/monthly_1159_data/panel/volume.csv.gz', index_col=0, parse_dates=True)
    hi_df = pd.read_csv(ROOT / 'work/monthly_1159_data/panel/high.csv.gz', index_col=0, parse_dates=True)
    lo_df = pd.read_csv(ROOT / 'work/monthly_1159_data/panel/low.csv.gz', index_col=0, parse_dates=True)
    cl_df = pd.read_csv(ROOT / 'work/monthly_1159_data/panel/close.csv.gz', index_col=0, parse_dates=True)
    return sec_map, cl_df, hi_df, lo_df, vol_df


def clenow_score(prices: np.ndarray) -> float:
    if len(prices) < 20 or np.any(prices <= 0):
        return 0.0
    y = np.log(prices)
    x = np.arange(len(y), dtype=float)
    x = x - x.mean()
    y_c = y - y.mean()
    denom = float(np.dot(x, x))
    if denom <= 0:
        return 0.0
    slope = float(np.dot(x, y_c) / denom)
    ss_tot = float(np.dot(y_c, y_c))
    ss_res = float(np.sum((y_c - slope * x) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return slope * 252.0 * max(r2, 0.0)


def simulate_r3(
    orders, adj, adj_open, rets, sec_map, cmf21, *,
    end_cutoff: str = '2023-11-30',
    mode: str = 'baseline',
    ca_mode: str = 'none',  # none, ca_eom, ca_tiered, ca_basket, ca_smart_rest
    fee_bps: float = 5.0,
):
    fee = fee_bps / 10000.0
    idx = adj.index
    cutoff_ts = pd.Timestamp(end_cutoff)
    use_orders = [p for p in orders if pd.Timestamp(p['date']) < cutoff_ts]
    dates_list = [p['date'] for p in use_orders]
    end_dates = dates_list[1:] + [end_cutoff]

    spy_sma50 = adj['SPY'].rolling(50).mean()
    spy_sma20 = adj['SPY'].rolling(20).mean()
    sma20_all = adj.rolling(20).mean()
    sma10_all = adj.rolling(10).mean()
    sma20_def = adj[['TLT', 'GLD']].rolling(20).mean()
    ret21_def = adj[['TLT', 'GLD']].pct_change(21)

    holdings: dict[str, float] = {}
    cash = 1.0
    nav = {pd.Timestamp(dates_list[0]): 1.0}
    extra_trades = 0

    def softmax_w(vals, alpha=0.35, lo=0.18, hi=0.52):
        v = np.asarray(vals, dtype=float)
        sd = float(np.std(v))
        if not np.isfinite(sd) or sd < 1e-9:
            return np.full(len(v), 1.0 / len(v))
        z = (v - np.mean(v)) / max(sd, 1e-6)
        w = np.exp(alpha * np.clip(z, -2.0, 2.0))
        w = np.clip(w / w.sum(), lo, hi)
        return w / w.sum()

    def build_target_w(syms, t_sig, day):
        n = len(syms)
        bull = float(adj.at[day, 'SPY']) > float(spy_sma50.at[day])
        secs = [sec_map.get(s, s) for s in syms]
        n_sec = len(set(secs))

        if mode == 'baseline':
            return {s: 1.0 / n for s in syms}

        # Family G: Sector-Aware Weighting
        if mode in ('G1_sector_eq', 'G2_sector_eq_mild', 'G3_same3_def25', 'G4_same3_spy25', 'G5_same3_spy33', 'G6_secEq_same3_spy25'):
            tw = {s: 1.0 / n for s in syms}
            if mode in ('G1_sector_eq', 'G2_sector_eq_mild', 'G6_secEq_same3_spy25') and n_sec == 2:
                counts = {sc: secs.count(sc) for sc in set(secs)}
                eq_sec = {s: 0.5 / counts[sc] for s, sc in zip(syms, secs)}
                if mode == 'G2_sector_eq_mild':
                    tw = {s: 0.5 * (1.0 / n) + 0.5 * eq_sec[s] for s in syms}
                else:
                    tw = eq_sec
            if n_sec == 1 and mode in ('G3_same3_def25', 'G4_same3_spy25', 'G5_same3_spy33', 'G6_secEq_same3_spy25'):
                div_w = 0.33 if mode == 'G5_same3_spy33' else 0.25
                tw = {s: (1.0 - div_w) / n for s in syms}
                if mode == 'G3_same3_def25':
                    safe_s = pick_safe_asset(day, adj, sma20_def, ret21_def)
                    tw[safe_s] = tw.get(safe_s, 0.0) + div_w
                else:
                    sub_s = 'SPY' if bull else pick_safe_asset(day, adj, sma20_def, ret21_def)
                    tw[sub_s] = tw.get(sub_s, 0.0) + div_w
            return tw

        # Family H: Trend Quality / Risk / Flow / Short-term Reversal
        if mode == 'H1_fip63':
            vals = [float((rets.iloc[t_sig - 62:t_sig + 1][s] > 0).mean()) for s in syms]
            ws = softmax_w(vals, alpha=0.35)
        elif mode == 'H2_clenow63':
            vals = [clenow_score(adj.iloc[t_sig - 62:t_sig + 1][s].to_numpy()) for s in syms]
            ws = softmax_w(vals, alpha=0.35)
        elif mode == 'H3_hi52':
            vals = [float(adj.iloc[t_sig][s] / adj.iloc[t_sig - 251:t_sig + 1][s].max()) for s in syms]
            ws = softmax_w(vals, alpha=0.35)
        elif mode == 'H4_up_down_vol':
            vals = []
            for s in syms:
                r = rets.iloc[t_sig - 62:t_sig + 1][s].to_numpy()
                up = np.sqrt(np.mean(np.maximum(r, 0.0) ** 2))
                dn = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
                vals.append(up / max(dn, 1e-4))
            ws = softmax_w(vals, alpha=0.35)
        elif mode == 'H5_inv_corr63':
            C = rets.iloc[t_sig - 62:t_sig + 1][syms].corr().to_numpy()
            red = np.sum(np.maximum(C, 0.0), axis=1)
            ws = (1.0 / np.maximum(red, 0.5))
            ws = np.clip(ws / ws.sum(), 0.20, 0.50); ws /= ws.sum()
        elif mode == 'H6_cmf21':
            vals = [float(cmf21.at[day, s]) if (s in cmf21.columns and np.isfinite(cmf21.at[day, s])) else 0.0 for s in syms]
            ws = softmax_w(vals, alpha=0.35)
        elif mode == 'H7_ret126_vol':
            vals = []
            for s in syms:
                r126 = float(adj.iloc[t_sig][s] / adj.iloc[t_sig - 126][s] - 1.0)
                v63 = max(float(rets.iloc[t_sig - 62:t_sig + 1][s].std() * np.sqrt(252)), 0.10)
                vals.append(r126 / v63)
            ws = softmax_w(vals, alpha=0.35)
        elif mode == 'H8_rev_r5':
            vals = [-float(adj.iloc[t_sig][s] / adj.iloc[t_sig - 5][s] - 1.0) for s in syms]
            ws = softmax_w(vals, alpha=0.35)
        elif mode == 'H9_rev_r10':
            vals = [-float(adj.iloc[t_sig][s] / adj.iloc[t_sig - 10][s] - 1.0) for s in syms]
            ws = softmax_w(vals, alpha=0.35)
        elif mode == 'H10_rev_gap10':
            vals = [-float(adj.at[day, s] / sma10_all.at[day, s] - 1.0) for s in syms]
            ws = softmax_w(vals, alpha=0.35)
        elif mode == 'H11_r63_plus_rev5':
            v1 = np.array([float(adj.iloc[t_sig][s] / adj.iloc[t_sig - 63][s] - 1.0) for s in syms])
            v2 = np.array([-float(adj.iloc[t_sig][s] / adj.iloc[t_sig - 5][s] - 1.0) for s in syms])
            ws = 0.5 * softmax_w(v1, 0.35) + 0.5 * softmax_w(v2, 0.35)
        elif mode == 'H12_clenow_bull':
            if bull:
                vals = [clenow_score(adj.iloc[t_sig - 62:t_sig + 1][s].to_numpy()) for s in syms]
                ws = softmax_w(vals, alpha=0.35)
            else:
                ws = np.full(n, 1.0 / n)
        elif mode == 'H13_updn_bull':
            if bull:
                vals = []
                for s in syms:
                    r = rets.iloc[t_sig - 62:t_sig + 1][s].to_numpy()
                    vals.append(np.sqrt(np.mean(np.maximum(r, 0.0) ** 2)) / max(np.sqrt(np.mean(np.minimum(r, 0.0) ** 2)), 1e-4))
                ws = softmax_w(vals, alpha=0.35)
            else:
                ws = np.full(n, 1.0 / n)
        else:
            raise ValueError(mode)
        return {s: float(w) for s, w in zip(syms, ws)}

    def exec_rebal(d_ex, cur_h, cur_c, tw):
        eq_ex = cur_c + sum(u * float(adj_open.at[d_ex, s]) for s, u in cur_h.items())
        all_s = set(cur_h) | set(tw)
        ov = {s: cur_h.get(s, 0.0) * float(adj_open.at[d_ex, s]) for s in all_s}
        ea = eq_ex
        for _ in range(8):
            tr = sum(abs(ea * tw.get(s, 0.0) - ov.get(s, 0.0)) for s in all_s)
            ea = eq_ex - tr * fee
        nh = {s: (ea * w) / float(adj_open.at[d_ex, s]) for s, w in tw.items() if w > 0}
        return nh, 0.0, ea

    for per, end_d in zip(use_orders, end_dates):
        sig_d = per['date']
        day_sig = pd.Timestamp(sig_d)
        t_sig = idx.get_loc(day_sig)
        t_exec = idx[t_sig + 1]
        t1 = pd.Timestamp(end_d)
        syms = per['symbols']

        target_w = build_target_w(syms, t_sig, day_sig)
        holdings, cash, eq_after = exec_rebal(t_exec, holdings, cash, target_w)

        port_peak = eq_after
        hedge_lvl = 0.0  # 0.0, 0.30, 0.50, 0.60
        hedge_sym: str | None = None
        rest_streak = 0
        spy_trough = float(adj.at[day_sig, 'SPY'])
        pend_cut: tuple[float, str] | None = None  # (target_hedge_lvl, safe_sym)
        pend_restore = False

        days = idx[(idx >= t_exec) & (idx <= t1)]
        for day_i, d_cur in enumerate(days):
            if pend_cut is not None:
                tgt_lvl, safe_s = pend_cut
                add_frac = (tgt_lvl - hedge_lvl) / max(1.0 - hedge_lvl, 1e-6)
                if add_frac > 0.01:
                    proc = 0.0
                    for s in syms:
                        if s in holdings:
                            su = holdings[s] * add_frac
                            holdings[s] -= su
                            proc += su * float(adj_open.at[d_cur, s]) * (1.0 - fee)
                            extra_trades += 1
                    if proc > 0:
                        holdings[safe_s] = holdings.get(safe_s, 0.0) + (proc * (1.0 - fee)) / float(adj_open.at[d_cur, safe_s])
                    hedge_lvl = tgt_lvl
                    hedge_sym = safe_s
                    spy_trough = float(adj_open.at[d_cur, 'SPY'])
                    rest_streak = 0
                pend_cut = None
            elif pend_restore and hedge_lvl > 0:
                proc = 0.0
                for s_h in ('TLT', 'GLD', 'SHV'):
                    if s_h in holdings and s_h not in syms:
                        proc += holdings.pop(s_h) * float(adj_open.at[d_cur, s_h]) * (1.0 - fee)
                        extra_trades += 1
                if proc > 0:
                    sw = sum(target_w.get(s, 0.0) for s in syms)
                    for s in syms:
                        holdings[s] = holdings.get(s, 0.0) + (proc * (target_w.get(s, 0.0) / max(sw, 1e-9)) * (1.0 - fee)) / float(adj_open.at[d_cur, s])
                hedge_lvl = 0.0
                hedge_sym = None
                pend_restore = False

            eq_close = cash + sum(u * float(adj.at[d_cur, s]) for s, u in holdings.items())
            nav[d_cur] = eq_close
            if eq_close > port_peak:
                port_peak = eq_close

            if d_cur == t1 or ca_mode == 'none':
                continue

            spy_c = float(adj.at[d_cur, 'SPY'])
            port_dd = eq_close / port_peak - 1.0
            spy_weak = spy_c < float(spy_sma50.at[d_cur])

            if ca_mode == 'ca_eom':
                if hedge_lvl == 0.0 and port_dd <= -0.10 and spy_weak:
                    pend_cut = (0.50, pick_safe_asset(d_cur, adj, sma20_def, ret21_def))
            elif ca_mode == 'ca_tiered':
                if spy_weak:
                    if hedge_lvl < 0.30 and port_dd <= -0.08:
                        pend_cut = (0.30, pick_safe_asset(d_cur, adj, sma20_def, ret21_def))
                    elif hedge_lvl < 0.60 and port_dd <= -0.13:
                        pend_cut = (0.60, pick_safe_asset(d_cur, adj, sma20_def, ret21_def))
            elif ca_mode == 'ca_basket':
                all_below20 = all(float(adj.at[d_cur, s]) < float(sma20_all.at[d_cur, s]) for s in syms)
                if hedge_lvl == 0.0 and ((port_dd <= -0.10 and spy_weak) or (port_dd <= -0.14 and all_below20)):
                    pend_cut = (0.50, pick_safe_asset(d_cur, adj, sma20_def, ret21_def))
            elif ca_mode == 'ca_smart_rest':
                if hedge_lvl == 0.0 and port_dd <= -0.10 and spy_weak:
                    pend_cut = (0.50, pick_safe_asset(d_cur, adj, sma20_def, ret21_def))
                elif hedge_lvl > 0.0:
                    spy_trough = min(spy_trough, spy_c)
                    if spy_c > float(spy_sma20.at[d_cur]):
                        rest_streak += 1
                    else:
                        rest_streak = 0
                    if rest_streak >= 2 or (spy_c / spy_trough - 1.0) >= 0.035:
                        pend_restore = True

    return pd.Series(nav).sort_index(), extra_trades


def main():
    periods, adj, adj_open, rets, sma200 = load_10y_data()
    rf = adj['SHV']
    orders = load_first88_orders()
    sec_map, cl_df, hi_df, lo_df, vol_df = load_extra_panel()
    spread = hi_df - lo_df
    mult = ((2 * cl_df - hi_df - lo_df) / spread).where(spread != 0, 0.0)
    cmf21 = (mult * vol_df).rolling(21).sum() / vol_df.rolling(21).sum()

    tests = [
        ('00_Baseline', 'baseline', 'none'),
        # Family G: Sector-Aware
        ('G1_sector_eq', 'G1_sector_eq', 'none'),
        ('G2_sector_eq_mild', 'G2_sector_eq_mild', 'none'),
        ('G3_same3_def25', 'G3_same3_def25', 'none'),
        ('G4_same3_spy25', 'G4_same3_spy25', 'none'),
        ('G5_same3_spy33', 'G5_same3_spy33', 'none'),
        ('G6_secEq_same3_spy25', 'G6_secEq_same3_spy25', 'none'),
        # Family H: Trend Quality / Risk / Flow / Reversal
        ('H1_fip63', 'H1_fip63', 'none'),
        ('H2_clenow63', 'H2_clenow63', 'none'),
        ('H3_hi52', 'H3_hi52', 'none'),
        ('H4_up_down_vol', 'H4_up_down_vol', 'none'),
        ('H5_inv_corr63', 'H5_inv_corr63', 'none'),
        ('H6_cmf21', 'H6_cmf21', 'none'),
        ('H7_ret126_vol', 'H7_ret126_vol', 'none'),
        ('H8_rev_r5', 'H8_rev_r5', 'none'),
        ('H9_rev_r10', 'H9_rev_r10', 'none'),
        ('H10_rev_gap10', 'H10_rev_gap10', 'none'),
        ('H11_r63_plus_rev5', 'H11_r63_plus_rev5', 'none'),
        ('H12_clenow_bull', 'H12_clenow_bull', 'none'),
        ('H13_updn_bull', 'H13_updn_bull', 'none'),
        # Family I: Smarter Crisis-Alpha alone
        ('I0_CA_eom', 'baseline', 'ca_eom'),
        ('I1_CA_tiered', 'baseline', 'ca_tiered'),
        ('I2_CA_basket14', 'baseline', 'ca_basket'),
        ('I3_CA_smart_rest', 'baseline', 'ca_smart_rest'),
        # Family J: Clean Synergies
        ('J1_G1_CA_eom', 'G1_sector_eq', 'ca_eom'),
        ('J2_G6_CA_eom', 'G6_secEq_same3_spy25', 'ca_eom'),
        ('J3_H2_clenow_CA_eom', 'H2_clenow63', 'ca_eom'),
        ('J4_H4_updn_CA_eom', 'H4_up_down_vol', 'ca_eom'),
        ('J5_H8_rev5_CA_eom', 'H8_rev_r5', 'ca_eom'),
        ('J6_H11_r63rev5_CA_eom', 'H11_r63_plus_rev5', 'ca_eom'),
        ('J7_H12_clenB_CA_eom', 'H12_clenow_bull', 'ca_eom'),
        ('J8_H13_updnB_CA_eom', 'H13_updn_bull', 'ca_eom'),
        ('J9_H8_rev5_CA_smart', 'H8_rev_r5', 'ca_smart_rest'),
        ('J10_H11_CA_tiered', 'H11_r63_plus_rev5', 'ca_tiered'),
    ]

    hdr = f'{"Candidate":24s} | {"e53 CAGR/Shp/DD":20s} | {"r35 CAGR/Shp/DD":20s} | {"first88 CAGR/Vol/Shp/ExS/DD/Clm":36s} | Tr'
    print(hdr)
    print('-' * len(hdr))
    for name, mode, ca in tests:
        nav, tr = simulate_r3(orders, adj, adj_open, rets, sec_map, cmf21, mode=mode, ca_mode=ca)
        m53 = stats(nav, rf, '2016-08-17', '2020-12-31')
        m35 = stats(nav, rf, '2020-12-31', '2023-11-30')
        m88 = stats(nav, rf, '2016-08-17', '2023-11-30')
        mark = ' *PARETO*' if (m88['cagr'] >= 0.5712 and m88['sharpe'] > 1.685 and m53['sharpe'] >= 1.538 and m35['sharpe'] >= 1.899) else (
               ' *DOM*' if (m88['cagr'] >= 0.5712 and m88['sharpe'] > 1.685) else '')
        print(
            f'{name:24s} | {m53["cagr"]:+5.1%}/{m53["sharpe"]:4.2f}/{m53["dd"]:+5.1%}  | '
            f'{m35["cagr"]:+5.1%}/{m35["sharpe"]:4.2f}/{m35["dd"]:+5.1%}  | '
            f'{m88["cagr"]:+6.2%}/{m88["vol"]:4.1%}/{m88["sharpe"]:5.3f}/{m88["ex_sharpe"]:5.3f}/{m88["dd"]:+5.1%}/{m88["calmar"]:4.2f} | {tr:2d}{mark}'
        )


if __name__ == '__main__':
    main()
