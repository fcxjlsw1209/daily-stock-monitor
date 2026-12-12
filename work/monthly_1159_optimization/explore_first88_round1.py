"""Round 1 Systematic Exploration — STRICTLY first88 ONLY (2016-08-17 .. 2023-11-30).

CRITICAL RESEARCH DISCIPLINE:
- Zero data after 2023-11-30 is accessed, simulated, or inspected in this script.
- Every candidate is evaluated on:
    * early53  (2016-08-17 .. 2020-12-31)
    * recent35 (2020-12-31 .. 2023-11-30)
    * first88  (2016-08-17 .. 2023-11-30)
- Goal: Find clean, low-parameter, economically grounded 1.0x unlevered mechanisms that
  Pareto-dominate Baseline 1159 (first88: CAGR=+57.12%, Sharpe=1.685, DD=-31.25%)
  consistently across BOTH early53 and recent35.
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

ALIAS = {'research_equity_FB': 'META'}


def load_first88_orders():
    o1159 = json.loads((ROOT / 'outputs/monthly_relative_sign1159/ORDERS.json').read_text())
    orders = []
    for p in o1159['agree_only']:
        if p['date'] < '2023-11-30':
            orders.append({
                'date': p['date'],
                'symbols': [ALIAS.get(s, s) for s in p['symbols']],
                'scores': list(p['scores']),
            })
    return orders


def pick_safe_asset(day: pd.Timestamp, adj: pd.DataFrame, sma20: pd.DataFrame, ret21: pd.DataFrame) -> str:
    best_s = 'SHV'
    best_r = 0.0
    for s in ('TLT', 'GLD'):
        r21 = float(ret21.at[day, s])
        if np.isfinite(r21) and r21 > best_r and float(adj.at[day, s]) > float(sma20.at[day, s]):
            best_r = r21
            best_s = s
    return best_s


def simulate_first88(
    orders, adj, adj_open, rets, *,
    weight_rule: str = 'equal',
    ca_enabled: bool = False,
    ca_shock: float = 0.10,
    ca_cut: float = 0.50,
    ca_restore_sma: int = 20,       # 0 = hold to EOM
    ca_max_triggers: int = 99,      # 1 = oneshot per month
    ca_confirm_rest: int = 1,       # consecutive days SPY > SMA to restore
    ca_safe_mode: str = 'tlt_gld',  # 'tlt_gld' or 'shv'
    spy200_def: float = 0.0,        # if SPY < SMA200 at month-start, allocate this frac to safe haven
    dual_stop: float | None = None, # e.g. 0.15 single stock stop
    dual_rel_stop: float | None = None,
    rebal_mode: str | None = None,  # 'mid_eq', 'weekly_eq', 'mid_mom', 'mid_rev'
    fee_bps: float = 5.0,
):
    fee = fee_bps / 10000.0
    idx = adj.index
    end_cutoff = '2023-11-30'
    dates_list = [p['date'] for p in orders]
    end_dates = dates_list[1:] + [end_cutoff]

    spy_sma50 = adj['SPY'].rolling(50).mean()
    spy_sma200 = adj['SPY'].rolling(200).mean()
    spy_sma_rest = adj['SPY'].rolling(max(ca_restore_sma, 1)).mean()
    sma20_def = adj[['TLT', 'GLD']].rolling(20).mean()
    ret21_def = adj[['TLT', 'GLD']].pct_change(21)

    holdings: dict[str, float] = {}
    cash = 1.0
    nav = {pd.Timestamp(dates_list[0]): 1.0}
    extra_trades = 0

    def compute_weights(syms, scores, t_sig, day):
        n = len(syms)
        bull = float(adj.at[day, 'SPY']) > float(spy_sma50.at[day])
        if weight_rule == 'equal':
            ws = [1.0 / n] * n
        elif weight_rule == 'r63_soft_z':
            vals = np.array([float(adj.iloc[t_sig][s] / adj.iloc[t_sig - 63][s] - 1.0) for s in syms])
            z = (vals - vals.mean()) / max(float(vals.std()), 0.05)
            raw = np.exp(0.35 * np.clip(z, -2.0, 2.0))
            raw = np.clip(raw / raw.sum(), 0.18, 0.52)
            ws = (raw / raw.sum()).tolist()
        elif weight_rule == 'r42_pos_gate':
            vals = [float(adj.iloc[t_sig][s] / adj.iloc[t_sig - 42][s] - 1.0) for s in syms]
            raw = np.array([1.0 if v > 0 else 0.5 for v in vals])
            ws = (raw / raw.sum()).tolist()
        elif weight_rule == 'r63_blend_anti':
            vals = [float(adj.iloc[t_sig][s] / adj.iloc[t_sig - 63][s] - 1.0) for s in syms]
            order = np.argsort(vals)[::-1]
            w1 = [0.0] * n
            for ri, si in enumerate(order):
                w1[si] = [0.45, 0.33, 0.22][ri]
            w2 = [0.25, 0.35, 0.40]
            ws = [0.5 * a + 0.5 * b for a, b in zip(w1, w2)]
        elif weight_rule == 'r42_blend_anti':
            vals = [float(adj.iloc[t_sig][s] / adj.iloc[t_sig - 42][s] - 1.0) for s in syms]
            order = np.argsort(vals)[::-1]
            w1 = [0.0] * n
            for ri, si in enumerate(order):
                w1[si] = [0.45, 0.33, 0.22][ri]
            w2 = [0.25, 0.35, 0.40]
            ws = [0.5 * a + 0.5 * b for a, b in zip(w1, w2)]
        elif weight_rule.startswith('r63_'):
            vals = [float(adj.iloc[t_sig][s] / adj.iloc[t_sig - 63][s] - 1.0) for s in syms]
            order = np.argsort(vals)[::-1]
            if weight_rule == 'r63_45_33_22':
                tmpl = [0.45, 0.33, 0.22]
            elif weight_rule == 'r63_50_30_20':
                tmpl = [0.50, 0.30, 0.20]
            elif weight_rule == 'r63_bull_50_30_20':
                tmpl = [0.50, 0.30, 0.20] if bull else [1/3, 1/3, 1/3]
            elif weight_rule == 'r63_bull_45_33_22':
                tmpl = [0.45, 0.33, 0.22] if bull else [1/3, 1/3, 1/3]
            else:
                raise ValueError(weight_rule)
            ws = [0.0] * n
            for rank_i, sym_i in enumerate(order):
                ws[sym_i] = tmpl[rank_i]
        elif weight_rule.startswith('r42_'):
            vals = [float(adj.iloc[t_sig][s] / adj.iloc[t_sig - 42][s] - 1.0) for s in syms]
            order = np.argsort(vals)[::-1]
            if weight_rule == 'r42_45_33_22':
                tmpl = [0.45, 0.33, 0.22]
            elif weight_rule == 'r42_50_30_20':
                tmpl = [0.50, 0.30, 0.20]
            elif weight_rule == 'r42_bull_50_30_20':
                tmpl = [0.50, 0.30, 0.20] if bull else [1/3, 1/3, 1/3]
            elif weight_rule == 'r42_bull_45_33_22':
                tmpl = [0.45, 0.33, 0.22] if bull else [1/3, 1/3, 1/3]
            else:
                raise ValueError(weight_rule)
            ws = [0.0] * n
            for rank_i, sym_i in enumerate(order):
                ws[sym_i] = tmpl[rank_i]
        elif weight_rule == 'r126_45_33_22':
            vals = [float(adj.iloc[t_sig][s] / adj.iloc[t_sig - 126][s] - 1.0) for s in syms]
            order = np.argsort(vals)[::-1]
            ws = [0.0] * n
            for rank_i, sym_i in enumerate(order):
                ws[sym_i] = [0.45, 0.33, 0.22][rank_i]
        elif weight_rule == 'anti_rk1_25_35_40':
            ws = [0.25, 0.35, 0.40]
        elif weight_rule == 'anti_rk1_20_40_40':
            ws = [0.20, 0.40, 0.40]
        elif weight_rule == 'anti_rk1_15_40_45':
            ws = [0.15, 0.40, 0.45]
        else:
            raise ValueError(weight_rule)
        return ws

    for per, end_d in zip(orders, end_dates):
        sig_d = per['date']
        day_sig = pd.Timestamp(sig_d)
        t_sig = idx.get_loc(day_sig)
        t_exec = idx[t_sig + 1]
        t1 = pd.Timestamp(end_d)
        syms = per['symbols']
        scores = per['scores']

        ws = compute_weights(syms, scores, t_sig, day_sig)
        eq_scale = 1.0
        target_w: dict[str, float] = {}
        if spy200_def > 0 and float(adj.at[day_sig, 'SPY']) < float(spy_sma200.at[day_sig]):
            eq_scale = 1.0 - spy200_def
            safe_s = pick_safe_asset(day_sig, adj, sma20_def, ret21_def)
            target_w[safe_s] = spy200_def
        for s, w in zip(syms, ws):
            target_w[s] = target_w.get(s, 0.0) + w * eq_scale

        # Execute month-start rebalance at t_exec open
        eq_exec = cash + sum(u * float(adj_open.at[t_exec, s]) for s, u in holdings.items())
        all_s = set(holdings) | set(target_w)
        old_val = {s: holdings.get(s, 0.0) * float(adj_open.at[t_exec, s]) for s in all_s}
        eq_after = eq_exec
        for _ in range(8):
            traded = sum(abs(eq_after * target_w.get(s, 0.0) - old_val.get(s, 0.0)) for s in all_s)
            eq_after = eq_exec - traded * fee
        holdings = {s: (eq_after * w) / float(adj_open.at[t_exec, s]) for s, w in target_w.items() if w > 0}
        cash = 0.0

        port_peak = eq_after
        hedged = False
        hedge_sym: str | None = None
        triggers_this_mo = 0
        rest_streak = 0
        pend_cut_safe: str | None = None
        pend_restore = False
        pend_rebal_w: dict[str, float] | None = None

        entry_px = {s: float(adj_open.at[t_exec, s]) for s in syms}
        spy_entry = float(adj_open.at[t_exec, 'SPY'])
        active = set(syms)
        pend_stop_syms: list[tuple[str, bool]] = []  # (sym, is_bull)

        days = idx[(idx >= t_exec) & (idx <= t1)]
        for day_i, d_cur in enumerate(days):
            # Pending single-stock dual stop execution
            if pend_stop_syms:
                for s_stop, is_bull in pend_stop_syms:
                    if s_stop in holdings and s_stop in active:
                        proc = holdings.pop(s_stop) * float(adj_open.at[d_cur, s_stop]) * (1.0 - fee)
                        active.discard(s_stop)
                        extra_trades += 1
                        if is_bull and active:
                            each = proc / len(active)
                            for s_rem in active:
                                holdings[s_rem] = holdings.get(s_rem, 0.0) + (each * (1.0 - fee)) / float(adj_open.at[d_cur, s_rem])
                        else:
                            safe_s = pick_safe_asset(d_cur, adj, sma20_def, ret21_def) if ca_safe_mode == 'tlt_gld' else 'SHV'
                            holdings[safe_s] = holdings.get(safe_s, 0.0) + (proc * (1.0 - fee)) / float(adj_open.at[d_cur, safe_s])
                pend_stop_syms.clear()

            # Pending intramonth rebalance
            if pend_rebal_w is not None and not hedged:
                eq_op = cash + sum(u * float(adj_open.at[d_cur, s]) for s, u in holdings.items())
                all_s = set(holdings) | set(pend_rebal_w)
                ov = {s: holdings.get(s, 0.0) * float(adj_open.at[d_cur, s]) for s in all_s}
                ea = eq_op
                for _ in range(6):
                    tr = sum(abs(ea * pend_rebal_w.get(s, 0.0) - ov.get(s, 0.0)) for s in all_s)
                    ea = eq_op - tr * fee
                holdings = {s: (ea * w) / float(adj_open.at[d_cur, s]) for s, w in pend_rebal_w.items() if w > 0}
                extra_trades += len(pend_rebal_w)
                pend_rebal_w = None

            # Pending CA cut/restore
            if pend_cut_safe is not None and not hedged:
                proc = 0.0
                for s in list(active):
                    if s in holdings:
                        su = holdings[s] * ca_cut
                        holdings[s] -= su
                        proc += su * float(adj_open.at[d_cur, s]) * (1.0 - fee)
                        extra_trades += 1
                if proc > 0:
                    holdings[pend_cut_safe] = holdings.get(pend_cut_safe, 0.0) + (proc * (1.0 - fee)) / float(adj_open.at[d_cur, pend_cut_safe])
                hedged = True
                hedge_sym = pend_cut_safe
                triggers_this_mo += 1
                rest_streak = 0
                pend_cut_safe = None
            elif pend_restore and hedged:
                proc = 0.0
                if hedge_sym and hedge_sym in holdings:
                    proc = holdings.pop(hedge_sym) * float(adj_open.at[d_cur, hedge_sym]) * (1.0 - fee)
                    extra_trades += 1
                if proc > 0 and active:
                    # Restore proportionally to initial weights of active stocks
                    act_w = {s: target_w.get(s, 1.0 / len(active)) for s in active}
                    sw = sum(act_w.values())
                    for s, w in act_w.items():
                        holdings[s] = holdings.get(s, 0.0) + (proc * (w / sw) * (1.0 - fee)) / float(adj_open.at[d_cur, s])
                hedged = False
                hedge_sym = None
                pend_restore = False

            eq_close = cash + sum(u * float(adj.at[d_cur, s]) for s, u in holdings.items())
            nav[d_cur] = eq_close
            if eq_close > port_peak:
                port_peak = eq_close

            if d_cur == t1:
                continue

            spy_c = float(adj.at[d_cur, 'SPY'])
            # Dual single-stock stop check
            if (dual_stop is not None or dual_rel_stop is not None) and active:
                spy_mtd = spy_c / spy_entry - 1.0
                is_bull = spy_c > float(spy_sma50.at[d_cur])
                for s in list(active):
                    s_mtd = float(adj.at[d_cur, s]) / entry_px[s] - 1.0
                    if (dual_stop is not None and s_mtd <= -dual_stop) or (dual_rel_stop is not None and (s_mtd - spy_mtd) <= -dual_rel_stop):
                        pend_stop_syms.append((s, is_bull))

            # Intramonth rebalance check
            if rebal_mode is not None and not hedged and len(active) == 3:
                if (rebal_mode == 'mid_eq' and day_i == 9) or (rebal_mode == 'weekly_eq' and day_i in (4, 9, 14)):
                    pend_rebal_w = {s: 1.0 / 3.0 for s in syms}
                elif rebal_mode in ('mid_mom', 'mid_rev') and day_i == 9:
                    mtds = [float(adj.at[d_cur, s]) / entry_px[s] - 1.0 for s in syms]
                    order = np.argsort(mtds)[::-1] if rebal_mode == 'mid_mom' else np.argsort(mtds)
                    tmpl = [0.45, 0.33, 0.22]
                    pend_rebal_w = {syms[si]: tmpl[ri] for ri, si in enumerate(order)}

            # Crisis-Alpha PortShock check
            if ca_enabled:
                port_dd = eq_close / port_peak - 1.0
                if not hedged and triggers_this_mo < ca_max_triggers and port_dd <= -ca_shock and spy_c < float(spy_sma50.at[d_cur]):
                    pend_cut_safe = pick_safe_asset(d_cur, adj, sma20_def, ret21_def) if ca_safe_mode == 'tlt_gld' else 'SHV'
                elif hedged and ca_restore_sma > 0:
                    if spy_c > float(spy_sma_rest.at[d_cur]):
                        rest_streak += 1
                        if rest_streak >= ca_confirm_rest:
                            pend_restore = True
                    else:
                        rest_streak = 0

    return pd.Series(nav).sort_index(), extra_trades


def main():
    periods, adj, adj_open, rets, sma200 = load_10y_data()
    rf = adj['SHV']
    orders = load_first88_orders()

    candidates = [
        # Baseline
        ('00_Baseline_1159', dict()),
        # Family A: Weighting (closing t-42 gap & anti-extremity)
        ('A1_r63_45_33_22', dict(weight_rule='r63_45_33_22')),
        ('A2_r63_50_30_20', dict(weight_rule='r63_50_30_20')),
        ('A3_r42_45_33_22', dict(weight_rule='r42_45_33_22')),
        ('A4_r42_50_30_20', dict(weight_rule='r42_50_30_20')),
        ('A5_r126_45_33_22', dict(weight_rule='r126_45_33_22')),
        ('A6_r63_bull_50_30_20', dict(weight_rule='r63_bull_50_30_20')),
        ('A7_r42_bull_50_30_20', dict(weight_rule='r42_bull_50_30_20')),
        ('A8_r63_soft_z', dict(weight_rule='r63_soft_z')),
        ('A9_anti_rk1_25_35_40', dict(weight_rule='anti_rk1_25_35_40')),
        ('A10_anti_rk1_20_40_40', dict(weight_rule='anti_rk1_20_40_40')),
        ('A11_r42_pos_gate', dict(weight_rule='r42_pos_gate')),
        ('A12_r63_blend_anti', dict(weight_rule='r63_blend_anti')),
        ('A13_r42_blend_anti', dict(weight_rule='r42_blend_anti')),
        # Family B: Crisis-Alpha variants
        ('B0_CA1_base', dict(ca_enabled=True)),
        ('B1_CA1_oneshot', dict(ca_enabled=True, ca_max_triggers=1)),
        ('B2_CA1_hold_eom', dict(ca_enabled=True, ca_restore_sma=0)),
        ('B3_CA1_cut60', dict(ca_enabled=True, ca_cut=0.60)),
        ('B4_CA1_cut75', dict(ca_enabled=True, ca_cut=0.75)),
        ('B5_CA1_s10', dict(ca_enabled=True, ca_restore_sma=10)),
        ('B6_CA1_shock8', dict(ca_enabled=True, ca_shock=0.08)),
        ('B7_CA1_shock12', dict(ca_enabled=True, ca_shock=0.12)),
        ('B8_CA1_confirm2_rest', dict(ca_enabled=True, ca_confirm_rest=2)),
        ('B9_CA1_spy200_def25', dict(ca_enabled=True, spy200_def=0.25)),
        # Family C: Regime-separated single-stock stops
        ('C1_dual_stop15', dict(dual_stop=0.15)),
        ('C2_dual_stop12', dict(dual_stop=0.12)),
        ('C3_dual_stop18', dict(dual_stop=0.18)),
        ('C4_dual_rel_stop12', dict(dual_rel_stop=0.12)),
        # Family D: Intramonth cadence / rebalance
        ('D1_midmonth_eq', dict(rebal_mode='mid_eq')),
        ('D2_weekly_eq', dict(rebal_mode='weekly_eq')),
        ('D3_midmonth_mom', dict(rebal_mode='mid_mom')),
        ('D4_midmonth_rev', dict(rebal_mode='mid_rev')),
        # Family E: Synergy (A Weighting + B Crisis-Alpha)
        ('E1_r63_45_CA1', dict(weight_rule='r63_45_33_22', ca_enabled=True)),
        ('E2_r63_bull50_CA1', dict(weight_rule='r63_bull_50_30_20', ca_enabled=True)),
        ('E3_r42_bull50_CA1', dict(weight_rule='r42_bull_50_30_20', ca_enabled=True)),
        ('E4_anti25_CA1', dict(weight_rule='anti_rk1_25_35_40', ca_enabled=True)),
        ('E5_anti20_CA1', dict(weight_rule='anti_rk1_20_40_40', ca_enabled=True)),
        ('E6_r63_blend_anti_CA1', dict(weight_rule='r63_blend_anti', ca_enabled=True)),
        ('E7_r42_blend_anti_CA1', dict(weight_rule='r42_blend_anti', ca_enabled=True)),
        ('E8_r63_softz_CA1', dict(weight_rule='r63_soft_z', ca_enabled=True)),
        ('E9_r63_bull50_CA1_1sh', dict(weight_rule='r63_bull_50_30_20', ca_enabled=True, ca_max_triggers=1)),
        ('E10_r63_blend_CA1_1sh', dict(weight_rule='r63_blend_anti', ca_enabled=True, ca_max_triggers=1)),
    ]

    hdr = f'{"Candidate":24s} | {"e53 CAGR/Shp/DD":20s} | {"r35 CAGR/Shp/DD":20s} | {"first88 CAGR/Vol/Shp/ExS/DD/Clm":36s} | Tr'
    print(hdr)
    print('-' * len(hdr))
    rows = []
    for name, kw in candidates:
        nav, tr = simulate_first88(orders, adj, adj_open, rets, **kw)
        m53 = stats(nav, rf, '2016-08-17', '2020-12-31')
        m35 = stats(nav, rf, '2020-12-31', '2023-11-30')
        m88 = stats(nav, rf, '2016-08-17', '2023-11-30')
        mark = ' *PARETO*' if (m88['cagr'] >= 0.5712 and m88['sharpe'] > 1.685 and m53['sharpe'] >= 1.538 and m35['sharpe'] >= 1.899) else (
               ' *DOM*' if (m88['cagr'] >= 0.5712 and m88['sharpe'] > 1.685) else '')
        print(
            f'{name:24s} | {m53["cagr"]:+5.1%}/{m53["sharpe"]:4.2f}/{m53["dd"]:+5.1%}  | '
            f'{m35["cagr"]:+5.1%}/{m35["sharpe"]:4.2f}/{m35["dd"]:+5.1%}  | '
            f'{m88["cagr"]:+6.2%}/{m88["vol"]:4.1%}/{m88["sharpe"]:5.3f}/{m88["ex_sharpe"]:5.3f}/{m88["dd"]:+5.1%}/{m88["calmar"]:4.2f} | {tr:3d}{mark}'
        )
        rows.append({'name': name, 'params': kw, 'e53': m53, 'r35': m35, 'f88': m88, 'tr': tr})

    (OUT_DIR / 'FIRST88_ROUND1.json').write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    main()
