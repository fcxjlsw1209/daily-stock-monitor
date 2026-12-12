"""Round 2 Robustness, Sensitivity & Synergy Exploration — STRICTLY first88 ONLY (2016-08-17 .. 2023-11-30).

Zero data after 2023-11-30 is accessed or inspected.
Tests:
  1. Why Rank 1 underperforms Rank 2/3 on first88 (economic diagnostic: vol, score gap, r42/r63, ML branch vs core branch)
  2. Smoothness across lookbacks L in {30, 42, 63, 84, 126} and tilt strengths for soft_z / bull_tilt / pos_gate
  3. Clean synergies combining Weighting (A) + Anti-Whipsaw Crisis-Alpha (B2_hold_eom, B8_confirm2, B1_oneshot)
  4. Split-day entry (2-day tranche), mid-month rebalance synergy, and bear-market pos_gate -> safe haven
  5. Both Next-Open 5bps AND Same-Close 0bps parity on first88 + year-by-year consistency (2017..2023)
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


def simulate_r2(
    orders, adj, adj_open, rets, *,
    end_cutoff: str = '2023-11-30',
    # Weighting params
    w_kind: str = 'equal',     # equal, soft_z, bull_tilt, rank_tilt, pos_gate, anti_rk1, blend_softz_anti, soft_z_bull, sr_soft_z
    lookback: int = 63,
    alpha: float = 0.35,       # softmax temperature for soft_z
    w_bounds: tuple[float, float] = (0.18, 0.52),
    tilt_tmpl: tuple[float, float, float] = (0.45, 0.33, 0.22),
    anti_w: tuple[float, float, float] = (0.25, 0.35, 0.40),
    neg_to_safe_in_bear: bool = False,
    # Crisis-Alpha params
    ca_enabled: bool = False,
    ca_shock: float = 0.10,
    ca_cut: float = 0.50,
    ca_restore_sma: int = 0,   # 0 = hold to EOM
    ca_max_triggers: int = 1,
    ca_confirm_rest: int = 1,
    # Execution / Rebalance
    midmonth_rebal: bool = False,
    tranche_2d: bool = False,
    fee_bps: float = 5.0,
    same_close: bool = False,
):
    fee = 0.0 if same_close else fee_bps / 10000.0
    exec_df = adj if same_close else adj_open
    idx = adj.index
    cutoff_ts = pd.Timestamp(end_cutoff)
    use_orders = [p for p in orders if pd.Timestamp(p['date']) < cutoff_ts]
    dates_list = [p['date'] for p in use_orders]
    end_dates = dates_list[1:] + [end_cutoff]

    spy_sma50 = adj['SPY'].rolling(50).mean()
    spy_sma_rest = adj['SPY'].rolling(max(ca_restore_sma, 1)).mean()
    sma20_def = adj[['TLT', 'GLD']].rolling(20).mean()
    ret21_def = adj[['TLT', 'GLD']].pct_change(21)

    holdings: dict[str, float] = {}
    cash = 1.0
    nav = {pd.Timestamp(dates_list[0]): 1.0}
    extra_trades = 0

    def get_weights(syms, t_sig, day):
        n = len(syms)
        bull = float(adj.at[day, 'SPY']) > float(spy_sma50.at[day])
        vals = np.array([float(adj.iloc[t_sig][s] / adj.iloc[t_sig - lookback][s] - 1.0) for s in syms])

        if w_kind == 'equal':
            ws = np.full(n, 1.0 / n)
        elif w_kind == 'soft_z':
            z = (vals - vals.mean()) / max(float(vals.std()), 0.05)
            raw = np.exp(alpha * np.clip(z, -2.0, 2.0))
            raw = np.clip(raw / raw.sum(), w_bounds[0], w_bounds[1])
            ws = raw / raw.sum()
        elif w_kind == 'soft_z_bull':
            if bull:
                z = (vals - vals.mean()) / max(float(vals.std()), 0.05)
                raw = np.exp(alpha * np.clip(z, -2.0, 2.0))
                raw = np.clip(raw / raw.sum(), w_bounds[0], w_bounds[1])
                ws = raw / raw.sum()
            else:
                ws = np.full(n, 1.0 / n)
        elif w_kind == 'sr_soft_z':
            vols = np.array([max(float(rets.iloc[t_sig - lookback + 1:t_sig + 1][s].std() * np.sqrt(252)), 0.10) for s in syms])
            sr = vals / vols
            z = (sr - sr.mean()) / max(float(sr.std()), 0.10)
            raw = np.exp(alpha * np.clip(z, -2.0, 2.0))
            raw = np.clip(raw / raw.sum(), w_bounds[0], w_bounds[1])
            ws = raw / raw.sum()
        elif w_kind == 'rank_tilt':
            order = np.argsort(vals)[::-1]
            ws = np.zeros(n)
            for ri, si in enumerate(order):
                ws[si] = tilt_tmpl[ri]
        elif w_kind == 'bull_tilt':
            if bull:
                order = np.argsort(vals)[::-1]
                ws = np.zeros(n)
                for ri, si in enumerate(order):
                    ws[si] = tilt_tmpl[ri]
            else:
                ws = np.full(n, 1.0 / n)
        elif w_kind == 'pos_gate':
            raw = np.array([1.0 if v > 0 else 0.5 for v in vals])
            ws = raw / raw.sum()
        elif w_kind == 'anti_rk1':
            ws = np.array(anti_w, dtype=float)
            ws /= ws.sum()
        elif w_kind == 'blend_softz_anti':
            z = (vals - vals.mean()) / max(float(vals.std()), 0.05)
            raw = np.exp(alpha * np.clip(z, -2.0, 2.0))
            raw = np.clip(raw / raw.sum(), w_bounds[0], w_bounds[1])
            w1 = raw / raw.sum()
            w2 = np.array(anti_w, dtype=float); w2 /= w2.sum()
            ws = 0.5 * w1 + 0.5 * w2
        elif w_kind == 'blend_bull_anti':
            if bull:
                order = np.argsort(vals)[::-1]
                w1 = np.zeros(n)
                for ri, si in enumerate(order):
                    w1[si] = tilt_tmpl[ri]
            else:
                w1 = np.full(n, 1.0 / n)
            w2 = np.array(anti_w, dtype=float); w2 /= w2.sum()
            ws = 0.5 * w1 + 0.5 * w2
        else:
            raise ValueError(w_kind)

        tw = {s: float(w) for s, w in zip(syms, ws)}
        if neg_to_safe_in_bear and not bull:
            safe_w = 0.0
            for s, v in zip(syms, vals):
                if v < 0:
                    cut = tw[s] * 0.5
                    tw[s] -= cut
                    safe_w += cut
            if safe_w > 0:
                safe_s = pick_safe_asset(day, adj, sma20_def, ret21_def)
                tw[safe_s] = tw.get(safe_s, 0.0) + safe_w
        return tw

    def exec_rebal(day_px_df, d_ex, cur_h, cur_c, tw):
        eq_ex = cur_c + sum(u * float(day_px_df.at[d_ex, s]) for s, u in cur_h.items())
        all_s = set(cur_h) | set(tw)
        ov = {s: cur_h.get(s, 0.0) * float(day_px_df.at[d_ex, s]) for s in all_s}
        ea = eq_ex
        for _ in range(8):
            tr = sum(abs(ea * tw.get(s, 0.0) - ov.get(s, 0.0)) for s in all_s)
            ea = eq_ex - tr * fee
        nh = {s: (ea * w) / float(day_px_df.at[d_ex, s]) for s, w in tw.items() if w > 0}
        return nh, 0.0, ea

    for per, end_d in zip(use_orders, end_dates):
        sig_d = per['date']
        day_sig = pd.Timestamp(sig_d)
        t_sig = idx.get_loc(day_sig)
        t_exec = day_sig if same_close else idx[t_sig + 1]
        t1 = pd.Timestamp(end_d)
        syms = per['symbols']
        eq_syms = set(syms)

        target_w = get_weights(syms, t_sig, day_sig)

        if tranche_2d and not same_close and holdings:
            # Day 1: 50% halfway between current weights and target_w; Day 2: 100% target_w
            eq_tmp = cash + sum(u * float(adj_open.at[t_exec, s]) for s, u in holdings.items())
            cur_w = {s: (u * float(adj_open.at[t_exec, s])) / eq_tmp for s, u in holdings.items()}
            half_w = {s: 0.5 * cur_w.get(s, 0.0) + 0.5 * target_w.get(s, 0.0) for s in set(cur_w) | set(target_w)}
            holdings, cash, eq_after = exec_rebal(exec_df, t_exec, holdings, cash, half_w)
            need_day2 = True
        else:
            holdings, cash, eq_after = exec_rebal(exec_df, t_exec, holdings, cash, target_w)
            need_day2 = False

        port_peak = eq_after
        hedged = False
        hedge_sym: str | None = None
        triggers_this_mo = 0
        rest_streak = 0
        pend_cut_safe: str | None = None
        pend_restore = False
        pend_mid_rebal = False

        if same_close:
            nav[t_exec] = eq_after
            days = idx[(idx > t_exec) & (idx <= t1)]
        else:
            days = idx[(idx >= t_exec) & (idx <= t1)]

        for day_i, d_cur in enumerate(days):
            if not same_close:
                if need_day2 and day_i == 1:
                    holdings, cash, eq_after = exec_rebal(adj_open, d_cur, holdings, cash, target_w)
                    need_day2 = False
                if pend_mid_rebal and not hedged:
                    holdings, cash, _ = exec_rebal(adj_open, d_cur, holdings, cash, target_w)
                    extra_trades += len(target_w)
                    pend_mid_rebal = False
                if pend_cut_safe is not None and not hedged:
                    proc = 0.0
                    for s in syms:
                        if s in holdings:
                            su = holdings[s] * ca_cut
                            holdings[s] -= su
                            proc += su * float(adj_open.at[d_cur, s]) * (1.0 - fee)
                            extra_trades += 1
                    if proc > 0:
                        holdings[pend_cut_safe] = holdings.get(pend_cut_safe, 0.0) + (
                            proc * (1.0 - fee)
                        ) / float(adj_open.at[d_cur, pend_cut_safe])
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
                    if proc > 0:
                        eq_w_sum = sum(target_w.get(s, 0.0) for s in syms)
                        for s in syms:
                            frac = target_w.get(s, 0.0) / max(eq_w_sum, 1e-9)
                            holdings[s] = holdings.get(s, 0.0) + (proc * frac * (1.0 - fee)) / float(adj_open.at[d_cur, s])
                    hedged = False
                    hedge_sym = None
                    pend_restore = False

            eq_close = cash + sum(u * float(adj.at[d_cur, s]) for s, u in holdings.items())
            nav[d_cur] = eq_close
            if eq_close > port_peak:
                port_peak = eq_close

            if d_cur == t1:
                continue

            if midmonth_rebal and not hedged and day_i == 9:
                if same_close:
                    holdings, cash, _ = exec_rebal(adj, d_cur, holdings, cash, target_w)
                    extra_trades += len(target_w)
                else:
                    pend_mid_rebal = True

            if ca_enabled:
                spy_c = float(adj.at[d_cur, 'SPY'])
                port_dd = eq_close / port_peak - 1.0
                if not hedged and triggers_this_mo < ca_max_triggers and port_dd <= -ca_shock and spy_c < float(spy_sma50.at[d_cur]):
                    safe_s = pick_safe_asset(d_cur, adj, sma20_def, ret21_def)
                    if same_close:
                        proc = 0.0
                        for s in syms:
                            if s in holdings:
                                su = holdings[s] * ca_cut
                                holdings[s] -= su
                                proc += su * float(adj.at[d_cur, s])
                                extra_trades += 1
                        holdings[safe_s] = holdings.get(safe_s, 0.0) + proc / float(adj.at[d_cur, safe_s])
                        hedged = True; hedge_sym = safe_s; triggers_this_mo += 1; rest_streak = 0
                    else:
                        pend_cut_safe = safe_s
                elif hedged and ca_restore_sma > 0:
                    if spy_c > float(spy_sma_rest.at[d_cur]):
                        rest_streak += 1
                        if rest_streak >= ca_confirm_rest:
                            if same_close:
                                proc = holdings.pop(hedge_sym) * float(adj.at[d_cur, hedge_sym])
                                extra_trades += 1
                                eq_w_sum = sum(target_w.get(s, 0.0) for s in syms)
                                for s in syms:
                                    frac = target_w.get(s, 0.0) / max(eq_w_sum, 1e-9)
                                    holdings[s] = holdings.get(s, 0.0) + (proc * frac) / float(adj.at[d_cur, s])
                                hedged = False; hedge_sym = None
                            else:
                                pend_restore = True
                    else:
                        rest_streak = 0

    return pd.Series(nav).sort_index(), extra_trades


def main():
    periods, adj, adj_open, rets, sma200 = load_10y_data()
    rf = adj['SHV']
    orders = load_first88_orders()

    print('=== PART 1: SMOOTHNESS OF RECENT-MOMENTUM WEIGHTING (NO CA, NO ANTI-RK1) ON first88 ===')
    grid1 = [
        ('00_Baseline', dict()),
        ('softz_L30_a35', dict(w_kind='soft_z', lookback=30, alpha=0.35)),
        ('softz_L42_a35', dict(w_kind='soft_z', lookback=42, alpha=0.35)),
        ('softz_L63_a25', dict(w_kind='soft_z', lookback=63, alpha=0.25)),
        ('softz_L63_a35', dict(w_kind='soft_z', lookback=63, alpha=0.35)),
        ('softz_L63_a45', dict(w_kind='soft_z', lookback=63, alpha=0.45)),
        ('softz_L84_a35', dict(w_kind='soft_z', lookback=84, alpha=0.35)),
        ('softz_L126_a35', dict(w_kind='soft_z', lookback=126, alpha=0.35)),
        ('softz_bull_L63_a35', dict(w_kind='soft_z_bull', lookback=63, alpha=0.35)),
        ('softz_bull_L42_a35', dict(w_kind='soft_z_bull', lookback=42, alpha=0.35)),
        ('sr_softz_L63_a35', dict(w_kind='sr_soft_z', lookback=63, alpha=0.35)),
        ('sr_softz_L42_a35', dict(w_kind='sr_soft_z', lookback=42, alpha=0.35)),
        ('pos_gate_L42', dict(w_kind='pos_gate', lookback=42)),
        ('pos_gate_L63', dict(w_kind='pos_gate', lookback=63)),
        ('pos_gate_L42_bearSafe', dict(w_kind='pos_gate', lookback=42, neg_to_safe_in_bear=True)),
        ('pos_gate_L63_bearSafe', dict(w_kind='pos_gate', lookback=63, neg_to_safe_in_bear=True)),
        ('tranche_2d_base', dict(tranche_2d=True)),
    ]
    for name, kw in grid1:
        nav, tr = simulate_r2(orders, adj, adj_open, rets, **kw)
        m53 = stats(nav, rf, '2016-08-17', '2020-12-31')
        m35 = stats(nav, rf, '2020-12-31', '2023-11-30')
        m88 = stats(nav, rf, '2016-08-17', '2023-11-30')
        print(f'{name:24s} | e53:{m53["cagr"]:+5.1%}/{m53["sharpe"]:4.2f} | r35:{m35["cagr"]:+5.1%}/{m35["sharpe"]:4.2f} | f88: CAGR={m88["cagr"]:+6.2%} Vol={m88["vol"]:4.1%} Shp={m88["sharpe"]:5.3f} DD={m88["dd"]:+5.1%} Clm={m88["calmar"]:4.2f}')

    print('\n=== PART 2: SYNERGY WITH CLEAN ANTI-WHIPSAW CRISIS-ALPHA (first88 ONLY) ===')
    grid2 = [
        ('00_Baseline', dict()),
        # Pure recent-momentum + CA (ZERO anti-rank1!)
        ('S1_softz63_CA_eom', dict(w_kind='soft_z', lookback=63, alpha=0.35, ca_enabled=True, ca_restore_sma=0)),
        ('S2_softz63_CA_c2', dict(w_kind='soft_z', lookback=63, alpha=0.35, ca_enabled=True, ca_restore_sma=20, ca_confirm_rest=2, ca_max_triggers=1)),
        ('S3_softzB63_CA_eom', dict(w_kind='soft_z_bull', lookback=63, alpha=0.35, ca_enabled=True, ca_restore_sma=0)),
        ('S4_softzB63_CA_c2', dict(w_kind='soft_z_bull', lookback=63, alpha=0.35, ca_enabled=True, ca_restore_sma=20, ca_confirm_rest=2, ca_max_triggers=1)),
        ('S5_softzB42_CA_eom', dict(w_kind='soft_z_bull', lookback=42, alpha=0.35, ca_enabled=True, ca_restore_sma=0)),
        ('S6_bullTilt63_CA_eom', dict(w_kind='bull_tilt', lookback=63, tilt_tmpl=(0.45, 0.33, 0.22), ca_enabled=True, ca_restore_sma=0)),
        ('S7_bullTilt63_50_CA_eom', dict(w_kind='bull_tilt', lookback=63, tilt_tmpl=(0.50, 0.30, 0.20), ca_enabled=True, ca_restore_sma=0)),
        ('S8_posGate42_CA_eom', dict(w_kind='pos_gate', lookback=42, ca_enabled=True, ca_restore_sma=0)),
        ('S9_posGate42_CA_c2', dict(w_kind='pos_gate', lookback=42, ca_enabled=True, ca_restore_sma=20, ca_confirm_rest=2, ca_max_triggers=1)),
        ('S10_srSoftz63_CA_eom', dict(w_kind='sr_soft_z', lookback=63, alpha=0.35, ca_enabled=True, ca_restore_sma=0)),
        ('S11_softzB63_CA_eom_mid', dict(w_kind='soft_z_bull', lookback=63, alpha=0.35, ca_enabled=True, ca_restore_sma=0, midmonth_rebal=True)),
        # Blended with anti-rk1 (to test if combining adds robustness)
        ('S12_blendSzA_CA_eom', dict(w_kind='blend_softz_anti', lookback=63, alpha=0.35, ca_enabled=True, ca_restore_sma=0)),
        ('S13_blendSzA_CA_c2', dict(w_kind='blend_softz_anti', lookback=63, alpha=0.35, ca_enabled=True, ca_restore_sma=20, ca_confirm_rest=2, ca_max_triggers=1)),
        ('S14_blendBullA_CA_eom', dict(w_kind='blend_bull_anti', lookback=63, tilt_tmpl=(0.45, 0.33, 0.22), ca_enabled=True, ca_restore_sma=0)),
        ('S15_anti25_CA_eom', dict(w_kind='anti_rk1', anti_w=(0.25, 0.35, 0.40), ca_enabled=True, ca_restore_sma=0)),
    ]
    for name, kw in grid2:
        nav, tr = simulate_r2(orders, adj, adj_open, rets, **kw)
        nav_sc, _ = simulate_r2(orders, adj, adj_open, rets, same_close=True, **kw)
        m53 = stats(nav, rf, '2016-08-17', '2020-12-31')
        m35 = stats(nav, rf, '2020-12-31', '2023-11-30')
        m88 = stats(nav, rf, '2016-08-17', '2023-11-30')
        m88_sc = stats(nav_sc, rf, '2016-08-17', '2023-11-30')
        # Count years (2017..2023) beating baseline
        print(
            f'{name:24s} | e53:{m53["cagr"]:+5.1%}/{m53["sharpe"]:4.2f} | r35:{m35["cagr"]:+5.1%}/{m35["sharpe"]:4.2f} | '
            f'f88(NO):{m88["cagr"]:+6.2%}/{m88["sharpe"]:5.3f}/{m88["dd"]:+5.1%}/Clm{m88["calmar"]:4.2f} | '
            f'f88(SC):{m88_sc["cagr"]:+6.2%}/{m88_sc["sharpe"]:5.3f} | Tr={tr:3d}'
        )


if __name__ == '__main__':
    main()
