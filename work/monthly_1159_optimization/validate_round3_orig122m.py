"""Phase 2B Blind Validation of Round-3 Frozen Candidates on Original 10.1Y Dataset (2016-08-17 .. 2026-09-24).

All candidates were developed and frozen STRICTLY on first88 (2016-08-17 .. 2023-11-30).
Evaluated blind on later34 (2023-11-30 .. 2026-09-24) and full orig_122m (2016-08-17 .. 2026-09-24)
on BOTH Next-Open + 5bps/side AND Same-Close 0bps.
Post-cutoff Q4 2026 OOS is NOT touched here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'work/monthly_1159_optimization'
sys.path.insert(0, str(OUT_DIR))
from run_10y_sharpe_study import load_10y_data, stats
from explore_first88_round1 import pick_safe_asset
from explore_first88_round3 import load_extra_panel, clenow_score
from validate_orig122m import load_orig122_orders


def softmax_w(vals, alpha=0.35, lo=0.18, hi=0.52):
    v = np.asarray(vals, dtype=float)
    sd = float(np.std(v))
    if not np.isfinite(sd) or sd < 1e-9:
        return np.full(len(v), 1.0 / len(v))
    z = (v - np.mean(v)) / max(sd, 1e-6)
    w = np.exp(alpha * np.clip(z, -2.0, 2.0))
    w = np.clip(w / w.sum(), lo, hi)
    return w / w.sum()


def simulate_k(
    orders, adj, adj_open, rets, sec_map, *,
    w_mode: str = 'equal',
    lb: int = 63,
    alpha: float = 0.35,
    same3_def: float = 0.0,
    ca_mode: str = 'none',
    end_cutoff: str = '2026-09-24',
    fee_bps: float = 5.0,
    same_close: bool = False,
):
    fee = 0.0 if same_close else fee_bps / 10000.0
    ex_df = adj if same_close else adj_open
    idx = adj.index
    spy_sma50 = adj['SPY'].rolling(50).mean()
    sma20_all = adj.rolling(20).mean()
    sma20_def = adj[['TLT', 'GLD']].rolling(20).mean()
    ret21_def = adj[['TLT', 'GLD']].pct_change(21)

    use_o = [p for p in orders if pd.Timestamp(p['date']) < pd.Timestamp(end_cutoff)]
    dates = [p['date'] for p in use_o]
    ends = dates[1:] + [end_cutoff]
    holdings: dict[str, float] = {}
    cash = 1.0
    nav = {pd.Timestamp(dates[0]): 1.0}
    tr = 0
    events = []

    for per, end_d in zip(use_o, ends):
        day = pd.Timestamp(per['date'])
        t_sig = idx.get_loc(day)
        t_ex = day if same_close else idx[t_sig + 1]
        t1 = pd.Timestamp(end_d)
        syms = per['symbols']
        n = len(syms)
        bull = float(adj.at[day, 'SPY']) > float(spy_sma50.at[day])

        if w_mode == 'equal' or (w_mode.endswith('_bull') and not bull):
            ws = np.full(n, 1.0 / n)
        else:
            base_m = w_mode.replace('_bull', '')
            if base_m == 'clenow':
                vals = [clenow_score(adj.iloc[t_sig - lb + 1:t_sig + 1][s].to_numpy()) for s in syms]
                ws = softmax_w(vals, alpha)
            elif base_m == 'updn':
                vals = []
                for s in syms:
                    r = rets.iloc[t_sig - lb + 1:t_sig + 1][s].to_numpy()
                    vals.append(np.sqrt(np.mean(np.maximum(r, 0) ** 2)) / max(np.sqrt(np.mean(np.minimum(r, 0) ** 2)), 1e-4))
                ws = softmax_w(vals, alpha)
            elif base_m == 'clen_updn':
                v1 = [clenow_score(adj.iloc[t_sig - lb + 1:t_sig + 1][s].to_numpy()) for s in syms]
                v2 = []
                for s in syms:
                    r = rets.iloc[t_sig - lb + 1:t_sig + 1][s].to_numpy()
                    v2.append(np.sqrt(np.mean(np.maximum(r, 0) ** 2)) / max(np.sqrt(np.mean(np.minimum(r, 0) ** 2)), 1e-4))
                ws = 0.5 * softmax_w(v1, alpha) + 0.5 * softmax_w(v2, alpha)
            else:
                raise ValueError(w_mode)

        tw = {s: float(w) for s, w in zip(syms, ws)}
        if same3_def > 0 and len({sec_map.get(s, s) for s in syms}) == 1:
            tw = {s: w * (1.0 - same3_def) for s, w in tw.items()}
            safe_s = pick_safe_asset(day, adj, sma20_def, ret21_def)
            tw[safe_s] = tw.get(safe_s, 0.0) + same3_def

        eq_ex = cash + sum(u * float(ex_df.at[t_ex, s]) for s, u in holdings.items())
        all_s = set(holdings) | set(tw)
        ov = {s: holdings.get(s, 0.0) * float(ex_df.at[t_ex, s]) for s in all_s}
        ea = eq_ex
        for _ in range(8):
            ea = eq_ex - sum(abs(ea * tw.get(s, 0.0) - ov.get(s, 0.0)) for s in all_s) * fee
        holdings = {s: (ea * w) / float(ex_df.at[t_ex, s]) for s, w in tw.items() if w > 0}
        cash = 0.0

        peak = ea
        hedged = False
        pend_safe: str | None = None
        pend_reason: str = ''
        if same_close:
            nav[t_ex] = ea
            days = idx[(idx > t_ex) & (idx <= t1)]
        else:
            days = idx[(idx >= t_ex) & (idx <= t1)]

        for d_cur in days:
            if not same_close and pend_safe is not None and not hedged:
                proc = 0.0
                for s in syms:
                    if s in holdings:
                        su = holdings[s] * 0.5
                        holdings[s] -= su
                        proc += su * float(adj_open.at[d_cur, s]) * (1.0 - fee)
                        tr += 1
                if proc > 0:
                    holdings[pend_safe] = holdings.get(pend_safe, 0.0) + (proc * (1.0 - fee)) / float(adj_open.at[d_cur, pend_safe])
                events.append({'date': str(d_cur.date()), 'into': pend_safe, 'reason': pend_reason})
                hedged = True
                pend_safe = None

            eq_c = cash + sum(u * float(adj.at[d_cur, s]) for s, u in holdings.items())
            nav[d_cur] = eq_c
            if eq_c > peak:
                peak = eq_c
            if d_cur == t1 or ca_mode == 'none' or hedged:
                continue

            dd = eq_c / peak - 1.0
            spy_w = float(adj.at[d_cur, 'SPY']) < float(spy_sma50.at[d_cur])
            trig_macro = (dd <= -0.10 and spy_w)
            trig_bask = False
            if ca_mode == 'ca_basket14':
                all_b20 = all(float(adj.at[d_cur, s]) < float(sma20_all.at[d_cur, s]) for s in syms)
                trig_bask = (dd <= -0.14 and all_b20)
            if trig_macro or trig_bask:
                sf = pick_safe_asset(d_cur, adj, sma20_def, ret21_def)
                rsn = 'MACRO' if trig_macro else 'BASKET14'
                if same_close:
                    proc = 0.0
                    for s in syms:
                        if s in holdings:
                            su = holdings[s] * 0.5
                            holdings[s] -= su
                            proc += su * float(adj.at[d_cur, s])
                            tr += 1
                    holdings[sf] = holdings.get(sf, 0.0) + proc / float(adj.at[d_cur, sf])
                    events.append({'date': str(d_cur.date()), 'into': sf, 'reason': rsn})
                    hedged = True
                else:
                    pend_safe = sf
                    pend_reason = rsn

    return pd.Series(nav).sort_index(), tr, events


def main():
    periods, adj, adj_open, rets, sma200 = load_10y_data()
    rf = adj['SHV']
    orders = load_orig122_orders()
    sec_map, _, _, _, _ = load_extra_panel()

    frozen = [
        ('00_Baseline_1159', dict(w_mode='equal', ca_mode='none')),
        ('K0_CA_basket14_only', dict(w_mode='equal', ca_mode='ca_basket14')),
        ('K_clenB_only', dict(w_mode='clenow_bull', lb=63, alpha=0.35, ca_mode='none')),
        ('K_updnB_only', dict(w_mode='updn_bull', lb=63, alpha=0.35, ca_mode='none')),
        ('K_clenUpdnB_only', dict(w_mode='clen_updn_bull', lb=63, alpha=0.35, ca_mode='none')),
        ('K3_clenB_b14', dict(w_mode='clenow_bull', lb=63, alpha=0.35, ca_mode='ca_basket14')),
        ('K7_updnB_b14', dict(w_mode='updn_bull', lb=63, alpha=0.35, ca_mode='ca_basket14')),
        ('K9_clenUpdnB_eom', dict(w_mode='clen_updn_bull', lb=63, alpha=0.35, ca_mode='ca_eom')),
        ('K10_clenUpdnB_b14', dict(w_mode='clen_updn_bull', lb=63, alpha=0.35, ca_mode='ca_basket14')),
        ('K11_clenUpdnB_a25_b14', dict(w_mode='clen_updn_bull', lb=63, alpha=0.25, ca_mode='ca_basket14')),
        ('K12_clenUpdnB_s3def25_b14', dict(w_mode='clen_updn_bull', lb=63, alpha=0.35, same3_def=0.25, ca_mode='ca_basket14')),
    ]

    for mode_label, sc_flag in [('NEXT-OPEN + 5bps/side (Primary)', False), ('SAME-CLOSE 0bps (Repo Headline)', True)]:
        print(f'\n=== {mode_label} | ORIGINAL DATASET (2016-08-17 .. 2026-09-24) ===')
        hdr = (
            f'{"Candidate":26s} | {"first88 CAGR/Shp/DD":22s} | {"later34(BLIND) CAGR/Shp/DD":26s} | '
            f'{"Orig10.1Y CAGR/Vol/Shp/ExS/DD/Clm":36s} | Tr'
        )
        print(hdr)
        print('-' * len(hdr))
        base122 = None
        base34 = None
        for name, kw in frozen:
            nav, tr, _ = simulate_k(orders, adj, adj_open, rets, sec_map, end_cutoff='2026-09-24', same_close=sc_flag, **kw)
            m88 = stats(nav, rf, '2016-08-17', '2023-11-30')
            m34 = stats(nav, rf, '2023-11-30', '2026-09-24')
            m122 = stats(nav, rf, '2016-08-17', '2026-09-24')
            if base122 is None:
                base122 = m122
                base34 = m34
            tag = ''
            if name != '00_Baseline_1159':
                beat122 = (m122['cagr'] >= base122['cagr'] and m122['sharpe'] > base122['sharpe']) or (
                    m122['sharpe'] >= base122['sharpe'] and m122['cagr'] > base122['cagr']
                )
                beat34_s = m34['sharpe'] >= base34['sharpe']
                if beat122 and beat34_s:
                    tag = ' ***GOLD (BOTH SPLITS)***'
                elif beat122:
                    tag = ' **GOAL MET**'
            print(
                f'{name:26s} | {m88["cagr"]:+6.2%}/{m88["sharpe"]:5.3f}/{m88["dd"]:+5.1%}  | '
                f'{m34["cagr"]:+7.2%}/{m34["sharpe"]:5.3f}/{m34["dd"]:+5.1%}     | '
                f'{m122["cagr"]:+6.2%}/{m122["vol"]:4.1%}/{m122["sharpe"]:5.3f}/{m122["ex_sharpe"]:5.3f}/{m122["dd"]:+5.1%}/{m122["calmar"]:4.2f} | {tr:2d}{tag}'
            )


if __name__ == '__main__':
    main()
