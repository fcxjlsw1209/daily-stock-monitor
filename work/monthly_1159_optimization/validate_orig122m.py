"""Phase 2 Blind Validation on Original 10.1Y Dataset (2016-08-17 .. 2026-09-24).

Evaluates the 7 candidates frozen strictly from first88 (2016-08-17 .. 2023-11-30)
across first88, blind later34 (2023-11-30 .. 2026-09-24), and full orig_122m (2016-08-17 .. 2026-09-24)
on BOTH Next-Open + 5bps/side AND Same-Close 0bps.
Post-cutoff Q4 2026 OOS (2026-09-24 .. 2026-12-09) is NOT touched here.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'work/monthly_1159_optimization'
sys.path.insert(0, str(OUT_DIR))
from run_10y_sharpe_study import load_10y_data, stats
from explore_first88_round2 import simulate_r2

ALIAS = {'research_equity_FB': 'META'}


def load_orig122_orders():
    o1159 = json.loads((ROOT / 'outputs/monthly_relative_sign1159/ORDERS.json').read_text())
    return [
        {
            'date': p['date'],
            'symbols': [ALIAS.get(s, s) for s in p['symbols']],
            'scores': list(p['scores']),
        }
        for p in o1159['agree_only']
    ]


def main():
    periods, adj, adj_open, rets, sma200 = load_10y_data()
    rf = adj['SHV']
    orders = load_orig122_orders()

    frozen = [
        ('M0_Baseline_1159', dict()),
        ('M1_WeightOnly_softzB63', dict(w_kind='soft_z_bull', lookback=63, alpha=0.35)),
        ('M2_WeightOnly_posGate42', dict(w_kind='pos_gate', lookback=42)),
        ('M3_HedgeOnly_CA_eom', dict(ca_enabled=True, ca_shock=0.10, ca_cut=0.50, ca_restore_sma=0)),
        ('M4_CORE_softzB63_CA_eom', dict(w_kind='soft_z_bull', lookback=63, alpha=0.35, ca_enabled=True, ca_shock=0.10, ca_cut=0.50, ca_restore_sma=0)),
        ('M5_CORE_posGate42_CA_eom', dict(w_kind='pos_gate', lookback=42, ca_enabled=True, ca_shock=0.10, ca_cut=0.50, ca_restore_sma=0)),
        ('M6_BLEND_softzAnti_CA_eom', dict(w_kind='blend_softz_anti', lookback=63, alpha=0.35, ca_enabled=True, ca_shock=0.10, ca_cut=0.50, ca_restore_sma=0)),
    ]

    for mode_label, sc_flag in [('NEXT-OPEN + 5bps/side (Realistic Primary)', False), ('SAME-CLOSE 0bps (Original Repo Headline)', True)]:
        print(f'\n=== {mode_label} | ORIGINAL DATASET (2016-08-17 .. 2026-09-24) ===')
        hdr = (
            f'{"Candidate":26s} | {"first88 CAGR/Shp/DD":22s} | {"later34(BLIND) CAGR/Shp/DD":26s} | '
            f'{"Orig10.1Y CAGR/Vol/Shp/ExS/DD/Clm":36s} | Tr'
        )
        print(hdr)
        print('-' * len(hdr))
        base_m122 = None
        for name, kw in frozen:
            nav, tr = simulate_r2(orders, adj, adj_open, rets, end_cutoff='2026-09-24', same_close=sc_flag, **kw)
            m88 = stats(nav, rf, '2016-08-17', '2023-11-30')
            m34 = stats(nav, rf, '2023-11-30', '2026-09-24')
            m122 = stats(nav, rf, '2016-08-17', '2026-09-24')
            if base_m122 is None:
                base_m122 = m122
            dom = ''
            if name != 'M0_Baseline_1159':
                if m122['cagr'] >= base_m122['cagr'] and m122['sharpe'] > base_m122['sharpe']:
                    dom = ' ***GOAL MET***'
                elif m122['sharpe'] >= base_m122['sharpe'] and m122['cagr'] > base_m122['cagr']:
                    dom = ' ***GOAL MET***'
            print(
                f'{name:26s} | {m88["cagr"]:+6.2%}/{m88["sharpe"]:5.3f}/{m88["dd"]:+5.1%}  | '
                f'{m34["cagr"]:+7.2%}/{m34["sharpe"]:5.3f}/{m34["dd"]:+5.1%}     | '
                f'{m122["cagr"]:+6.2%}/{m122["vol"]:4.1%}/{m122["sharpe"]:5.3f}/{m122["ex_sharpe"]:5.3f}/{m122["dd"]:+5.1%}/{m122["calmar"]:4.2f} | {tr:2d}{dom}'
            )


if __name__ == '__main__':
    main()
