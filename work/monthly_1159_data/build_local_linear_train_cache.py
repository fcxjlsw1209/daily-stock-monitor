"""Build the 5-year monthly plain10 + target training cache for monthly_local_linear70 / 1159.

Uses the exact frozen feature definitions from outputs/monthly_architecture_restart/study.py,
target definitions from outputs/monthly_target_definition70/labels.py, and validates directly
against outputs/monthly_local_linear70/model.py::annual_forecasts.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'work/monthly_1159_data'
PANEL_DIR = DATA_DIR / 'panel'
O = ROOT / 'outputs'
FIELDS = ('adj', 'open', 'close', 'high', 'low', 'volume')

SECTOR_ETF = {
    'Basic Materials': 'XLB', 'Communication Services': 'XLC', 'Energy': 'XLE',
    'Financial Services': 'XLF', 'Industrials': 'XLI', 'Technology': 'XLK',
    'Consumer Defensive': 'XLP', 'Real Estate': 'XLRE', 'Utilities': 'XLU',
    'Healthcare': 'XLV', 'Consumer Cyclical': 'XLY',
}
FOREIGN_ETF = {
    'ASML': 'XLK', 'ARM': 'XLK', 'TSM': 'XLK', 'BABA': 'XLY', 'NVO': 'XLV',
    'SAP': 'XLK', 'TM': 'XLY', 'SHEL': 'XLE', 'SKHY': 'XLK', 'BHP': 'XLB',
    'HSBC': 'XLF', 'SMFG': 'XLF', 'NVS': 'XLV', 'SNDK': 'XLK',
}
AUX = ['cmf21', 'cmf63', 'signed_volume', 'volume_ratio', 'close_location21', 'compression']


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rank_values(values) -> np.ndarray:
    return pd.Series(values, dtype=float).replace([np.inf, -np.inf], np.nan).rank(pct=True).fillna(0.5).to_numpy() - 0.5


def raw_frames(panel: dict[str, pd.DataFrame]):
    px = panel['adj']
    r = px.pct_change(fill_method=None)
    mom = {n: px.shift(42) / px.shift(n) - 1 for n in [126, 252]}
    v63 = r.rolling(63).std()
    span = (panel['high'] - panel['low']).replace(0, np.nan)
    loc = (2 * panel['close'] - panel['high'] - panel['low']) / span
    volume = panel['volume']
    f = dict(
        raw=mom[252],
        recent_risk=mom[252] / v63.replace(0, np.nan),
        vol=r.rolling(126).std(),
        signed_volume=(np.sign(r) * volume).rolling(63).sum() / volume.rolling(63).sum().replace(0, np.nan),
        volume_ratio=volume.rolling(21).mean() / volume.rolling(126).mean().replace(0, np.nan),
        close_location21=loc.rolling(21).mean(),
        compression=-r.rolling(21).std() / r.rolling(126).std().replace(0, np.nan),
    )
    for n in [21, 63]:
        f['cmf' + str(n)] = (loc * volume).rolling(n).sum() / volume.rolling(n).sum().replace(0, np.nan)
    good = px.notna().rolling(295).sum().eq(295) & px.gt(0) & mom[252].gt(0)
    return f, mom, good


def plain10_row(day: pd.Timestamp, ss: list[str], f: dict, mom: dict, sectors: pd.DataFrame, etfs: set[str]) -> np.ndarray:
    row = {k: rank_values(v.loc[day, ss]) for k, v in f.items()}
    rel_ranks = []
    for n in [126, 252]:
        rel = {}
        for s in ss:
            if s in etfs:
                rel[s] = np.nan
                continue
            b = FOREIGN_ETF.get(s, SECTOR_ETF.get(sectors.at[day, s]) if s in sectors else None)
            if b is None or b not in mom[n]:
                rel[s] = np.nan
                continue
            a_val, z_val = mom[n].at[day, s], mom[n].at[day, b]
            rel[s] = (1 + a_val) / (1 + z_val) - 1 if np.isfinite(a_val) and np.isfinite(z_val) and z_val > -1 else np.nan
        rel_ranks.append(rank_values(pd.Series(rel).reindex(ss)))
    row['sector'] = 0.5 * (rel_ranks[0] + rel_ranks[1])
    cols = ['raw', 'recent_risk', 'vol', 'sector'] + AUX
    return np.column_stack([row[c] for c in cols])


def main():
    pools_doc = json.loads((DATA_DIR / 'POOLS.json').read_text())
    etfs = pools_doc['theme17_etfs']
    etf_set = set(etfs)
    panel = {k: pd.read_csv(PANEL_DIR / f'{k}.csv.gz', index_col=0, parse_dates=True, low_memory=False) for k in FIELDS}
    panel['sectors'] = pd.read_csv(PANEL_DIR / 'sectors.csv.gz', index_col=0, parse_dates=True, low_memory=False)
    adj = panel['adj']

    f, mom, good = raw_frames(panel)
    month_dates = sorted(pools_doc['pools_32'].keys())

    # Consecutive pairs (signal_date -> next_month_end) form matured training months
    train_dates, train_ends, train_symbols, train_X, train_elig, train_full_path = [], [], [], [], [], []
    offsets = [0]
    for i in range(len(month_dates) - 1):
        d0, d1 = month_dates[i], month_dates[i + 1]
        t0, t1 = pd.Timestamp(d0), pd.Timestamp(d1)
        if t0 not in adj.index or t1 not in adj.index:
            continue
        ss = sorted(set(pools_doc['pools_32'][d0]) | etf_set)
        X_row = plain10_row(t0, ss, f, mom, panel['sectors'], etf_set)
        elig_row = good.loc[t0, ss].to_numpy(bool)
        # Full path validity between t0 and t1
        seg = adj.loc[t0:t1, ss]
        spy_ok = bool(adj.loc[t0:t1, 'SPY'].notna().all() and (adj.loc[t0:t1, 'SPY'] > 0).all())
        path_ok = (seg.notna().all() & seg.gt(0).all()).to_numpy(bool) & spy_ok
        train_dates.extend([d0] * len(ss))
        train_ends.extend([d1] * len(ss))
        train_symbols.extend(ss)
        train_X.append(X_row)
        train_elig.append(elig_row)
        train_full_path.append(elig_row & path_ok)
        offsets.append(offsets[-1] + len(ss))

    X_mat = np.vstack(train_X)
    elig_arr = np.concatenate(train_elig)
    good_arr = np.concatenate(train_full_path)
    dates_arr = np.array(train_dates, dtype='datetime64[D]')
    ends_arr = np.array(train_ends, dtype='datetime64[D]')
    syms_arr = np.array(train_symbols, dtype=str)

    labels_mod = load_mod('train_labels_mod', O / 'monthly_target_definition70/labels.py')
    target_data = labels_mod.build_targets(
        adj, dates_arr, ends_arr, syms_arr, elig_arr, good_arr, np.isfinite(X_mat).all(axis=1)
    )

    # Smoke-test frozen local_linear70 model.py on the live 2026-12-09 date!
    ll_model = load_mod('train_ll_model', O / 'monthly_local_linear70/model.py')
    live_date = pools_doc['as_of']
    live_day = pd.Timestamp(live_date)
    live_top32 = [r['symbol'] for r in pools_doc['recent_details'][live_date]['top32']]
    live_ss = sorted(set(live_top32) | etf_set)
    live_X = plain10_row(live_day, live_ss, f, mom, panel['sectors'], etf_set)
    live_elig = good.loc[live_day, live_ss].to_numpy(bool)
    live_good = live_elig & np.isfinite(live_X).all(axis=1)

    fc = ll_model.annual_forecasts(
        dates_arr, ends_arr, syms_arr, X_mat, target_data['targets'], target_data['good'],
        np.array([live_date] * len(live_ss), dtype='datetime64[D]'),
        np.array(live_ss, dtype=str), live_X, live_good,
    )
    print(f'Built LOCAL_LINEAR_TRAIN cache: {len(offsets)-1} matured months ({month_dates[0]}..{month_dates[-2]}), rows={len(syms_arr)}, valid_targets={int(target_data["good"].sum())}')
    print(f'Validated local_linear70/model.py on {live_date}: pooled_avail={int(fc["available"].sum())}/{int(live_good.sum())}, local_linear_avail={int(fc["local_available"].sum())}/{int(live_good.sum())}')

    np.savez_compressed(
        DATA_DIR / 'LOCAL_LINEAR_TRAIN.npz',
        dates=dates_arr,
        ends=ends_arr,
        symbols=syms_arr,
        offsets=np.array(offsets, dtype=int),
        X=X_mat,
        train_eligible=elig_arr,
        train_good=target_data['good'],
        **{f'target_{k}': v for k, v in target_data['targets'].items()},
    )
    meta = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'matured_months': len(offsets) - 1,
        'first_signal_date': month_dates[0],
        'last_matured_signal_date': month_dates[-2],
        'last_matured_end_date': month_dates[-1],
        'total_rows': int(len(syms_arr)),
        'valid_training_rows': int(target_data['good'].sum()),
        'feature_columns': ['raw', 'recent_risk', 'vol', 'sector'] + AUX,
        'smoke_test_2026_annual_fit': {
            'query_date': live_date,
            'annual_audit': fc['audit']['annual'],
            'pooled_available': int(fc['available'].sum()),
            'local_linear_available': int(fc['local_available'].sum()),
        },
    }
    (DATA_DIR / 'LOCAL_LINEAR_TRAIN_META.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    main()
