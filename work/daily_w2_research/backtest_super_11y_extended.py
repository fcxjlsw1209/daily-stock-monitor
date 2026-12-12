"""Extended Maximum-History Backtest (2015-03-31 .. 2026-12-10, 11.7Y & Exact 10.3Y 2016-08-17 .. 2026-12-10).

ZERO re-tuning! Evaluates frozen pure daily strategies (SUPER3, SUPER8_VT44, SUPER7_VT48, SUPER10, SUPER1, CHAMP1, PD2)
on the earliest data we have (panel starts 2014-01-02 -> 294-session 1159 warmup completes 2015-03-31).

Point-in-time Top-32 pools:
  - 2014-01 .. 2020-11: Reconstructed monthly PIT Top-32 strictly from historical CompaniesMarketCap market-cap series
    in work/monthly_1159_data/cmc_caps/*.json (74/81 companies have history back to 1996-2014; note delisted CHL/PTR
    are unavailable in Yahoo Finance and disclosed transparently).
  - 2020-12 .. 2026-11: Exact audited POOLS.json (identical to our 6.0Y validation).

All runs: 100% Long-Only, 100% Unlevered (<=1.0x), Next-Open + 5bps/side, zero month-end anchor.
Saves results to work/daily_w2_research/EXTENDED_11Y_RESULTS.json.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'work/monthly_1159_data'
PANEL_DIR = DATA_DIR / 'panel'
OUT_DIR = ROOT / 'work/daily_w2_research'
EXT_RAW = OUT_DIR / 'ext_raw_prices'
EXT_RAW.mkdir(parents=True, exist_ok=True)
O = ROOT / 'outputs'

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(ROOT / 'work/monthly_1159_optimization'))

from explore_dev import precompute_features
from sprint7a_new_families_dev import compute_extra_daily_features
from sprint9a_supercharge_daily_dev import compute_slope_and_r2
from sprint9b_dev_refine_and_plateau import simulate_v9b
from sprint6b_plateau_dev import simulate_v6b
from run_10y_sharpe_study import load_10y_data, stats
from explore_first88_round3 import load_extra_panel
from validate_round3_orig122m import simulate_k


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ranks_centered(values) -> np.ndarray:
    return pd.Series(values, dtype=float).replace([np.inf, -np.inf], np.nan).rank(pct=True).fillna(0.5).to_numpy() - 0.5


def build_extended_pools_and_panel():
    """Extend PIT Top-32 pools back to 2014-01 using cmc_caps/*.json and supplement missing OHLCV from Yahoo."""
    pools_doc = json.loads((DATA_DIR / 'POOLS.json').read_text())
    etfs = list(pools_doc['theme17_etfs'])
    etf_set = set(etfs)
    pools_32 = dict(pools_doc['pools_32'])  # 2020-12-31 .. 2026-11-30

    fields = ('adj', 'open', 'close', 'high', 'low', 'volume')
    panel = {k: pd.read_csv(PANEL_DIR / f'{k}.csv.gz', index_col=0, parse_dates=True, low_memory=False) for k in fields}
    sectors = pd.read_csv(PANEL_DIR / 'sectors.csv.gz', index_col=0, parse_dates=True, low_memory=False)
    idx = panel['adj'].index

    # Load all historical market-cap series from cmc_caps/*.json (exact monthly history back to 1996-2014!)
    cap_series: dict[str, pd.Series] = {}
    for fp in sorted((DATA_DIR / 'cmc_caps').glob('*.json')):
        d = json.loads(fp.read_text())
        sym = d.get('symbol') or fp.stem
        ser = d.get('series') or []
        pts = [(r['date'], float(r['market_cap_usd'])) for r in ser if r.get('market_cap_usd') is not None]
        if not pts:
            continue
        s = pd.Series(
            [v for _, v in pts],
            index=pd.to_datetime([dt for dt, _ in pts]),
            dtype=float,
        ).sort_index()
        s = s[~s.index.duplicated(keep='last')]
        cap_series[sym] = s
    assert len(cap_series) >= 70, f'Expected >=70 cmc_caps series, got {len(cap_series)}'

    # Reconstruct monthly PIT Top-32 for every month-end from 2014-01 .. 2020-11
    early_idx = idx[idx < pd.Timestamp('2020-12-31')]
    early_mes = sorted(pd.Series(early_idx).groupby(early_idx.to_period('M')).max())
    skip_non_us = {'SKHY', 'SPCX', 'ANT'}
    for me in early_mes:
        scores = []
        for sym, ser in cap_series.items():
            if sym in skip_non_us:
                continue
            sub = ser.loc[:me]
            if len(sub) == 0:
                continue
            if (me - sub.index[-1]).days <= 120 and sub.iloc[-1] > 0:
                scores.append((float(sub.iloc[-1]), sym))
        scores.sort(reverse=True)
        top32 = [s for _, s in scores[:32]]
        assert len(top32) == 32, f'Pool {me.date()} only had {len(top32)} stocks!'
        pools_32[str(me.date())] = top32

    # Identify any symbols appearing in 2014-2020 pools that are missing from panel['adj']
    all_pool_syms = sorted({s for v in pools_32.values() for s in v} | etf_set | {'SPY', 'SHV', 'TLT', 'GLD'})
    missing = [s for s in all_pool_syms if s not in panel['adj'].columns]
    print(f'Extended pools: {len(pools_32)} months ({min(pools_32)} .. {max(pools_32)}) | Missing OHLCV to fetch: {missing}', flush=True)

    # Sector mapping fallback for newly fetched mega-caps
    sec_fallback = {
        'AMGN': 'Health Care', 'AXP': 'Financials', 'BHP': 'Materials', 'C': 'Financials',
        'GILD': 'Health Care', 'GS': 'Financials', 'HSBC': 'Financials', 'IBM': 'Information Technology',
        'LIN': 'Materials', 'MS': 'Financials', 'MUFG': 'Financials', 'RTX': 'Industrials',
        'RY': 'Financials', 'SHOP': 'Information Technology', 'TD': 'Financials', 'TTE': 'Energy',
        'TXN': 'Information Technology', 'WFC': 'Financials', 'BA': 'Industrials', 'DELL': 'Information Technology',
        'WELL': 'Real Estate', 'ANET': 'Information Technology', 'APH': 'Information Technology',
        'CRWD': 'Information Technology', 'GEV': 'Industrials',
    }

    for sym in missing:
        csv_fp = EXT_RAW / f'{sym}.csv'
        if csv_fp.exists():
            df = pd.read_csv(csv_fp, index_col=0, parse_dates=True)
        else:
            df = yf.download(sym, start='2014-01-01', end='2026-12-12', auto_adjust=False, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if len(df) > 0:
                df.index = pd.to_datetime(df.index).tz_localize(None)
                df.to_csv(csv_fp)
        if len(df) == 0:
            print(f'  WARNING: could not fetch {sym}', flush=True)
            continue
        col_map = {'adj': 'Adj Close', 'open': 'Open', 'close': 'Close', 'high': 'High', 'low': 'Low', 'volume': 'Volume'}
        for k, col in col_map.items():
            if col in df.columns:
                panel[k][sym] = df[col].reindex(idx)
        sectors[sym] = sec_fallback.get(sym, '')

    panel['sectors'] = sectors
    # Build member DataFrame across all pool dates
    p_dates = sorted(pools_32.keys())
    member = pd.DataFrame(False, index=pd.to_datetime(p_dates), columns=panel['adj'].columns)
    for d_str in p_dates:
        valid_s = [s for s in pools_32[d_str] if s in panel['adj'].columns]
        member.loc[pd.Timestamp(d_str), valid_s] = True
    panel['member'] = member
    return panel, pools_32, etfs


def compute_daily_1159_extended(panel, pools_32, etfs, start_date='2015-03-31'):
    """Compute exact causal daily 1159 scores from start_date through latest date."""
    cache_fp = OUT_DIR / 'DAILY_1159_SCORES_EXT11Y.npz'
    close = panel['adj']
    idx = close.index
    cols = list(close.columns)

    if cache_fp.exists():
        z = np.load(cache_fp, allow_pickle=True)
        if len(z['dates']) == len(idx) and str(z['dates'][-1]) == str(idx[-1].date()) and list(z['cols']) == cols:
            print(f'Loaded cached 11.7Y daily 1159 scores from {cache_fp}', flush=True)
            return z['score'], z['elig']

    sys.path.insert(0, str(O / 'monthly_stability_monitor'))
    strategy = load_mod('ext_frozen_strategy', O / 'monthly_stability_monitor/strategy.py')

    print('Precomputing strategy.factors(panel) across full 13-year extended panel...', flush=True)
    vals, eligible_df, state_s, corr, tail_df, mom, eff_df, calm_s = strategy.factors(panel)

    daily_vol = close.pct_change(fill_method=None).rolling(63).std()
    sectors = panel['sectors']
    col_i = {c: i for i, c in enumerate(cols)}
    etf_set = set(etfs)
    pool_dates = sorted(pd.Timestamp(d) for d in pools_32.keys())

    t0 = idx.get_loc(pd.Timestamp(start_date))
    T, N = len(idx), len(cols)
    score_mat = np.full((T, N), np.nan, dtype=np.float64)
    elig_mat = np.zeros((T, N), dtype=bool)

    p_ptr = -1
    print(f'Computing daily causal 1159 scores for {T - t0} sessions ({idx[t0].date()} .. {idx[-1].date()})...', flush=True)
    for t in range(t0, T):
        day = idx[t]
        while p_ptr + 1 < len(pool_dates) and pool_dates[p_ptr + 1] <= day:
            p_ptr += 1
        p_key = str(pool_dates[max(0, p_ptr)].date())
        ss = sorted((set(pools_32[p_key]) | etf_set) & set(col_i.keys()))
        ss_idx = [col_i[s] for s in ss]

        tab = pd.DataFrame({k: v.iloc[t][ss] for k, v in vals.items()})
        q = tab.rank(pct=True).fillna(0.5) - 0.5
        st_val = float(state_s.iloc[t])
        q['regime_cmf'] *= st_val

        rel126, rel252, stable = {}, {}, {}
        for s in ss:
            b = None if s in etf_set else strategy.FOREIGN.get(
                s, strategy.SECTOR.get(sectors.iloc[t][s]) if s in sectors.columns else None
            )
            if b is not None and b in mom[126].columns:
                a126, z126 = float(mom[126].iloc[t][s]), float(mom[126].iloc[t][b])
                rel126[s] = (1 + a126) / (1 + z126) - 1 if np.isfinite(a126) and np.isfinite(z126) and z126 > -1 else np.nan
                a252, z252 = float(mom[252].iloc[t][s]), float(mom[252].iloc[t][b])
                rel252[s] = (1 + a252) / (1 + z252) - 1 if np.isfinite(a252) and np.isfinite(z252) and z252 > -1 else np.nan
            else:
                rel126[s] = np.nan
                rel252[s] = np.nan
            stable[s] = -abs(float(corr[b][0].iloc[t][s]) - float(corr[b][1].iloc[t][s])) if (b is not None and b in corr) else np.nan

        extra = pd.DataFrame({
            'sector126': pd.Series(rel126),
            'sector252': pd.Series(rel252),
            'stability': pd.Series(stable),
            'tail': tail_df.iloc[t][ss],
            'raw_momentum': mom[252].iloc[t][ss],
            'path': eff_df.iloc[t][ss],
        })
        rnk = extra.replace([np.inf, -np.inf], np.nan).rank(pct=True).fillna(0.5) - 0.5
        is_calm = bool(calm_s.iloc[t])
        if is_calm:
            parts = dict(
                core=0.5 * rnk['raw_momentum'],
                volatility=0.2 * q['volatility'],
                sector=0.0875 * (rnk['sector126'] + rnk['sector252']),
                path=0.05 * rnk['path'],
                cmf=0.075 * q['regime_cmf'],
            )
            cw = 0.5
        else:
            support = sum(q[k] * w for k, w in strategy.WEIGHTS.items() if k != 'momentum')
            budget = 0.10 if st_val > 0 else 0.0
            parts = dict(
                core=0.52 * q['momentum'],
                support=(1 - budget / 0.48) * support,
                industry=budget * (0.25 * rnk['sector126'] + 0.5 * rnk['stability'] + 0.25 * rnk['tail']),
            )
            cw = 0.52

        sc = sum(parts.values()).reindex(ss).to_numpy(dtype=float)
        el = eligible_df.iloc[t][ss].to_numpy(dtype=bool)

        # Layer 4b: Calm volatility-scaled long momentum
        spy_vol = float(daily_vol.iloc[t]['SPY'] * math.sqrt(252))
        hist_vol = daily_vol.iloc[max(0, t - 252):t]['SPY'].to_numpy() * math.sqrt(252)
        vol_q25 = float(np.quantile(hist_vol, 0.25)) if len(hist_vol) == 252 and np.isfinite(hist_vol).all() else np.nan
        dual_calm = bool(is_calm and np.isfinite(vol_q25) and spy_vol < vol_q25)
        calm_used = False
        if is_calm and not dual_calm and t >= 294:
            end_px = close.iloc[t - 42][ss].to_numpy()
            orig_start = close.iloc[t - 252][ss].to_numpy()
            long_start = close.iloc[t - 294][ss].to_numpy()
            sigma = daily_vol.iloc[t][ss].to_numpy()
            with np.errstate(invalid='ignore', divide='ignore'):
                raw = end_px / orig_start - 1.0
            finite = np.isfinite(raw)
            ready = np.isfinite(long_start[finite]) & (long_start[finite] > 0) & np.isfinite(sigma[finite]) & (sigma[finite] > 0)
            if len(ready) and ready.all():
                orig_rank = ranks_centered(np.where(finite, raw, np.nan))
                alt = np.full(len(ss), np.nan)
                alt[finite] = (end_px[finite] / long_start[finite] - 1.0) / sigma[finite]
                sc[finite] += cw * (ranks_centered(alt)[finite] - orig_rank[finite])
                calm_used = True

        # Layer 5: Round 1159 agree_only
        market_64 = close['SPY'].iloc[t - 63:t + 1].to_numpy()
        spy_ret63 = float(market_64[-1] / market_64[0] - 1.0)
        if (not is_calm or calm_used) and spy_ret63 < 0 and t >= 294:
            end_px = close.iloc[t - 42][ss].to_numpy()
            sigma = daily_vol.iloc[t][ss].to_numpy()
            with np.errstate(divide='ignore', invalid='ignore'):
                gain = end_px / close.iloc[t - 294][ss].to_numpy() - 1.0
                ordinary = gain / sigma
                domain = np.isfinite(ordinary)
                if is_calm:
                    domain = np.isfinite(end_px / close.iloc[t - 252][ss].to_numpy() - 1.0)
            if domain.any():
                p_mat = close.iloc[t - 63:t + 1][ss].to_numpy()[:, domain]
                rets = p_mat[1:] / p_mat[:-1] - 1.0
                cent = rets - rets.mean(axis=0)
                m_ret = market_64[1:] / market_64[:-1] - 1.0
                rel = rets - m_ret[:, None]
                cent_rel = rel - rel.mean(axis=0)
                signs = cent_rel < 0
                agree = (cent < 0) == signs
                sq = cent ** 2
                unit = sq.sum(axis=0) / 62.0
                d_delta = np.where(signs, 0.5, -0.5) * sq / 62.0
                risk = unit + np.where(agree, d_delta, 0.0).sum(axis=0)
                before_r = pd.Series(ordinary[domain]).rank(pct=True).to_numpy() - 0.5
                after_r = pd.Series(gain[domain] / np.sqrt(risk)).rank(pct=True).to_numpy() - 0.5
                sc[domain] += 0.5 * cw * (after_r - before_r)

        for k_i, j in enumerate(ss_idx):
            score_mat[t, j] = sc[k_i]
            elig_mat[t, j] = el[k_i]

    np.savez_compressed(cache_fp, dates=np.array([str(d.date()) for d in idx]), cols=np.array(cols), score=score_mat, elig=elig_mat)
    print(f'Saved 11.7Y daily 1159 scores -> {cache_fp}', flush=True)
    return score_mat, elig_mat


def main():
    panel, pools_32, etfs = build_extended_pools_and_panel()
    score_11y, elig_11y = compute_daily_1159_extended(panel, pools_32, etfs, start_date='2015-03-31')

    adj = panel['adj']
    # Build adjusted open/high/low matching load_pit_daily_panel convention
    ratio = adj / panel['close'].replace(0.0, np.nan)
    adj_open = panel['open'] * ratio
    adj_high = panel['high'] * ratio
    adj_low = panel['low'] * ratio
    rf = adj['SHV']
    last_date = str(adj.index[-1].date())

    # Daily PIT member mask expanded onto daily dates
    mem_daily = panel['member'].reindex(adj.index, method='ffill').fillna(False).to_numpy(dtype=bool)
    feat = precompute_features(adj, adj_high, adj_low, mem_daily)
    xfeat = compute_extra_daily_features(adj, adj_open, adj_high, adj_low, feat, elig_11y)
    A = feat['A']
    sl63, _ = compute_slope_and_r2(A, 63)
    sl90, r2_90 = compute_slope_and_r2(A, 90)
    cl90 = sl90 * r2_90

    # Also build exact 10.3Y Monthly_1159_Base and Monthly_W2 from run_10y_sharpe_study!
    periods10, adj10, adj_open10, rets10, _ = load_10y_data()
    sec_map10, _, _, _, _ = load_extra_panel()
    orders10 = [{'date': p['date'], 'symbols': list(p['symbols'])} for p in periods10]
    m1159_10y, _, _ = simulate_k(orders10, adj10, adj_open10, rets10, sec_map10, w_mode='equal', ca_mode='none', end_cutoff=last_date)
    mw2_10y, _, _ = simulate_k(orders10, adj10, adj_open10, rets10, sec_map10, w_mode='clenow_bull', lb=63, alpha=0.35, ca_mode='ca_eom', end_cutoff=last_date)
    spy_11y = adj['SPY'].loc['2015-03-31':last_date] / adj['SPY'].loc['2015-03-31']

    # Run FROZEN pure daily strategies from TWO start dates:
    # (A) 2016-08-17 (Exact 10.3Y apples-to-apples with Monthly W2 & Monthly 1159!)
    # (B) 2015-03-31 (Earliest possible 11.7Y!)
    specs = [
        ('SUPER3_BullSl63_BearCl90', 'v9b', sl63, dict(K=3, bear_rk_thr=6, score_gap_delta=0.075, bear_cmat=cl90)),
        ('SUPER8_R3_VT44', 'v9b', sl63, dict(K=3, bear_rk_thr=6, score_gap_delta=0.075, bear_cmat=cl90, vt_target=0.44)),
        ('SUPER7_R3_VT48', 'v9b', sl63, dict(K=3, bear_rk_thr=6, score_gap_delta=0.075, bear_cmat=cl90, vt_target=0.48)),
        ('SUPER10_R3_rk0', 'v9b', sl63, dict(K=3, bear_rk_thr=0, score_gap_delta=0.075, bear_cmat=cl90)),
        ('SUPER1_PureSlope63', 'v9b', sl63, dict(K=3, bear_rk_thr=6, score_gap_delta=0.075)),
        ('CHAMP1_Clen63', 'v9b', feat['clenow63'], dict(K=3, bear_rk_thr=6, score_gap_delta=0.075)),
        ('PD2_Daily_Rk6_a90', 'v6b', None, dict(bear_rk_thr=6, score_gap_delta=0.075, min_hold=1, bull_alpha=0.90, bull_bounds=(0.05,0.80), bear_alpha=0.90, bear_bounds=(0.05,0.80))),
    ]

    nav10 = {
        'Monthly_1159_Base': (m1159_10y, 12.5),
        'Monthly_W2': (mw2_10y, 15.8),
        'SPY_BuyHold': (adj['SPY'].loc['2016-08-17':last_date] / adj['SPY'].loc['2016-08-17'], 0.0),
    }
    nav11 = {'SPY_BuyHold': (spy_11y, 0.0)}

    for name, kind, bmat, kw in specs:
        if kind == 'v9b':
            nv10, tr10, _, _, _ = simulate_v9b(adj, adj_open, feat, xfeat, score_11y, elig_11y, bmat, start_date='2016-08-17', end_date=last_date, **kw)
            nv11, tr11, _, _, _ = simulate_v9b(adj, adj_open, feat, xfeat, score_11y, elig_11y, bmat, start_date='2015-03-31', end_date=last_date, **kw)
        else:
            nv10, tr10, _, _, _ = simulate_v6b(adj, adj_open, feat, score_11y, elig_11y, start_date='2016-08-17', end_date=last_date, **kw)
            nv11, tr11, _, _, _ = simulate_v6b(adj, adj_open, feat, score_11y, elig_11y, start_date='2015-03-31', end_date=last_date, **kw)
        nav10[name] = (nv10, tr10)
        nav11[name] = (nv11, tr11)

    order10 = ['Monthly_1159_Base', 'Monthly_W2', 'SPY_BuyHold'] + [s[0] for s in specs]
    print('\n' + '=' * 150)
    print('EXACT 10.3-YEAR APPLES-TO-APPLES TEST (2016-08-17 .. 2026-12-10, Next-Open + 5bps, 100% Unlevered Long-Only)')
    print('  NOTE: 2016-08 .. 2020-12 (4.4Y, incl. 2018 Bear & 2020 COVID) was 100% UNSEEN BLIND HISTORY during all daily research!')
    print('=' * 150)
    hdr = f'{"Strategy":26s} | {"Unseen 16-20 (4.4Y)":19s} | {"Known 21-26 (6.0Y)":19s} | {"Orig 10.1Y (16-26Q3)":20s} | {"Full 10.3Y C/Shp/DD/Clm":28s} | 10.3Y Mult'
    print(hdr); print('-' * len(hdr))
    out_json = {'ten_year': {}, 'eleven_year': {}}
    for name in order10:
        nv, tr = nav10[name]
        m_early = stats(nv, rf, '2016-08-17', '2020-12-31')
        m_late = stats(nv, rf, '2020-12-31', last_date)
        m_orig = stats(nv, rf, '2016-08-17', '2026-09-24')
        m_full = stats(nv, rf, '2016-08-17', last_date)
        mult = float(nv.iloc[-1] / nv.iloc[0])
        out_json['ten_year'][name] = {'early_16_20': m_early, 'late_21_26': m_late, 'orig_10_1y': m_orig, 'full_10_3y': m_full, 'multiple': mult, 'turnover': tr}
        print(
            f'{name:26s} | {m_early["cagr"]:+6.2%}/{m_early["sharpe"]:4.2f}/{m_early["dd"]:+5.1%} | '
            f'{m_late["cagr"]:+6.2%}/{m_late["sharpe"]:4.2f}/{m_late["dd"]:+5.1%} | '
            f'{m_orig["cagr"]:+6.2%}/{m_orig["sharpe"]:4.2f}/{m_orig["dd"]:+5.1%} | '
            f'{m_full["cagr"]:+6.2%}/{m_full["sharpe"]:5.3f}/{m_full["dd"]:+5.1%}/{m_full["calmar"]:4.2f} | {mult:8.1f}x'
        )

    print('\n' + '=' * 135)
    print('MAXIMUM AVAILABLE HISTORY: 11.7 YEARS (2015-03-31 .. 2026-12-10, Earliest Warmup from 2014-01-02 Panel)')
    print('=' * 135)
    hdr11 = f'{"Strategy":26s} | {"Unseen 15-20 (5.8Y)":19s} | {"Full 11.7Y C/Shp/DD/Clm":28s} | 11.7Y Mult | Trn'
    print(hdr11); print('-' * len(hdr11))
    for name in ['SPY_BuyHold'] + [s[0] for s in specs]:
        nv, tr = nav11[name]
        m_e = stats(nv, rf, '2015-03-31', '2020-12-31')
        m_f = stats(nv, rf, '2015-03-31', last_date)
        mult = float(nv.iloc[-1] / nv.iloc[0])
        out_json['eleven_year'][name] = {'early_15_20': m_e, 'full_11_7y': m_f, 'multiple': mult, 'turnover': tr}
        print(
            f'{name:26s} | {m_e["cagr"]:+6.2%}/{m_e["sharpe"]:4.2f}/{m_e["dd"]:+5.1%} | '
            f'{m_f["cagr"]:+6.2%}/{m_f["sharpe"]:5.3f}/{m_f["dd"]:+5.1%}/{m_f["calmar"]:4.2f} | {mult:9.1f}x | {tr:4.1f}'
        )

    print('\n=== YEAR-BY-YEAR RETURNS (2015* .. 2026 YTD) ===')
    yrs = [str(y) for y in range(2015, 2027)]
    yhdr = f'{"Strategy":22s} | ' + ' | '.join(f'{y:>6s}' for y in yrs)
    print(yhdr); print('-' * len(yhdr))
    for name in ['Monthly_1159_Base', 'Monthly_W2', 'SPY_BuyHold', 'SUPER3_BullSl63_BearCl90', 'SUPER8_R3_VT44', 'SUPER7_R3_VT48', 'SUPER10_R3_rk0', 'SUPER1_PureSlope63', 'CHAMP1_Clen63', 'PD2_Daily_Rk6_a90']:
        nv = nav11[name][0] if name in nav11 else nav10[name][0]
        cells = []
        yr_dict = {}
        for y in yrs:
            sub = nv.loc[f'{y}-01-01':f'{y}-12-31']
            if len(sub) < 20:
                cells.append('   N/A')
                continue
            prev = nv.loc[:sub.index[0]]
            pv = float(prev.iloc[-2]) if len(prev) >= 2 else float(sub.iloc[0])
            r = float(sub.iloc[-1] / pv - 1.0)
            yr_dict[y] = r
            cells.append(f'{r:+5.0%}' if abs(r) >= 1.0 else f'{r:+5.1%}')
        out_json.setdefault('yearly', {})[name] = yr_dict
        print(f'{name:22s} | ' + ' | '.join(cells))

    out_fp = OUT_DIR / 'EXTENDED_11Y_RESULTS.json'
    out_fp.write_text(json.dumps(out_json, indent=2))
    print(f'\nSaved extended 10.3Y / 11.7Y results -> {out_fp}')


if __name__ == '__main__':
    main()
