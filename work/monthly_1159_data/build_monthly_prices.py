"""Download and assemble complete daily OHLCV + Adj Close + sector panel for monthly_relative_sign1159.

Reads work/monthly_1159_data/POOLS.json, downloads 2014-01-01 through latest completed NYSE session
from Yahoo Finance (yfinance, auto_adjust=False, actions=True), verifies data integrity, and saves
both per-symbol gzipped CSVs with SHA-256 manifest and aligned panel matrices under
work/monthly_1159_data/panel/.
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'work/monthly_1159_data'
RAW_DIR = OUT / 'raw_prices'
PANEL_DIR = OUT / 'panel'
RAW_DIR.mkdir(parents=True, exist_ok=True)
PANEL_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = '2014-01-01'
END_DATE = (datetime.now(timezone.utc) + timedelta(days=2)).strftime('%Y-%m-%d')

# Known sector fallbacks from frozen repo configs
FOREIGN_BENCH = {
    'ASML': 'Technology', 'ARM': 'Technology', 'TSM': 'Technology',
    'BABA': 'Consumer Cyclical', 'NVO': 'Healthcare', 'SAP': 'Technology',
    'TM': 'Consumer Cyclical', 'SHEL': 'Energy', 'SKHY': 'Technology',
    'BHP': 'Basic Materials', 'HSBC': 'Financial Services',
    'SMFG': 'Financial Services', 'NVS': 'Healthcare', 'SNDK': 'Technology',
    'PDD': 'Consumer Cyclical', 'AZN': 'Healthcare', 'SNY': 'Healthcare',
    'UL': 'Consumer Defensive', 'BUD': 'Consumer Defensive',
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch_symbol(symbol: str, cutoff: pd.Timestamp) -> tuple[str, pd.DataFrame | None, str | None]:
    cache = RAW_DIR / f'{symbol}.csv.gz'
    if cache.exists():
        try:
            df = pd.read_csv(cache, index_col=0, parse_dates=True)
            if not df.empty and df.index[-1] >= cutoff:
                return symbol, df, None
        except Exception:
            pass
    err = None
    for attempt in range(3):
        try:
            h = yf.Ticker(symbol).history(
                start=START_DATE,
                end=END_DATE,
                interval='1d',
                auto_adjust=False,
                actions=True,
                timeout=30,
                raise_errors=True,
            )
            if h.empty:
                raise ValueError('Empty history')
            h.index = pd.to_datetime(h.index).tz_convert('America/New_York').tz_localize(None).normalize()
            h = h.loc[:cutoff]
            if h.index.duplicated().any():
                h = h[~h.index.duplicated(keep='last')]
            for field in ['Dividends', 'Stock Splits']:
                if field not in h:
                    h[field] = 0.0
            h.to_csv(cache, compression='gzip')
            return symbol, h, None
        except Exception as exc:
            err = str(exc)
            time.sleep(0.5 * (attempt + 1))
    return symbol, None, err


def fetch_sector(symbol: str, known: dict[str, str]) -> tuple[str, str | None]:
    if symbol in known:
        return symbol, known[symbol]
    if symbol in FOREIGN_BENCH:
        return symbol, FOREIGN_BENCH[symbol]
    try:
        info = yf.Ticker(symbol).info or {}
        sec = info.get('sector')
        if sec:
            return symbol, str(sec)
    except Exception:
        pass
    return symbol, None


def latest_completed_us_session() -> pd.Timestamp:
    from zoneinfo import ZoneInfo
    now_ny = datetime.now(ZoneInfo('America/New_York'))
    h = yf.Ticker('SPY').history(period='10d', interval='1d', auto_adjust=False)
    if h.empty:
        return pd.Timestamp(now_ny.date())
    ix = pd.to_datetime(h.index).tz_convert('America/New_York').tz_localize(None).normalize()
    today_ts = pd.Timestamp(now_ny.date())
    # Exclude today's intraday bar if US market hasn't closed yet (< 16:15 ET)
    if now_ny.hour < 16 or (now_ny.hour == 16 and now_ny.minute < 15):
        ix = ix[ix < today_ts]
    return pd.Timestamp(ix[-1])


def main():
    pools_doc = json.loads((OUT / 'POOLS.json').read_text())
    cutoff = max(pd.Timestamp(pools_doc['as_of']), latest_completed_us_session())
    stocks = list(pools_doc['all_unique_stocks'])
    etfs = list(dict.fromkeys(list(pools_doc['all_unique_etfs']) + ['SHV']))
    symbols = list(dict.fromkeys(stocks + etfs))

    # Load known sectors from daily_stock_monitor/config.json
    daily_cfg = json.loads((ROOT / 'outputs/daily_stock_monitor/config.json').read_text())
    known_sectors = dict(daily_cfg.get('sectors', {}))

    print(f'Downloading daily OHLCV ({START_DATE} .. {cutoff.date()}) for {len(symbols)} symbols ({len(stocks)} stocks + {len(etfs)} ETFs)...', flush=True)
    frames: dict[str, pd.DataFrame] = {}
    failures: dict[str, str] = {}
    hashes: dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_symbol, s, cutoff): s for s in symbols}
        for i, fut in enumerate(as_completed(futs), 1):
            sym, df, err = fut.result()
            if df is not None:
                frames[sym] = df
                hashes[sym] = sha256_bytes((RAW_DIR / f'{sym}.csv.gz').read_bytes())
            else:
                failures[sym] = err or 'unknown'
            if i % 20 == 0 or i == len(symbols):
                print(f'  downloaded {i}/{len(symbols)} (ok={len(frames)}, fail={len(failures)})', flush=True)

    if 'SPY' not in frames:
        raise RuntimeError('SPY download failed; cannot build trading calendar axis')

    ix = frames['SPY'].index
    print(f'Master trading calendar axis from SPY: {ix[0].date()} .. {ix[-1].date()} ({len(ix)} sessions)', flush=True)

    # Fetch sectors for all stocks
    sectors_map: dict[str, str] = {}
    missing_sectors = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_sector, s, known_sectors): s for s in stocks}
        for fut in as_completed(futs):
            sym, sec = fut.result()
            if sec:
                sectors_map[sym] = sec
            else:
                missing_sectors.append(sym)
    for e in etfs:
        sectors_map[e] = 'ETF'

    print(f'Sectors resolved: {len(sectors_map)} (missing={missing_sectors})', flush=True)

    # Assemble aligned matrices
    available = sorted(frames.keys())
    field_map = {
        'adj': 'Adj Close',
        'open': 'Open',
        'close': 'Close',
        'high': 'High',
        'low': 'Low',
        'volume': 'Volume',
    }
    panel_hashes = {}
    for name, col in field_map.items():
        mat = pd.DataFrame({s: frames[s][col].reindex(ix) for s in available}, index=ix)
        path = PANEL_DIR / f'{name}.csv.gz'
        mat.to_csv(path, compression='gzip')
        panel_hashes[name] = sha256_bytes(path.read_bytes())

    # Sectors JSON & aligned DataFrame (matching monthly_stability_monitor schema)
    (PANEL_DIR / 'sectors.json').write_text(json.dumps(sectors_map, sort_keys=True, indent=2) + '\n')
    sec_df = pd.DataFrame({s: sectors_map.get(s) for s in available}, index=ix)
    sec_path = PANEL_DIR / 'sectors.csv.gz'
    sec_df.to_csv(sec_path, compression='gzip')
    panel_hashes['sectors'] = sha256_bytes(sec_path.read_bytes())

    # Membership matrix for all monthend dates in POOLS.json
    pools_32 = pools_doc['pools_32']
    member_dates = pd.to_datetime(sorted(pools_32.keys()))
    member = pd.DataFrame(False, index=member_dates, columns=available)
    for d, ss in pools_32.items():
        valid_ss = [s for s in ss if s in member.columns]
        member.loc[pd.Timestamp(d), valid_ss] = True
    mem_path = PANEL_DIR / 'member.csv.gz'
    member.to_csv(mem_path, compression='gzip')
    panel_hashes['member'] = sha256_bytes(mem_path.read_bytes())

    # Coverage summary
    coverage = {}
    for s in available:
        f = frames[s]
        coverage[s] = {
            'first_date': str(f.index[0].date()),
            'last_date': str(f.index[-1].date()),
            'rows': int(len(f)),
            'has_cutoff': bool(cutoff in f.index and np.isfinite(f.at[cutoff, 'Adj Close']) and f.at[cutoff, 'Adj Close'] > 0),
            'sector': sectors_map.get(s),
        }

    manifest = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'start_date': str(ix[0].date()),
        'as_of': str(ix[-1].date()),
        'sessions': int(len(ix)),
        'symbol_count': len(available),
        'stock_count': len([s for s in stocks if s in frames]),
        'etf_count': len([e for e in etfs if e in frames]),
        'failures': failures,
        'missing_sectors': missing_sectors,
        'panel_hashes': panel_hashes,
        'raw_hashes': hashes,
        'coverage': coverage,
    }
    (OUT / 'PRICE_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n')
    stale = [s for s, c in coverage.items() if not c['has_cutoff']]
    print(f'Saved aligned panel to {PANEL_DIR}; symbols={len(available)}, failures={len(failures)}, stale_at_cutoff={stale}', flush=True)


if __name__ == '__main__':
    main()
