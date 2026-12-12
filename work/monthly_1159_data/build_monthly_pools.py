"""Build historical + current monthly US-listed Top 32 pools for monthly_relative_sign1159.

Sources:
- 2020-12-31 .. 2022-12-30 (25 months): repo archive outputs/monthly_middle_boundary_vintages1172/RESULTS.json
- 2023-01-31 .. 2026-08-31 (44 months): repo archive outputs/monthly_rank_coverage1167/RESULTS.json
- 2026-09-30 .. 2026-11-30 + current live date: CompaniesMarketCap top global pages + per-company
  historical marketcap charts (same parser as outputs/us_listed_top32_yahoo/collect_broad_caps.py),
  filtered to active US-exchange listed equities via yfinance metadata, and cross-checked on 2026-08-31
  against the repo archive.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf
from curl_cffi import requests as cffi_requests
from lxml import html

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'work/monthly_1159_data'
CAP_DIR = OUT / 'cmc_caps'
CAP_DIR.mkdir(parents=True, exist_ok=True)

US_EXCHANGES = {'NYQ', 'NMS', 'NGM', 'NCM', 'ASE', 'PCX', 'BTS', 'NYSE', 'NASDAQ', 'AMEX', 'NYSEARCA', 'BATS'}
ALIASES = {'GOOG': 'GOOGL', 'BRK.A': 'BRK-B', 'BRK.B': 'BRK-B', 'BRK-A': 'BRK-B', '000660.KS': 'SKHY'}
THEME17 = [
    'SPY', 'QQQ', 'IWM', 'TLT', 'GLD',
    'XLE', 'XLF', 'XLI', 'XLK', 'XLV', 'XLY',
    'SMH', 'SOXX', 'IGV', 'VGT', 'MTUM', 'ARKK',
]
SECTOR11 = ['XLB', 'XLC', 'XLE', 'XLF', 'XLI', 'XLK', 'XLP', 'XLRE', 'XLU', 'XLV', 'XLY']


def fetch_cmc_top_pages(pages: int = 2) -> list[dict]:
    rows = []
    seen = set()
    for page in range(1, pages + 1):
        url = 'https://companiesmarketcap.com/' if page == 1 else f'https://companiesmarketcap.com/page/{page}/'
        r = cffi_requests.get(url, impersonate='chrome', timeout=20)
        r.raise_for_status()
        doc = html.fromstring(r.content)
        for tr in doc.xpath('//tbody/tr'):
            cells = tr.xpath('./td')
            code_nodes = tr.xpath('.//*[contains(@class,"company-code")]')
            name_nodes = tr.xpath('.//*[contains(@class,"company-name")]')
            link_nodes = tr.xpath('.//div[@class="name-div"]/a/@href')
            if not code_nodes or len(cells) < 4 or not link_nodes:
                continue
            # company-code sometimes includes rank prefix span; take tail/last text node
            raw_code = code_nodes[0].xpath('.//text()')
            ticker = raw_code[-1].strip() if raw_code else code_nodes[0].text_content().strip()
            href = link_nodes[0]
            slug = href.strip('/').split('/')[0]
            if slug in seen:
                continue
            seen.add(slug)
            try:
                rank = int(cells[1].get('data-sort'))
                mcap = float(cells[3].get('data-sort'))
            except (TypeError, ValueError):
                continue
            rows.append({
                'global_rank': rank,
                'vendor_symbol': ticker,
                'canonical_symbol': ALIASES.get(ticker, ticker),
                'name': name_nodes[0].text_content().strip() if name_nodes else slug,
                'current_market_cap_usd': mcap,
                'slug': slug,
                'marketcap_url': f'https://companiesmarketcap.com/{slug}/marketcap/',
            })
        time.sleep(0.2)
    return rows


def check_us_listing(symbol: str) -> dict:
    # Quick rejection for foreign exchange suffixes
    if '.' in symbol and not symbol.endswith(('.A', '.B')):
        return {'symbol': symbol, 'us_listed': False, 'reason': 'non_us_suffix'}
    try:
        t = yf.Ticker(symbol)
        fi = t.fast_info
        exch = str(fi.get('exchange', '') or '')
        curr = str(fi.get('currency', '') or '')
        qtype = str(fi.get('quoteType', '') or '')
        last_price = fi.get('lastPrice')
        us_ok = (exch in US_EXCHANGES) and (curr == 'USD') and (last_price is not None and last_price > 0)
        return {
            'symbol': symbol,
            'us_listed': us_ok,
            'exchange': exch,
            'currency': curr,
            'quoteType': qtype,
            'lastPrice': float(last_price) if last_price else None,
        }
    except Exception as exc:
        return {'symbol': symbol, 'us_listed': False, 'reason': str(exc)[:120]}


def fetch_cmc_cap_history(item: dict) -> tuple[str, list[dict] | None, str | None]:
    sym = item['canonical_symbol']
    cache_file = CAP_DIR / f'{sym}.json'
    if cache_file.exists():
        data = json.loads(cache_file.read_text())
        return sym, data['series'], None
    try:
        r = cffi_requests.get(item['marketcap_url'], impersonate='chrome', timeout=20)
        r.raise_for_status()
        m = re.search(r'\bdata\s*=\s*(\[\{"d":.*?\]);', r.content.decode('utf-8', errors='ignore'), re.S)
        if not m:
            return sym, None, 'no_chart_data'
        raw = json.loads(m.group(1))
        series = []
        for row in raw:
            dt = pd.to_datetime(row['d'], unit='s', utc=True).strftime('%Y-%m-%d')
            cap = float(row['m']) * 100000.0
            if cap > 0:
                series.append({'date': dt, 'market_cap_usd': cap})
        # Deduplicate keeping last per date
        dedup = {}
        for row in series:
            dedup[row['date']] = row['market_cap_usd']
        cleaned = [{'date': d, 'market_cap_usd': dedup[d]} for d in sorted(dedup)]
        cache_file.write_text(json.dumps({
            'symbol': sym,
            'vendor_symbol': item['vendor_symbol'],
            'name': item['name'],
            'url': item['marketcap_url'],
            'retrieved_utc': datetime.now(timezone.utc).isoformat(),
            'series': cleaned,
        }, indent=2) + '\n')
        return sym, cleaned, None
    except Exception as exc:
        return sym, None, str(exc)[:180]


def cap_on_or_before(series: list[dict], target_date: str, max_stale_days: int = 10) -> float | None:
    target_ts = pd.Timestamp(target_date)
    best = None
    best_date = None
    for row in series:
        if row['date'] <= target_date:
            best = row['market_cap_usd']
            best_date = row['date']
        else:
            break
    if best is None:
        return None
    if (target_ts - pd.Timestamp(best_date)).days > max_stale_days:
        return None
    return best


def main():
    # 1. Load archived historical pools (2020-12-31 .. 2026-08-31)
    r1172 = json.loads((ROOT / 'outputs/monthly_middle_boundary_vintages1172/RESULTS.json').read_text())
    r1167 = json.loads((ROOT / 'outputs/monthly_rank_coverage1167/RESULTS.json').read_text())

    pools_32: dict[str, list[str]] = {}
    pool_sources: dict[str, str] = {}
    for d, v in sorted(r1172['dates'].items()):
        pools_32[d] = list(v['covered_archived_top35'][:32])
        pool_sources[d] = 'repo_archive_1172'
    for d, v in sorted(r1167['dates'].items()):
        pools_32[d] = [row['symbol'] for row in v['observed_rank_rows'][:32]]
        pool_sources[d] = 'repo_archive_1167'

    print(f'Loaded {len(pools_32)} archived monthly pools ({min(pools_32)} .. {max(pools_32)})', flush=True)

    # 2. Fetch current global Top 200 from CompaniesMarketCap
    cmc_rows = fetch_cmc_top_pages(pages=2)
    print(f'Fetched {len(cmc_rows)} global rows from CompaniesMarketCap', flush=True)

    # Verify US listing via yfinance (parallel)
    # Deduplicate by canonical_symbol keeping highest market cap
    by_sym: dict[str, dict] = {}
    for row in cmc_rows:
        sym = row['canonical_symbol']
        if sym not in by_sym or row['current_market_cap_usd'] > by_sym[sym]['current_market_cap_usd']:
            by_sym[sym] = row

    listing_info = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(check_us_listing, sym): sym for sym in by_sym}
        for fut in as_completed(futs):
            res = fut.result()
            listing_info[res['symbol']] = res

    us_candidates = [by_sym[s] for s in by_sym if listing_info[s]['us_listed']]
    us_candidates.sort(key=lambda x: -x['current_market_cap_usd'])
    print(f'Verified {len(us_candidates)} US-listed issuers in CMC top 200', flush=True)

    # Take top 80 US-listed candidates (+ any in 2026-08-31 archived top 35) to fetch cap history
    aug_syms = set(row['symbol'] for row in r1167['dates']['2026-08-31']['observed_rank_rows'][:40])
    to_fetch = {c['canonical_symbol']: c for c in us_candidates[:80]}
    for sym in aug_syms:
        if sym in by_sym and sym not in to_fetch:
            to_fetch[sym] = by_sym[sym]

    cap_histories: dict[str, list[dict]] = {}
    failures = {}
    for i, (sym, item) in enumerate(to_fetch.items(), 1):
        s, series, err = fetch_cmc_cap_history(item)
        if series:
            cap_histories[s] = series
        else:
            failures[s] = err
        if i % 20 == 0:
            print(f'  cap histories fetched: {i}/{len(to_fetch)} (ok={len(cap_histories)}, fail={len(failures)})', flush=True)
        time.sleep(0.12)

    print(f'Cap histories complete: ok={len(cap_histories)}, fail={len(failures)}', flush=True)
    if failures:
        print('  Failures:', failures, flush=True)

    # 3. Cross-check 2026-08-31 reconstruction vs repo archive 1167
    check_date = '2026-08-31'
    aug_ranked = []
    for sym, series in cap_histories.items():
        val = cap_on_or_before(series, check_date)
        if val is not None:
            aug_ranked.append((val, sym))
    aug_ranked.sort(reverse=True)
    recon_aug32 = [s for _, s in aug_ranked[:32]]
    arch_aug32 = pools_32[check_date]
    overlap = len(set(recon_aug32) & set(arch_aug32))
    print(f'Cross-check 2026-08-31 vs archive 1167: {overlap}/32 exact members match', flush=True)
    if overlap < 32:
        print('  In archive only:', sorted(set(arch_aug32) - set(recon_aug32)))
        print('  In recon only:', sorted(set(recon_aug32) - set(arch_aug32)))

    # 4. Build recent month-end Top 32 pools (2026-09-30 .. latest completed month-end) + live session
    import exchange_calendars as xcals
    import pandas as pd

    xnys = xcals.get_calendar('XNYS')
    now_utc = pd.Timestamp.now(tz='UTC')
    sched = xnys.schedule.loc['2026-09-01':(now_utc + pd.Timedelta(days=2)).strftime('%Y-%m-%d')]
    completed = sched[sched['close'] <= now_utc - pd.Timedelta(minutes=15)]
    live_date = str(completed.index[-1].date())
    # Include all completed month-ends from 2026-09-30 onward
    month_ends_post = []
    for ym, grp in completed.groupby(completed.index.to_period('M')):
        last_d = str(grp.index[-1].date())
        # Only count as completed month-end if it's the actual last NYSE session of that month
        full_m = xnys.schedule.loc[ym.start_time.strftime('%Y-%m-%d'):ym.end_time.strftime('%Y-%m-%d')]
        if last_d == str(full_m.index[-1].date()):
            month_ends_post.append(last_d)
    recent_dates = list(dict.fromkeys(month_ends_post + [live_date]))
    recent_details = {}
    for d in recent_dates:
        ranked = []
        for sym, series in cap_histories.items():
            val = cap_on_or_before(series, d)
            if val is not None:
                ranked.append({'symbol': sym, 'market_cap_usd': val, 'exchange': listing_info[sym].get('exchange')})
        ranked.sort(key=lambda x: -x['market_cap_usd'])
        top32 = [r['symbol'] for r in ranked[:32]]
        boundary = ranked[32:40]
        if d in month_ends_post:
            pools_32[d] = top32
            pool_sources[d] = 'cmc_historical_cap_chart_us_filtered'
        recent_details[d] = {
            'top32': ranked[:32],
            'boundary33_40': boundary,
            'candidate_count': len(ranked),
        }
        print(f'Built {d} Top32 (n={len(ranked)}): {top32[:8]} ... #32={top32[31]} #33={boundary[0]["symbol"] if boundary else None}', flush=True)

    all_stocks = sorted(set(s for ss in pools_32.values() for s in ss) | set(r['symbol'] for r in recent_details[live_date]['top32']))
    all_etfs = sorted(set(THEME17) | set(SECTOR11))

    payload = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'as_of': live_date,
        'month_count': len(pools_32),
        'first_month': min(pools_32),
        'last_month': max(pools_32),
        'theme17_etfs': THEME17,
        'sector11_etfs': SECTOR11,
        'all_unique_stocks': all_stocks,
        'all_unique_etfs': all_etfs,
        'pools_32': pools_32,
        'pool_sources': pool_sources,
        'recent_details': recent_details,
        'aug2026_crosscheck': {
            'overlap': overlap,
            'archive_only': sorted(set(arch_aug32) - set(recon_aug32)),
            'recon_only': sorted(set(recon_aug32) - set(arch_aug32)),
        },
        'listing_info': {s: listing_info[s] for s in to_fetch},
        'cmc_failures': failures,
    }
    out_file = OUT / 'POOLS.json'
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    print(f'Saved {out_file} ({len(all_stocks)} unique stocks + {len(all_etfs)} ETFs across {len(pools_32)} months)', flush=True)


if __name__ == '__main__':
    main()
