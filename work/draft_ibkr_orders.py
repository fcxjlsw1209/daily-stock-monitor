"""IBKR MOO (Market-On-Open) Draft Order Generator — BasketTrader CSV + Optional Local TWS Draft-Only Staging.

Reads latest live strategy signals from our trackers (SUPER3, SUPER8_VT44, W2, QLD_QQQ_3Tier, ETF_LTCG_Lock)
and generates:
  1. Official IBKR TWS BasketTrader `.csv` (OrderType=MKT, TimeInForce=OPG -> US Primary Open Auction MOO)
  2. Human-readable Draft Order Summary `.md` with exact share counts, cash buffer, and pre-flight checks
  3. Optional `--stage-tws` mode (when run locally on your own computer with TWS/IB Gateway) using `ib_async`
     with HARD-CODED `order.transmit = False` (Draft-Only — NEVER auto-transmits!).

Usage:
  # Default: $100,000 pool, highest-return SUPER3, MOO orders -> BasketTrader CSV
  .venv/bin/python work/draft_ibkr_orders.py

  # Custom capital / strategy / buffer
  .venv/bin/python work/draft_ibkr_orders.py --strategy SUPER3 --capital 100000 --cash-buffer 0.015

  # After your Monday open fills, record your actual filled positions so future runs compute exact deltas:
  .venv/bin/python work/draft_ibkr_orders.py --record-fill XOM:645 --cash 1611.70

  # Local machine ONLY (connects to TWS Paper port 7497 by default, strictly transmit=False):
  .venv/bin/python work/draft_ibkr_orders.py --stage-tws --port 7497
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DRAFTS_DIR = ROOT / 'work/ibkr_drafts'
DRAFTS_DIR.mkdir(parents=True, exist_ok=True)
STATE_FILE = DRAFTS_DIR / 'account_state.json'


def next_us_business_day(as_of_str: str) -> str:
    try:
        import exchange_calendars as xcals
        import pandas as pd
        xnys = xcals.get_calendar('XNYS')
        return str(xnys.next_session(pd.Timestamp(as_of_str)).date())
    except Exception:
        d = date.fromisoformat(as_of_str) + timedelta(days=1)
        while d.weekday() >= 5:  # Sat/Sun -> Mon
            d += timedelta(days=1)
        return d.isoformat()


def load_latest_close_prices() -> dict[str, float]:
    """Load latest unadjusted Close prices from live JSONs and panel/close.csv.gz."""
    prices: dict[str, float] = {}
    # 1. Price panel (unadjusted close — actual trading price per share!)
    close_gz = ROOT / 'work/monthly_1159_data/panel/close.csv.gz'
    if close_gz.exists():
        import pandas as pd
        df = pd.read_csv(close_gz, index_col=0, parse_dates=True)
        last_row = df.iloc[-1].dropna()
        for sym, px in last_row.items():
            if float(px) > 0:
                prices[str(sym)] = float(px)

    # 2. ETF tracker live JSON (includes QLD, IGV, etc.)
    etf_json = ROOT / 'work/daily_w2_research/ETF_TAX_STRATEGIES_LIVE.json'
    if etf_json.exists():
        d = json.loads(etf_json.read_text())
        for row in d['etf_ltcg_lock']['live']['leaderboard']:
            prices.setdefault(row['symbol'], float(row['close']))
        ql = d['qld_qqq_3tier']['live']
        prices.setdefault('QQQ', float(ql['qqq_close']))

    # 3. SUPER_DAILY_LIVE.json fallback
    sup_json = ROOT / 'work/daily_w2_research/SUPER_DAILY_LIVE.json'
    if sup_json.exists():
        d = json.loads(sup_json.read_text())
        for st in d['strategies'].values():
            for h in st['live']['holdings']:
                prices.setdefault(h['symbol'], float(h['current_close_adj']))
            for w in st['live'].get('watchlist', []):
                prices.setdefault(w['symbol'], float(w['close']))

    # 4. If QLD/SHV missing from panel, load from etf_tracker_live_panel.pkl
    etf_pkl = ROOT / 'work/daily_w2_research/etf_tracker_live_panel.pkl'
    if etf_pkl.exists():
        import pickle
        p = pickle.loads(etf_pkl.read_bytes())
        last_etf = p['adj'].iloc[-1].dropna()
        for sym, px in last_etf.items():
            prices.setdefault(str(sym), float(px))

    # 5. Macro/non-momentum ETF OHLC cache (includes IEF, TIP, DBC, HYG, etc.)
    nonmom_pkl = ROOT / 'work/daily_w2_research/us_etf_nonmom_ohlc.pkl'
    if nonmom_pkl.exists():
        import pickle
        d_nm = pickle.loads(nonmom_pkl.read_bytes())
        last_nm = d_nm['Close'].iloc[-1].dropna()
        for sym, px in last_nm.items():
            if not str(sym).startswith('^') and float(px) > 0:
                prices.setdefault(str(sym), float(px))

    # 6. V2 extra ETF cache (includes UUP, DBA unadjusted Close for IBKR share sizing)
    v2_extra_pkl = ROOT / 'work/daily_w2_research/b1_v2_extra_etf.pkl'
    if v2_extra_pkl.exists():
        import pickle
        d_v2 = pickle.loads(v2_extra_pkl.read_bytes())
        raw_df = d_v2.get('RawClose') if isinstance(d_v2, dict) else None
        if raw_df is not None:
            last_v2 = raw_df.iloc[-1].dropna()
            for sym, px in last_v2.items():
                if not str(sym).startswith('^') and float(px) > 0:
                    prices.setdefault(str(sym), float(px))

    return prices


def load_strategy_target(strategy: str) -> tuple[str, dict[str, float], str]:
    """Return (as_of_date, target_weights_dict, description)."""
    b1_json = ROOT / 'work/daily_w2_research/SUPER_B1_EWMA_LIVE.json'
    etf_json = ROOT / 'work/daily_w2_research/ETF_TAX_STRATEGIES_LIVE.json'
    w2_json = ROOT / 'work/monthly_1159_optimization/W2_DASHBOARD_DATA.json'

    if strategy in ('SUPER8_B1_EWMA', 'SUPER3_B1_EWMA', 'SUPER8_B1_V2', 'COMBO_A_AW'):
        d = json.loads(b1_json.read_text())
        st = d['strategies'][strategy]
        lv = st['live']
        tw = {k: float(v) for k, v in lv['next_open_order']['target_weights'].items() if float(v) > 1e-4}
        return d['as_of'], tw, f"{strategy} [{lv['regime']}] ({st['label']})"

    if strategy == 'W2':
        d = json.loads(w2_json.read_text())
        w2l = d['w2_live']
        im = w2l['intramonth']
        tw = {p['symbol']: float(p['target_weight']) for p in w2l['positions']}
        if im.get('hedged') and im.get('hedge_event'):
            sa = im['hedge_event']['safe_asset']
            tw = {k: v * 0.5 for k, v in tw.items()}
            tw[sa] = tw.get(sa, 0.0) + 0.5
        elif im.get('pending_next_open_hedge'):
            sa = im['pending_next_open_hedge']
            tw = {k: v * 0.5 for k, v in tw.items()}
            tw[sa] = tw.get(sa, 0.0) + 0.5
        return w2l['as_of'], tw, 'Monthly_W2 (Clenow63 + CA_eom)'

    if strategy == 'ETF_LTCG_Lock':
        d = json.loads(etf_json.read_text())
        ll = d['etf_ltcg_lock']['live']
        tw = {ll['held_symbol']: 1.0}
        return d['as_of'], tw, 'ETF_LTCG_Lock (Taxable / TFSA 7-ETF 366d Lock)'

    raise ValueError(f'Unknown strategy: {strategy}')


def load_or_init_state(capital_override: float | None) -> dict:
    if STATE_FILE.exists():
        st = json.loads(STATE_FILE.read_text())
        if capital_override is not None and not st.get('positions'):
            st['cash'] = float(capital_override)
        return st
    st = {
        'updated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
        'account_label': 'IBKR_100K_POOL',
        'cash': float(capital_override if capital_override is not None else 100000.0),
        'positions': {},  # {symbol: int shares}
    }
    STATE_FILE.write_text(json.dumps(st, indent=2))
    return st


def compute_moo_draft_orders(
    target_weights: dict[str, float],
    prices: dict[str, float],
    current_positions: dict[str, int],
    current_cash: float,
    cash_buffer: float = 0.015,
    min_trade_usd: float = 500.0,
) -> dict:
    """Compute exact SELL-first / BUY-second whole-share MOO draft orders with cash buffer."""
    # 1. Mark-to-market total equity at latest close
    pos_vals = {}
    for sym, sh in current_positions.items():
        if sh == 0:
            continue
        if sym not in prices:
            raise KeyError(f'Missing latest close price for held symbol {sym}')
        pos_vals[sym] = sh * prices[sym]
    total_equity = current_cash + sum(pos_vals.values())
    deployable_equity = total_equity * (1.0 - cash_buffer)

    # 2. Target integer shares (floor so we never exceed deployable cash)
    all_syms = sorted(set(current_positions.keys()) | set(target_weights.keys()))
    target_shares: dict[str, int] = {}
    for sym in all_syms:
        w = target_weights.get(sym, 0.0)
        if w <= 1e-6:
            target_shares[sym] = 0
        else:
            if sym not in prices or prices[sym] <= 0:
                raise KeyError(f'Missing valid close price for target symbol {sym}')
            target_shares[sym] = int(math.floor((deployable_equity * w) / prices[sym]))

    # 3. Compute deltas (SELLs first, then BUYs)
    sells = []
    buys = []
    for sym in all_syms:
        cur_sh = int(current_positions.get(sym, 0))
        tgt_sh = int(target_shares.get(sym, 0))
        diff = tgt_sh - cur_sh
        if diff == 0:
            continue
        px = prices[sym]
        est_usd = abs(diff) * px
        # Always execute full exits even if small; skip tiny trim/add below min_trade_usd
        if tgt_sh != 0 and est_usd < min_trade_usd:
            continue
        row = {
            'action': 'BUY' if diff > 0 else 'SELL',
            'quantity': abs(diff),
            'symbol': sym,
            'ref_close': round(px, 2),
            'est_notional': round(est_usd, 2),
            'cur_shares': cur_sh,
            'target_shares': tgt_sh,
            'target_weight': round(target_weights.get(sym, 0.0), 4),
        }
        if diff < 0:
            sells.append(row)
        else:
            buys.append(row)

    orders = sells + buys
    est_post_invested = sum(target_shares[s] * prices[s] for s in all_syms if target_shares[s] > 0)
    est_post_cash = total_equity - est_post_invested
    return {
        'total_equity': round(total_equity, 2),
        'cash_buffer_pct': cash_buffer,
        'deployable_equity': round(deployable_equity, 2),
        'est_post_invested': round(est_post_invested, 2),
        'est_post_cash': round(est_post_cash, 2),
        'orders': orders,
        'target_shares': {k: v for k, v in target_shares.items() if v > 0},
    }


def write_ibkr_basket_csv(orders: list[dict], strategy: str, exec_date: str, csv_path: Path) -> None:
    """Write official IBKR TWS BasketTrader `.csv` using MKT + OPG (Market-On-Open)."""
    headers = [
        'Action', 'Quantity', 'Symbol', 'SecType', 'Exchange',
        'Currency', 'TimeInForce', 'OrderType', 'LmtPrice', 'BasketTag', 'OrderRef',
    ]
    tag = f'{strategy}_{exec_date}'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(headers)
        for o in orders:
            w.writerow([
                o['action'],
                o['quantity'],
                o['symbol'],
                'STK',
                'SMART',
                'USD',
                'OPG',        # Official IBKR TimeInForce for Opening Auction (MOO)
                'MKT',        # Market-On-Open = OrderType MKT + TimeInForce OPG
                '',           # Blank LmtPrice for MKT
                tag,
                f'{strategy}_MOO',
            ])


def stage_orders_to_local_tws(orders: list[dict], strategy: str, host: str, port: int, client_id: int, account: str | None) -> None:
    """Optional local-only IBKR TWS draft staging via ib_async / ib_insync.
    HARD-CODED `order.transmit = False` — orders appear as untransmitted drafts in TWS for manual review!
    """
    try:
        from ib_async import IB, Stock, Order  # type: ignore
    except ImportError:
        try:
            from ib_insync import IB, Stock, Order  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                'Neither `ib_async` nor `ib_insync` is installed. Run `pip install ib_async` on your local machine.'
            ) from exc

    ib = IB()
    print(f'[TWS] Connecting to {host}:{port} (clientId={client_id})...', flush=True)
    ib.connect(host, port, clientId=client_id, timeout=10)
    try:
        for o in orders:
            contract = Stock(o['symbol'], 'SMART', 'USD')
            ib.qualifyContracts(contract)
            ib_order = Order(
                action=o['action'],
                totalQuantity=o['quantity'],
                orderType='MKT',
                tif='OPG',             # Market-On-Open
                transmit=False,        # HARD-CODED SAFETY LOCK: NEVER AUTO-TRANSMIT!
                orderRef=f'{strategy}_MOO_DRAFT',
            )
            if account:
                ib_order.account = account
            trade = ib.placeOrder(contract, ib_order)
            print(f"  [DRAFT STAGED] {o['action']} {o['quantity']} {o['symbol']} MKT OPG (transmit=False, orderId={trade.order.orderId})")
        ib.sleep(1.0)
    finally:
        ib.disconnect()


def main():
    ap = argparse.ArgumentParser(description='Generate IBKR MOO Draft Orders (BasketTrader CSV + optional TWS transmit=False).')
    ap.add_argument('--strategy', default='SUPER8_B1_EWMA',
                    choices=['SUPER8_B1_EWMA', 'SUPER3_B1_EWMA', 'SUPER8_B1_V2', 'COMBO_A_AW', 'ETF_LTCG_Lock', 'W2'])
    ap.add_argument('--capital', type=float, default=None, help='Total pool capital in USD (used if no positions recorded yet; default $100,000)')
    ap.add_argument('--cash-buffer', type=float, default=0.015, help='Cash reserve fraction for MOO open-auction gap protection (default 1.5%%)')
    ap.add_argument('--min-trade-usd', type=float, default=500.0, help='Skip tiny rebalance trades below this USD notional')
    ap.add_argument('--record-fill', nargs='*', help='Update local account_state.json positions, e.g. --record-fill XOM:645 --cash 1611.70')
    ap.add_argument('--cash', type=float, default=None, help='Update cash balance in account_state.json (with --record-fill)')
    ap.add_argument('--reset-cash', type=float, default=None, help='Reset account_state.json to 100%% cash (e.g. --reset-cash 100000)')
    # Optional local TWS draft staging (strictly transmit=False)
    ap.add_argument('--stage-tws', action='store_true', help='Stage drafts to local IBKR TWS/Gateway with transmit=False')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=7497, help='7497=TWS Paper (default), 7496=TWS Live, 4002=Gateway Paper')
    ap.add_argument('--client-id', type=int, default=17)
    ap.add_argument('--account', default=None, help='Optional IBKR account ID (e.g. U1234567) for multi-account logins')
    args = ap.parse_args()

    if args.reset_cash is not None:
        st = {
            'updated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
            'account_label': f'IBKR_{int(args.reset_cash/1000)}K_POOL',
            'cash': float(args.reset_cash),
            'positions': {},
        }
        STATE_FILE.write_text(json.dumps(st, indent=2))
        print(f'Reset {STATE_FILE} -> ${args.reset_cash:,.2f} cash, 0 positions.')

    if args.record_fill is not None:
        st = load_or_init_state(args.capital)
        new_pos: dict[str, int] = {}
        for item in args.record_fill:
            sym, qty = item.split(':')
            q = int(qty)
            if q > 0:
                new_pos[sym.upper()] = q
        st['positions'] = new_pos
        if args.cash is not None:
            st['cash'] = float(args.cash)
        st['updated_utc'] = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
        STATE_FILE.write_text(json.dumps(st, indent=2))
        print(f'Updated {STATE_FILE} -> positions={new_pos}, cash=${st["cash"]:,.2f}')
        return

    st = load_or_init_state(args.capital)
    prices = load_latest_close_prices()
    as_of, target_weights, strat_desc = load_strategy_target(args.strategy)
    exec_date = next_us_business_day(as_of)

    plan = compute_moo_draft_orders(
        target_weights=target_weights,
        prices=prices,
        current_positions=st.get('positions', {}),
        current_cash=float(st.get('cash', 100000.0)),
        cash_buffer=args.cash_buffer,
        min_trade_usd=args.min_trade_usd,
    )

    csv_path = DRAFTS_DIR / f'ibkr_basket_{args.strategy}_{exec_date}.csv'
    md_path = DRAFTS_DIR / f'draft_summary_{args.strategy}_{exec_date}.md'
    write_ibkr_basket_csv(plan['orders'], args.strategy, exec_date, csv_path)

    # Render clean Markdown summary
    lines = [
        f'# IBKR MOO 草稿订单清单（{args.strategy}｜执行日：{exec_date} 开盘）',
        '',
        f'- **策略**：`{strat_desc}`',
        f'- **信号收盘日**：`{as_of}` → **目标执行**：`{exec_date}` 美股集合竞价开盘（**MOO: `OrderType=MKT`, `TimeInForce=OPG`**）',
        f'- **账户估算总净值**：`${plan["total_equity"]:,.2f}`｜**MOO 跳空安全缓冲**：`{plan["cash_buffer_pct"]:.1%}`（可用部署资金 `${plan["deployable_equity"]:,.2f}`）',
        f'- **下单后预计**：持股 `${plan["est_post_invested"]:,.2f}` + 预留现金 `${plan["est_post_cash"]:,.2f}`',
        f'- **IBKR BasketTrader 导入文件**：`{csv_path}`',
        '',
    ]
    if not plan['orders']:
        lines += ['> ✅ **当前实际持仓已与目标完全一致，明日开盘无需下任何订单（HOLD）。**', '']
    else:
        lines += [
            '## 草稿订单明细（先卖后买｜全部未提交草稿）',
            '',
            '| 方向 | 标的 | 股数 | 订单类型 | 有效期 (TIF) | 路由 | 参考收盘价 | 预估金额 | 当前股数 → 目标股数 |',
            '|---|---|---:|---|---|---|---:|---:|---|',
        ]
        for o in plan['orders']:
            lines.append(
                f"| **{o['action']}** | **{o['symbol']}** | **{o['quantity']}** | `MKT` | `OPG` (MOO) | `SMART` | "
                f"${o['ref_close']:,.2f} | ${o['est_notional']:,.2f} | {o['cur_shares']} → {o['target_shares']} |"
            )
        lines += [
            '',
            '## IBKR TWS 执行前 3 条必看纪律',
            '1. **最晚提交时间**：美股开盘前 **美东 09:20 AM ET 之前**提交（NYSE/NASDAQ MOO 截止时间为 `09:28 AM ET`，切勿卡点）。',
            '2. **导入方式**：打开 IBKR TWS → `Trading Tools（交易工具）` → `BasketTrader` → 浏览导入上述 `.csv` → 逐项核对 `MKT / OPG / 股数` → 点击 `Transmit` 提交。',
            f'3. **成交后同步持仓**：周一开盘成交后，把实际成交股数与剩余现金记录回本地状态（例如：`.venv/bin/python work/draft_ibkr_orders.py --record-fill '
            + ' '.join(f'{k}:{v}' for k, v in plan['target_shares'].items())
            + f' --cash {plan["est_post_cash"]:.2f}`），以后每天运行就会自动只对「发生换仓的日子」生成差额草稿单。',
            '',
        ]

    md_text = '\n'.join(lines)
    md_path.write_text(md_text)
    print(md_text)
    print(f'Saved BasketTrader CSV -> {csv_path}')
    print(f'Saved Draft Summary    -> {md_path}')

    if args.stage_tws:
        if not plan['orders']:
            print('[TWS] No orders to stage (HOLD).')
        else:
            stage_orders_to_local_tws(plan['orders'], args.strategy, args.host, args.port, args.client_id, args.account)


if __name__ == '__main__':
    main()
