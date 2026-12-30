"""One-command daily market-close runner for all pruned production trackers + IBKR MOO draft orders.

Automatically:
  1. Detects if today is a month-end trading day (triggers `--refresh-monthly` automatically on month-end).
  2. Runs `work/track_all.py` (refreshes quotes, updates SUPER8_B1_EWMA, SUPER3_B1_EWMA, ETF_LTCG_Lock,
     Monthly_W2, and the 6 original repo daily accounts).
  3. Runs `work/draft_ibkr_orders.py` for the active IBKR strategy (default: SUPER8_B1_EWMA).
  4. Prints a concise 1-screen executive action alert ("HOLD" vs "⚠️ ACTION REQUIRED TOMORROW OPEN").

Usage:
  .venv/bin/python work/run_daily_close.py
  .venv/bin/python work/run_daily_close.py --strategy SUPER3_B1_EWMA
  .venv/bin/python work/run_daily_close.py --no-refresh
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent


def is_us_month_end_today() -> bool:
    now_ny = datetime.now(ZoneInfo('America/New_York'))
    # Check if next business day is in the next month
    import pandas as pd
    today = pd.Timestamp(now_ny.date())
    next_bday = today + pd.offsets.BDay(1)
    return next_bday.month != today.month


def main() -> None:
    ap = argparse.ArgumentParser(description='One-command daily close tracker + IBKR MOO draft runner.')
    ap.add_argument('--strategy', default='SUPER8_B1_EWMA',
                    choices=['SUPER8_B1_EWMA', 'SUPER3_B1_EWMA', 'SUPER8_B1_V2', 'COMBO_A_AW', 'ETF_LTCG_Lock', 'W2'])
    ap.add_argument('--capital', type=float, default=100000.0)
    ap.add_argument('--cash-buffer', type=float, default=0.015)
    ap.add_argument('--no-refresh', action='store_true')
    ap.add_argument('--force-monthly', action='store_true')
    ap.add_argument('--dashboard', action='store_true')
    args = ap.parse_args()

    py = sys.executable
    track_cmd = [py, str(ROOT / 'work/track_all.py')]
    if args.no_refresh:
        track_cmd.append('--no-refresh')
    elif args.force_monthly or is_us_month_end_today():
        track_cmd.append('--refresh-monthly')
    if args.dashboard:
        track_cmd.append('--dashboard')

    print(f'[1/2] Running tracker: {" ".join(track_cmd)}', flush=True)
    proc1 = subprocess.run(track_cmd, cwd=ROOT, text=True, capture_output=True)
    if proc1.returncode != 0:
        print(proc1.stdout[-1000:])
        print(proc1.stderr[-1500:], file=sys.stderr)
        sys.exit(proc1.returncode)

    draft_cmd = [
        py, str(ROOT / 'work/draft_ibkr_orders.py'),
        '--strategy', args.strategy,
        '--capital', str(args.capital),
        '--cash-buffer', str(args.cash_buffer),
    ]
    print(f'[2/2] Generating IBKR MOO draft: {" ".join(draft_cmd)}', flush=True)
    proc2 = subprocess.run(draft_cmd, cwd=ROOT, text=True, capture_output=True)
    if proc2.returncode != 0:
        print(proc2.stdout[-1000:])
        print(proc2.stderr[-1500:], file=sys.stderr)
        sys.exit(proc2.returncode)

    # Executive summary
    b1 = json.loads((ROOT / 'work/daily_w2_research/SUPER_B1_EWMA_LIVE.json').read_text())
    etf = json.loads((ROOT / 'work/daily_w2_research/ETF_TAX_STRATEGIES_LIVE.json').read_text())
    s8 = b1['strategies']['SUPER8_B1_EWMA']['live']
    s3 = b1['strategies']['SUPER3_B1_EWMA']['live']
    s8_v2 = b1['strategies'].get('SUPER8_B1_V2', {}).get('live')
    combo_a = b1['strategies'].get('COMBO_A_AW', {}).get('live')
    sens = b1['sensors']
    r1d = sens['r1_safe_detail']
    v2s = sens.get('v2_sensors')
    lt = etf['etf_ltcg_lock']['live']

    print('\n' + '=' * 78)
    print(f"每日收盘速报（行情截至：{b1['as_of']}｜IBKR 主力：{args.strategy}）")
    print('=' * 78)
    summary_rows = [('SUPER8_B1_EWMA', s8), ('SUPER3_B1_EWMA', s3)]
    if s8_v2:
        summary_rows.append(('SUPER8_B1_V2', s8_v2))
    if combo_a:
        summary_rows.append(('COMBO_A_AW', combo_a))
    for nm, lv in summary_rows:
        w_s = ', '.join(f"{k} {v:.0%}" for k, v in lv['target_weights'].items())
        act = lv['next_open_order']['action']
        flag = '✅ HOLD（不动）' if act == 'HOLD' else f"⚠️ 明日开盘调仓 [{lv['next_open_order']['reason']}]"
        print(f"  {nm:16s} | 体制={lv['regime']:14s} (自 {lv['regime_since']}) | 持仓={w_s:26s} | {flag}")
    print(f"  传感器速览       | 宏观绿灯={sens['macro_lights']}/3 | EWMA相关性={sens['ewma_corr21_hl21']:.3f} (<0.62) | QQQ RSI(2)={r1d['qqq_rsi2']:.1f} (买点<{r1d['dip_entry_threshold']:.0f})")
    if v2s:
        vr_s = f"{v2s['vix_vix3m_ratio']:.3f}" if v2s['vix_vix3m_ratio'] is not None else 'N/A'
        shk_s = f"{v2s['shock18_vol5_over_vol63']:.2f}x" if v2s['shock18_vol5_over_vol63'] is not None else 'N/A'
        print(f"  V2 传感器速览    | VIX/VIX3M={vr_s} (<0.95) | Shock1.8={shk_s} (<=1.8x) | QQQ Vol21={v2s['qqq_vol21']:.1%} (抄底系数 {v2s['dip_scale_if_triggered']:.0%})")
    print(f"  ETF_LTCG_Lock    | 持仓={lt['held_symbol']} (#{lt['held_rank']}, {lt['unrealized_return']:+.1%}, 距解锁{lt['days_to_ltcg']}天) | {lt['month_end_preview']}")
    tp = b1.get('tracking_performance')
    if tp and tp.get('rows'):
        print('-' * 78)
        print(f"  业绩对比 vs 基准（跟踪起点 {tp['tracking_start']}｜V2起点 {tp['v2_start']}｜截至 {tp['as_of']}）")
        print(f"  {'策略/基准':16s} | {'今日':>7s} | {'跟踪以来':>8s} {'超SPY':>7s} | {'V2以来':>8s} | {'本月MTD':>8s} | {'Q4':>8s} | {'YTD':>8s}")
        for key in ['SUPER8_B1_V2', 'COMBO_A_AW', 'SUPER8_B1_EWMA', 'SUPER3_B1_EWMA', 'SPY', 'QQQ']:
            r = tp['rows'].get(key)
            if not r:
                continue
            alpha_s = '    —  ' if key == 'SPY' else f"{r['vs_spy_tracking']:+6.2%}"
            print(
                f"  {key:16s} | {r['ret_1d']:+6.2%} | {r['since_tracking']:+7.2%} {alpha_s:>7s} | "
                f"{r['since_v2']:+7.2%} | {r['mtd']:+7.2%} | {r['q4_2026']:+7.2%} | {r['ytd']:+7.2%}"
            )
    print('=' * 78)
    print(proc2.stdout)


if __name__ == '__main__':
    main()
