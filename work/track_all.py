"""One-command daily + monthly tracking entrypoint (6 daily v3 strategies + monthly 1159).

Preserves all frozen strategy code, ledgers, and fingerprints untouched.
Usage:
    .venv/bin/python work/track_all.py                    # Refresh daily quotes, run 6 daily v3 + monthly 1159 status
    .venv/bin/python work/track_all.py --no-refresh       # Use latest cached snapshots
    .venv/bin/python work/track_all.py --refresh-monthly  # Also refresh CMC Top32 pools + 13y monthly panel + ML cache
    .venv/bin/python work/track_all.py --monthly-only     # Only run monthly 1159 (and optional shadow candidates)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PAIRED = ROOT / 'outputs/paired_stock_monitor'
MONTHLY_DIR = ROOT / 'work/monthly_1159_data'
DAILY_ACCOUNTS = [
    ('baseline', '基准', ROOT / 'outputs/daily_stock_monitor'),
    ('shadow', '压力影子', ROOT / 'outputs/pressure_shadow_monitor'),
    ('resilience', '抗跌影子', ROOT / 'outputs/resilience_shadow_monitor'),
    ('accel', '动量加速20日', ROOT / 'outputs/accel_shadow_monitor'),
    ('high52', '52周高点20日', ROOT / 'outputs/high52_shadow_monitor'),
    ('accel40', '动量40/10 20日', ROOT / 'outputs/accel40_shadow_monitor'),
]


def run_step(cmd: list[str], label: str) -> str:
    proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f'{label} failed (exit={proc.returncode}):\n{proc.stderr[-1500:]}\n{proc.stdout[-800:]}')
    return proc.stdout


def run_daily(refresh: bool, phase: str) -> dict:
    sys.path.insert(0, str(PAIRED))
    import run_pair as rp

    # Verify status of all 6 daily accounts first
    for _, _, folder in DAILY_ACCOUNTS:
        rp.invoke(folder, ['--phase', 'status'])

    opts = ['--phase', phase] + ([] if refresh else ['--no-refresh'])
    baseline = rp.invoke(DAILY_ACCOUNTS[0][2], opts)
    snapshot = ROOT / 'work/stock_monitor_cache' / baseline['snapshot_id']
    reports = {'baseline': baseline}
    for key, _, folder in DAILY_ACCOUNTS[1:]:
        reports[key] = rp.invoke(folder, ['--phase', phase, '--snapshot', str(snapshot)])
    return rp.publish(reports)


def run_monthly(refresh_monthly: bool, refresh_prices: bool = False) -> dict:
    py = sys.executable
    need_pools = refresh_monthly or not (MONTHLY_DIR / 'POOLS.json').exists()
    need_prices = refresh_monthly or refresh_prices or not (MONTHLY_DIR / 'panel/adj.csv.gz').exists()
    need_ll = refresh_monthly or not (MONTHLY_DIR / 'LOCAL_LINEAR_TRAIN.npz').exists()

    if need_pools:
        print('[monthly] Refreshing CompaniesMarketCap Top32 pools...', flush=True)
        run_step([py, str(MONTHLY_DIR / 'build_monthly_pools.py')], 'build_monthly_pools')
    if need_prices:
        print('[monthly] Refreshing 13-year daily OHLCV panel...', flush=True)
        run_step([py, str(MONTHLY_DIR / 'build_monthly_prices.py')], 'build_monthly_prices')
    if need_ll:
        print('[monthly] Rebuilding local_linear70 5y training cache...', flush=True)
        run_step([py, str(MONTHLY_DIR / 'build_local_linear_train_cache.py')], 'build_local_linear_train_cache')

    # Run complete monthly 1159 evaluation (including local_linear70 ML slot when calm10/weak_narrow active)
    run_step([py, str(MONTHLY_DIR / 'verify_and_track_1159.py')], 'verify_and_track_1159')
    return json.loads((MONTHLY_DIR / 'VERIFICATION_AND_SIGNALS.json').read_text())


def _clenow_score(prices) -> float:
    import numpy as np

    arr = np.asarray(prices, dtype=float)
    if len(arr) < 20 or np.any(arr <= 0) or not np.all(np.isfinite(arr)):
        return 0.0
    y = np.log(arr)
    x = np.arange(len(y), dtype=float)
    x = x - x.mean()
    y_c = y - y.mean()
    denom = float(np.dot(x, x))
    if denom <= 0:
        return 0.0
    slope = float(np.dot(x, y_c) / denom)
    ss_tot = float(np.dot(y_c, y_c))
    ss_res = float(np.sum((y_c - slope * x) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return slope * 252.0 * max(r2, 0.0)


def _softmax_w(vals, alpha: float = 0.35, lo: float = 0.18, hi: float = 0.52):
    import numpy as np

    v = np.asarray(vals, dtype=float)
    sd = float(np.std(v))
    if not np.isfinite(sd) or sd < 1e-9:
        return np.full(len(v), 1.0 / len(v))
    z = (v - np.mean(v)) / max(sd, 1e-6)
    w = np.exp(alpha * np.clip(z, -2.0, 2.0))
    w = np.clip(w / w.sum(), lo, hi)
    return w / w.sum()


def _pick_safe_asset(day: pd.Timestamp, adj: pd.DataFrame, sma20_def: pd.DataFrame, ret21_def: pd.DataFrame) -> tuple[str, dict]:
    import numpy as np

    best_s = 'SHV'
    best_r = 0.0
    diag = {}
    for s in ('TLT', 'GLD'):
        px = float(adj.at[day, s])
        ma = float(sma20_def.at[day, s])
        r21 = float(ret21_def.at[day, s])
        ok = bool(np.isfinite(r21) and r21 > 0.0 and px > ma)
        diag[s] = {'close': px, 'sma20': ma, 'ret21': r21, 'qualified': ok}
        if ok and r21 > best_r:
            best_r = r21
            best_s = s
    return best_s, diag


def compute_w2_shadow(monthly_out: dict) -> dict:
    """Compute approved W2_Clenow63_CA_eom strategy live weights, intramonth state, and preview.

    Rules (developed strictly on first88, Pareto-dominant on orig_122m & OOS):
      1. Stock selection: exact monthly 1159 (agree_only) top-3 picks.
      2. Month-start weights:
         - If SPY > SMA50 (bull regime): smooth softmax (alpha=0.35, clipped [18%, 52%])
           of 63-session Clenow trend quality (R^2 * annualized log slope).
         - If SPY <= SMA50 (weak regime): equal weight [33.3%, 33.3%, 33.3%].
      3. Intramonth Crisis-Alpha (CA_eom, zero whipsaw):
         - Checked at daily close: if not yet hedged this month AND intramonth portfolio DD <= -10%
           AND SPY < SMA50 -> next open cut 50% of each equity position into whichever of {TLT, GLD}
           has higher positive 21d return and Close > SMA20 (else SHV), and hold until month-end.
    """
    import numpy as np

    panel_dir = MONTHLY_DIR / 'panel'
    adj = pd.read_csv(panel_dir / 'adj.csv.gz', index_col=0, parse_dates=True)
    op_raw = pd.read_csv(panel_dir / 'open.csv.gz', index_col=0, parse_dates=True)
    cl_raw = pd.read_csv(panel_dir / 'close.csv.gz', index_col=0, parse_dates=True)
    spy_sma50 = adj['SPY'].rolling(50).mean()
    sma20_def = adj[['TLT', 'GLD']].rolling(20).mean()
    ret21_def = adj[['TLT', 'GLD']].pct_change(21)

    def calc_alloc(sig_date_str: str, syms: list[str]) -> dict:
        day = pd.Timestamp(sig_date_str)
        t = adj.index.get_loc(day)
        spy_c = float(adj.at[day, 'SPY'])
        spy_ma = float(spy_sma50.at[day])
        bull = spy_c > spy_ma
        clen = {s: float(_clenow_score(adj.iloc[t - 62:t + 1][s].to_numpy())) for s in syms}
        bull_ws = _softmax_w([clen[s] for s in syms], alpha=0.35, lo=0.18, hi=0.52)
        ws = bull_ws if bull else np.full(len(syms), 1.0 / len(syms))
        return {
            'signal_date': sig_date_str,
            'spy_close': spy_c,
            'spy_sma50': spy_ma,
            'bull_regime': bull,
            'clenow63': clen,
            'weights': {s: float(w) for s, w in zip(syms, ws)},
            'bull_mode_weights': {s: float(w) for s, w in zip(syms, bull_ws)},
        }

    evals = monthly_out['evaluations']
    month_ends = [e for e in evals if not e['is_live_preview']]
    live_prev = next((e for e in evals if e['is_live_preview']), None)
    if len(month_ends) >= 2 and pd.Timestamp(month_ends[-1]['date']) >= adj.index[-1]:
        live_prev = month_ends[-1]
        active_sig = month_ends[-2]
    else:
        active_sig = month_ends[-1]

    active_alloc = calc_alloc(active_sig['date'], active_sig['selected'])
    t_sig = adj.index.get_loc(pd.Timestamp(active_sig['date']))
    entry_day = adj.index[t_sig + 1]
    as_of_day = adj.index[-1]
    syms = active_sig['selected']

    # Exact intramonth path tracking from entry_day open through as_of_day close
    adj_entry_open = {
        s: float(adj.at[entry_day, s] * op_raw.at[entry_day, s] / cl_raw.at[entry_day, s])
        for s in syms
    }
    units = {s: active_alloc['weights'][s] / adj_entry_open[s] for s in syms}
    peak_nav = 1.0
    hedged = False
    hedge_event = None
    pend_safe = None
    cur_nav = 1.0

    for d_cur in adj.index[(adj.index >= entry_day) & (adj.index <= as_of_day)]:
        if pend_safe is not None and not hedged:
            proc = 0.0
            for s in syms:
                su = units[s] * 0.5
                units[s] -= su
                op_adj = float(adj.at[d_cur, s] * op_raw.at[d_cur, s] / cl_raw.at[d_cur, s])
                proc += su * op_adj
            safe_op_adj = float(adj.at[d_cur, pend_safe] * op_raw.at[d_cur, pend_safe] / cl_raw.at[d_cur, pend_safe])
            units[pend_safe] = units.get(pend_safe, 0.0) + proc / safe_op_adj
            hedged = True
            hedge_event = {'exec_date': str(d_cur.date()), 'safe_asset': pend_safe}
            pend_safe = None

        cur_nav = sum(u * float(adj.at[d_cur, s]) for s, u in units.items())
        if cur_nav > peak_nav:
            peak_nav = cur_nav
        port_dd = cur_nav / peak_nav - 1.0
        if not hedged and port_dd <= -0.10 and float(adj.at[d_cur, 'SPY']) < float(spy_sma50.at[d_cur]):
            pend_safe, _ = _pick_safe_asset(d_cur, adj, sma20_def, ret21_def)

    cur_dd = cur_nav / peak_nav - 1.0
    spy_now = float(adj.at[as_of_day, 'SPY'])
    spy_ma50_now = float(spy_sma50.at[as_of_day])
    next_safe, safe_diag = _pick_safe_asset(as_of_day, adj, sma20_def, ret21_def)

    pos_rows = []
    for s in syms:
        entry_op = float(op_raw.at[entry_day, s])
        cur_cl = float(cl_raw.at[as_of_day, s])
        mtd_ret = float(adj.at[as_of_day, s]) / adj_entry_open[s] - 1.0
        cur_val = units.get(s, 0.0) * float(adj.at[as_of_day, s])
        pos_rows.append({
            'symbol': s,
            'target_weight': active_alloc['weights'][s],
            'current_weight': cur_val / max(cur_nav, 1e-12),
            'clenow63': active_alloc['clenow63'][s],
            'entry_date': str(entry_day.date()),
            'entry_open': entry_op,
            'current_close': cur_cl,
            'mtd_return': mtd_ret,
        })

    preview_alloc = calc_alloc(live_prev['date'], live_prev['selected']) if live_prev else None
    return {
        'strategy': 'W2_Clenow63_CA_eom (Bull Clenow63 Softmax + Hold-to-EOM Crisis-Alpha)',
        'as_of': str(as_of_day.date()),
        'active_period': active_alloc,
        'positions': pos_rows,
        'intramonth': {
            'nav': cur_nav,
            'mtd_return': cur_nav - 1.0,
            'peak_nav': peak_nav,
            'dd_from_peak': cur_dd,
            'buffer_to_trigger': cur_dd - (-0.10),
            'spy_close': spy_now,
            'spy_sma50': spy_ma50_now,
            'spy_below_sma50': spy_now < spy_ma50_now,
            'hedged': hedged,
            'hedge_event': hedge_event,
            'pending_next_open_hedge': pend_safe,
            'if_triggered_safe_asset': next_safe,
            'safe_asset_diag': safe_diag,
        },
        'live_preview': preview_alloc,
    }


def format_report(
    daily_out: dict | None,
    monthly_out: dict | None,
    w2_shadow: dict | None = None,
    b1_ewma: dict | None = None,
    etf_tax: dict | None = None,
) -> str:
    now_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    lines = ['# 每日 / 每月策略统一跟踪报告（精简精选版）', '', f'生成时间：{now_str}', '']

    if b1_ewma:
        sens = b1_ewma['sensors']
        md = sens['macro_detail']
        r1d = sens['r1_safe_detail']
        s8 = b1_ewma['strategies']['SUPER8_B1_EWMA']
        s3 = b1_ewma['strategies']['SUPER3_B1_EWMA']
        s8_v2 = b1_ewma['strategies'].get('SUPER8_B1_V2')
        combo_a = b1_ewma['strategies'].get('COMBO_A_AW')
        v2s = sens.get('v2_sensors')

        lines += [
            f"## 🏆 全天候双层体制冠军：`SUPER8_B1_V2` / `COMBO_A_AW` & `SUPER8/3_B1_EWMA`（行情截至：{b1_ewma['as_of']}）",
            '',
            '> 规则：原版慢层（每月末）`12M跑赢P2` 且 `EWMA(Corr21d, hl=21) < 0.62` → 否则切 `P2`；快层（每周五）`净值 > MA63` 或 `宏观三灯 >= 2/3` → 否则切 `R1_Safe`。**新冠军 `SUPER8_B1_V2`** 升级为 `Shock1.8`（5日/63日波动突刺>1.8x限仓50%）+ **三档渐进回血**（`STK 100% / HALF 50% / FAST 0%`）+ **`R1_CTA_K3_VD25`**（6资产宏观CTA Top-3 + 波动率自适应抄底）；**`COMBO_A_AW`** = `75% SUPER8_B1_V2 + 25% Balanced_AW`。',
            '',
            '| 全天候冠军 | 19.5Y 年化 / 夏普 / 回撤 | 07–16 黑暗期 | 16–26 近10Y | 2026 YTD / Q4 | 当前体制（起始日 / 区间） | 当前目标持仓 | 下一开盘动作 |',
            '|---|---:|---:|---:|---:|---|---|---|',
        ]
        rows_b1 = [
            ('**SUPER8_B1_EWMA**（原版高夏普）', s8),
            ('**SUPER3_B1_EWMA**（原版极致收益）', s3),
        ]
        if s8_v2:
            rows_b1.append(('🏆 **SUPER8_B1_V2**（19.5Y新冠军 MOO）', s8_v2))
        if combo_a:
            rows_b1.append(('🥇 **COMBO_A_AW**（75% V2 + 25% BalAW）', combo_a))

        reg_map = {
            'STK': '🚀 STK（进攻个股）',
            'HALF': '🌗 HALF（半仓回血）',
            'FAST': '🛡️ FAST（快防）',
            'SLOW': '🧭 SLOW（慢防 P2）',
        }
        for lbl, st in rows_b1:
            m20 = st['metrics_20y_verified']
            m6 = st['metrics_6y_live']
            lv = st['live']
            reg_s = f"{reg_map.get(lv['regime'], lv['regime'])} (`{lv['regime_since']}`, {lv['regime_return']:+.1%})"
            pos_s = ', '.join(f"**{k} {v:.0%}**" for k, v in lv['target_weights'].items())
            ord_n = lv['next_open_order']
            if ord_n['action'] == 'HOLD':
                act_s = '维持持仓（无买卖）'
            else:
                tw_s = ', '.join(f"{k} {v:.0%}" for k, v in ord_n['target_weights'].items())
                act_s = f"⚠️ 调仓 [{ord_n['reason']}] → {tw_s}"
            lines.append(
                f"| {lbl} | {m20['cagr_19_5y']:+.2%} / **{m20['sharpe_19_5y']:.3f}** / {m20['dd_19_5y']:+.1%} | "
                f"{m20['cagr_07_16']:+.2%} | {m20['cagr_16_26']:+.2%} | "
                f"{m6['ytd']:+.1%} / {m6['q4_2026']:+.1%} | {reg_s} | {pos_s} | {act_s} |"
            )

        l_xlu = '🟢' if md['xlu_spy_green'] else '🔴'
        l_cyc = '🟢' if md['xly_xlp_green'] else '🔴'
        l_crd = '🟢' if md['hyg_ief_green'] else '🔴'
        corr_ok = '🟢' if sens['ewma_corr_ok'] else '🔴'
        inf_txt = '通胀升温（滞胀）' if md['inflation_pressure'] else '通胀退潮（通缩/债券有效）'
        gld_s = '✅ >MA63' if r1d['gld_above_ma63'] else '❌ <MA63→转SHV'
        ief_s = '✅ >MA63' if r1d['ief_above_ma63'] else '❌ <MA63→转SHV'
        dip_s = '🔥 触发超跌狙击 (`50% QQQ + 50% SMH`)' if r1d['dip_active'] else f"未触发（当前 `QQQ RSI(2) = {r1d['qqq_rsi2']:.1f}`，买点门槛 `< {r1d['dip_entry_threshold']:.0f}`）"
        p2_w_s = ', '.join(f"{k} {v:.0%}" for k, v in sens['p2_live_weights'].items())
        r1_w_s = ', '.join(f"{k} {v:.0%}" for k, v in r1d['live_weights'].items())

        lines += [
            '',
            '### 双层体制实时传感器仪表盘',
            f"- **慢层（大时代开关，每月末检视）**：`SUPER8` 12M 超额 vs `P2` = **`{s8['live']['live_12m_edge_vs_p2']:+.1%}`**（`SUPER3`: `{s3['live']['live_12m_edge_vs_p2']:+.1%}`）｜{corr_ok} 稳健相关性 `EWMA(C21, hl=21)` = **`{sens['ewma_corr21_hl21']:.3f}`**（阈值 `< {sens['corr_threshold']:.2f}`；参考 `Winsor126d = {sens['winsor126_corr_ref']:.3f}`）",
            f"- **快层（防崩盘开关，每周五检视）**：`SUPER8` 净值 vs MA63 = **`{s8['live']['live_ec_vs_ma63']:+.2%}`**（`SUPER3`: `{s3['live']['live_ec_vs_ma63']:+.2%}`）｜宏观三灯：**`{sens['macro_lights']} / 3` 绿灯**",
            f"  - {l_xlu} `XLU/SPY` vs MA63: `{md['xlu_spy_vs_ma63']:+.2%}`（防御警报）｜{l_cyc} `XLY/XLP` vs MA63: `{md['xly_xlp_vs_ma63']:+.2%}`（消费增长）｜{l_crd} `HYG/IEF` vs MA63: `{md['hyg_ief_vs_ma63']:+.2%}`（信用利差）｜通胀状态：{inf_txt}",
            f"- **原版快防 `R1_Safe` 监控**：{dip_s}｜`GLD ${r1d['gld_close']:.2f}` ({gld_s})｜`IEF ${r1d['ief_close']:.2f}` ({ief_s}) → 当前防守权重：**`{r1_w_s}`**",
        ]
        if v2s:
            vr_txt = f"{v2s['vix_vix3m_ratio']:.3f} ({'🟢 Contango <0.95' if v2s['vix_contango_ok'] else '🔴 >=0.95'})" if v2s['vix_vix3m_ratio'] is not None else 'N/A'
            shk_txt = f"{v2s['shock18_vol5_over_vol63']:.2f}x ({'⚠️ 触发限仓50%' if v2s['shock18_active'] else '✅ 正常 <=1.8x'})" if v2s['shock18_vol5_over_vol63'] is not None else 'N/A'
            r1v2_w_s = ', '.join(f"{k} {v:.0%}" for k, v in v2s['r1_cta_k3_weights'].items())
            baw_w_s = ', '.join(f"{k} {v:.0%}" for k, v in v2s['balanced_aw_weights'].items())
            ec21_txt = f"`{s8_v2['live']['live_ec_vs_ma21']:+.2%}`" if s8_v2 else 'N/A'
            lines += [
                f"- **新冠军 V2 传感器**：`VIX/VIX3M` = **{vr_txt}**（`VIX {v2s['vix_close']}` / `VIX3M {v2s['vix3m_close']}`）｜`SUPER8_V2` vs MA21 = {ec21_txt}｜`Shock1.8 (v5/v63)` = **{shk_txt}**｜`QQQ Vol21 = {v2s['qqq_vol21']:.1%}`（若触发抄底缩仓至 `{v2s['dip_scale_if_triggered']:.0%}`）",
                f"- **V2 快防 `R1_CTA_K3_VD25` 当前权重**：**`{r1v2_w_s}`**｜**`Balanced_AW`（25% 底仓）权重**：`{baw_w_s}`",
            ]
        lines += [
            f"- **慢防引擎 `P2` 实时参考权重**：`{p2_w_s}`",
            '',
        ]

        tp = b1_ewma.get('tracking_performance')
        if tp and tp.get('rows'):
            lines += [
                f"### 📊 跟踪以来实盘业绩 vs 基准（跟踪起点 `{tp['tracking_start']}`｜V2 起点 `{tp['v2_start']}`｜截至 `{tp['as_of']}`）",
                '',
                '| 策略 / 基准 | 今日 (1D) | 跟踪以来 (`12/11→今`) | 相对 SPY 超额 | V2 以来 (`12/18→今`) | 本月 MTD | Q4 2026 | 全年 YTD |',
                '|---|---:|---:|---:|---:|---:|---:|---:|',
            ]
            for key in ['SUPER8_B1_V2', 'COMBO_A_AW', 'SUPER8_B1_EWMA', 'SUPER3_B1_EWMA', 'SPY', 'QQQ']:
                r = tp['rows'].get(key)
                if not r:
                    continue
                lbl = f"**{key}**" if key in ('SUPER8_B1_V2', 'COMBO_A_AW') else (f"*{key} (基准)*" if key in ('SPY', 'QQQ') else key)
                alpha_s = '—' if key == 'SPY' else f"{r['vs_spy_tracking']:+.2%}"
                lines.append(
                    f"| {lbl} | {r['ret_1d']:+.2%} | **{r['since_tracking']:+.2%}** (DD {r['since_tracking_dd']:+.1%}) | "
                    f"{alpha_s} | {r['since_v2']:+.2%} | {r['mtd']:+.2%} | {r['q4_2026']:+.2%} | {r['ytd']:+.2%} |"
                )
            lines.append('')

        # Underlying 3-stock watchlist (ready for instant entry once STK regime returns)
        reg_txt = '牛市 (`SPY > SMA50`，启用 `Slope63`)' if sens['spy_bull'] else '弱势 (`SPY <= SMA50`，启用 `Clenow90` + `bear_rk6`)'
        ch = sens['challenger_super']
        vt8 = sens['vt8_super']
        lines += [
            f"- **底层个股进攻观察池**（若闸门翻绿回归 `STK`，当前大盘：{reg_txt}，`SPY {sens['spy_close']:.2f}` vs `SMA50 {sens['spy_sma50']:.2f}`）：",
            '',
            '| 标的 | 1159排名 | 1159得分 | Slope63(牛) | Clenow90(熊) | 最新收盘 | SMA20 | 趋势门控 | 角色 |',
            '|---|---:|---:|---:|---:|---:|---:|---|---|',
        ]
        for r in sens['watchlist_super']:
            role = '👑 进攻冠军' if r['is_champion'] else '观察池备选'
            gate = '✅ >SMA20' if r['above_sma20'] else '⚠️ <=SMA20'
            sl_s = f"{r['slope63']:+.2f}" if r['slope63'] is not None else 'N/A'
            cl_s = f"{r['clenow90']:+.2f}" if r['clenow90'] is not None else 'N/A'
            sc_s = f"{r['score_1159']:+.4f}" if r['score_1159'] is not None else 'N/A'
            lines.append(
                f"| {r['symbol']} | #{r['rank_1159']} | {sc_s} | {sl_s} | {cl_s} | "
                f"${r['close']:.2f} | ${r['sma20']:.2f} | {gate} | {role} |"
            )
        ch_gap = f"{ch['score_gap']:+.4f}" if ch['score_gap'] is not None else 'N/A'
        lines += [
            '',
            f"- 个股池挑战者：**`{ch['symbol'] or '无'}`**（#{ch['rank_1159'] or '-'}）vs 池内最低分 `{ch['vs_worst_held'] or '-'}`，分差 `{ch_gap}`（触发线 `>= +{ch['trigger_delta']:.3f}`）｜`VT44` 波动率：`{vt8['realized_vol21']:.1%}`（仓位系数 `{vt8['current_scale']:.0%}`）",
            '',
        ]

    if etf_tax:
        lt = etf_tax['etf_ltcg_lock']
        ll, lm = lt['live'], lt['metrics']
        lock_badge = '🔓 已满 366 天（享 LTCG / 低频安全）' if ll['ltcg_unlocked'] else f"🔒 366天锁定期（已持 {ll['held_days']} 天，还差 {ll['days_to_ltcg']} 天至 `{ll['ltcg_unlock_date']}`）"
        lines += [
            f"## 🏦 应税账户 / 加拿大 TFSA 超低频专属：`ETF_LTCG_Lock`（行情截至：{etf_tax['as_of']}）",
            '',
            '| 策略（定位） | 19.5Y 税前 / 税后(35%) | 19.5Y 夏普 / MaxDD | 2026 YTD | 当前持仓（入场日 / 浮盈亏） | 下一动作 / 触发状态 |',
            '|---|---:|---:|---:|---|---|',
            (
                f"| **ETF_LTCG_Lock**（年换手 <1 次，无杠杆） | {lm['full_19_5y_pre']['cagr']:+.1%} / 税后 **{lm['after_tax_19_5y_35']['cagr']:+.2%}** ({lm['after_tax_19_5y_35']['mult']:.1f}x) | "
                f"{lm['full_19_5y_pre']['sharpe']:.3f} / {lm['full_19_5y_pre']['dd']:+.1%} | {lm['ytd']:+.1%} | "
                f"**{ll['held_symbol']} 100%** (`{ll['buy_date']}`, {ll['unrealized_return']:+.1%}) | {ll['month_end_preview']} |"
            ),
            '',
            f"- 持仓状态：**`{ll['held_symbol']}`**（排名 **#{ll['held_rank']}**，成本 `${ll['buy_price']:.2f}` → 现价 `${ll['current_close']:.2f}`，浮盈亏 `{ll['unrealized_return']:+.2%}`）｜{lock_badge}｜TLH 止损线 `-8.0%`",
        ]
        if ll.get('pair_tlh_preview'):
            lines.append(f"- **Pair-TLH 无缝税损收割（美股应税增强，+0.59%/yr）**：{ll['pair_tlh_preview']}")
        lines += [
            '',
            '| 7-ETF 慢动量排名 | 标的 | 综合得分 | 6个月动量 | 12-1个月动量 | 最新收盘 | 状态 |',
            '|---:|---|---:|---:|---:|---:|---|',
        ]
        for r in ll['leaderboard']:
            tag = '👑 当前持仓' if r['is_held'] else ('🔥 排名第1' if r['rank'] == 1 else '备选')
            lines.append(
                f"| #{r['rank']} | {r['symbol']} | {r['score']:+.4f} | {r['mom6m']:+.1%} | "
                f"{r['mom12_1m']:+.1%} | ${r['close']:.2f} | {tag} |"
            )
        lines.append('')

    if w2_shadow:
        ap = w2_shadow['active_period']
        im = w2_shadow['intramonth']
        reg_str = '牛市 (`SPY > SMA50`，启用 Clenow63 倾斜)' if ap['bull_regime'] else '弱势 (`SPY <= SMA50`，等权 1/3)'
        w_str = ', '.join(f"{k}:{v:.1%}" for k, v in ap['weights'].items())
        if im['hedged']:
            h_status = f"已对冲 50% → `{im['hedge_event']['safe_asset']}`（执行日 `{im['hedge_event']['exec_date']}`，拿至月底）"
        elif im['pending_next_open_hedge']:
            h_status = f"⚠️ 今日收盘触发！次日开盘减半转入 `{im['pending_next_open_hedge']}`（拿至月底）"
        else:
            spy_flag = '满足 (`SPY < SMA50`)' if im['spy_below_sma50'] else '未满足 (`SPY >= SMA50`)'
            h_status = (
                f"未触发（100% 满仓）｜月内高点回撤 `{im['dd_from_peak']:+.2%}`（距 `-10.0%` 线缓冲 `{im['buffer_to_trigger']:+.2%}`）"
                f"｜大盘条件：{spy_flag}｜若触发将切入：**`{im['if_triggered_safe_asset']}`**"
            )
        lines += [
            f"## 📅 月频低维护主力：`Monthly_W2`（已取代原版 1159）",
            '',
            f"- 当期信号日：`{ap['signal_date']}`｜大盘状态：{reg_str}（`SPY {ap['spy_close']:.2f}` vs `SMA50 {ap['spy_sma50']:.2f}`）",
            f"- 当期月初目标权重：`{w_str}`｜组合本月至今收益：**`{im['mtd_return']:+.2%}`**",
            f"- 月内风控状态（截至 `{w2_shadow['as_of']}`）：{h_status}",
            '',
            '| 标的 | 月初目标权重 | 当前权重 | Clenow63 | 入场日 | 入场开盘价 | 最新收盘价 | 本月收益 |',
            '|---|---:|---:|---:|---|---:|---:|---:|',
        ]
        for row in w2_shadow['positions']:
            lines.append(
                f"| {row['symbol']} | {row['target_weight']:.1%} | {row['current_weight']:.1%} | "
                f"{row['clenow63']:+.2f} | {row['entry_date']} | "
                f"${row['entry_open']:.2f} | ${row['current_close']:.2f} | {row['mtd_return']:+.2%} |"
            )
        if w2_shadow.get('live_preview'):
            lp = w2_shadow['live_preview']
            lw = ', '.join(f"{k}:{v:.1%}" for k, v in lp['weights'].items())
            bw = ', '.join(f"{k}:{v:.1%}" for k, v in lp['bull_mode_weights'].items())
            lp_reg = '牛市 Clenow63 加权' if lp['bull_regime'] else '弱势等权 (`SPY <= SMA50`)'
            lines += [
                '',
                f"- 截至 `{lp['signal_date']}` 月中前瞻（若今日为月末，当前模式：{lp_reg}）：**`{lw}`**",
                f"  - 若月底前 `SPY` 站回 `SMA50`（`{lp['spy_sma50']:.2f}`），Clenow63 倾斜权重将为：`{bw}`",
            ]
        lines.append('')

    if daily_out:
        lines += [f"## 📦 仓库原有六个日策略（行情截至：{daily_out['data_as_of']}）", '',
                  '| 账户 | 净值 | 累计收益 | 最大回撤 | 当前持仓 | 下一开盘计划 |',
                  '|---|---:|---:|---:|---|---|']
        for key, label, _ in DAILY_ACCOUNTS:
            r = daily_out['accounts'][key]
            st = r['statistics']
            pos = ', '.join(sorted(st['positions'].keys())) or '空仓'
            pl = r.get('plan') or {}
            buys = [b['symbol'] for b in pl.get('buys', [])]
            sells = [s['symbol'] for s in pl.get('sells', [])]
            act = f"买:{','.join(buys) or '无'} / 卖:{','.join(sells) or '无'} ({r.get('target_session', '')})"
            lines.append(
                f"| {label} | ${st['equity']:,.2f} | {st['cumulative_return']:+.2%} | "
                f"{-st['max_close_drawdown']:.2%} | {pos} | {act} |"
            )
        lines.append('')

    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['auto', 'morning', 'close'], default='auto')
    ap.add_argument('--no-refresh', action='store_true', help='Reuse latest cached daily market snapshot')
    ap.add_argument('--refresh-monthly', action='store_true', help='Refresh monthly CMC Top32 pools & Yahoo prices')
    ap.add_argument('--daily-only', action='store_true')
    ap.add_argument('--monthly-only', action='store_true')
    ap.add_argument('--dashboard', action='store_true', help='Also refresh W2_DASHBOARD_DATA.json and interactive HTML dashboard')
    args = ap.parse_args()

    daily_out = None if args.monthly_only else run_daily(not args.no_refresh, args.phase)
    monthly_out = None if args.daily_only else run_monthly(args.refresh_monthly, refresh_prices=not args.no_refresh)
    w2_shadow = compute_w2_shadow(monthly_out) if monthly_out else None

    sys.path.insert(0, str(ROOT / 'work/daily_w2_research'))
    from track_super_daily import compute_super_daily_live
    from track_super_b1_ewma import compute_super_b1_ewma_live
    from track_etf_tax_strategies import compute_etf_tax_strategies_live
    super_daily = compute_super_daily_live(refresh_scores=args.refresh_monthly)
    b1_ewma = compute_super_b1_ewma_live(super_daily=super_daily, refresh=not args.no_refresh)
    etf_tax = compute_etf_tax_strategies_live(refresh=not args.no_refresh)

    report = format_report(daily_out, monthly_out, w2_shadow, b1_ewma, etf_tax)
    out_md = ROOT / 'work/DAILY_MONTHLY_REPORT.md'
    out_md.write_text(report)
    print(report)
    print(f'Saved report to {out_md}')

    if args.dashboard:
        py = sys.executable
        run_step([py, str(ROOT / 'work/monthly_1159_optimization/export_w2_dashboard_data.py')], 'export_w2_dashboard_data')
        run_step([py, str(ROOT / 'work/monthly_1159_optimization/render_dashboard_html.py')], 'render_dashboard_html')
        print('Refreshed interactive dashboard HTML.')


if __name__ == '__main__':
    main()
