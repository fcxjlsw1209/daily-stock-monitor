"""Production daily tracker for crowned Pure Daily Champions:
  1. SUPER3_BullSl63_BearCl90  (Max-Return Pure Daily Champion: +132.6% 6Y CAGR, Sharpe 1.87, 150.7x)
  2. SUPER8_R3_VT44            (High-Sharpe Vol-Controlled Champion: +110.6% 6Y CAGR, Sharpe 2.00, MaxDD -31.6%)

100% genuine every-day stock-picking on fixed PIT Top-32 + Theme17 (zero month-end anchor, 100% long-only, <=1.0x unlevered,
Next-Open + 5bps/side). Automatically refreshes DAILY_1159_SCORES.npz if panel/adj.csv.gz has newer trading dates.

Outputs:
  - work/daily_w2_research/SUPER_DAILY_LIVE.json
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DAILY_RES_DIR = ROOT / 'work/daily_w2_research'
MONTHLY_DIR = ROOT / 'work/monthly_1159_data'

sys.path.insert(0, str(DAILY_RES_DIR))
sys.path.insert(0, str(ROOT / 'work/monthly_1159_optimization'))

from explore_dev import load_pit_daily_panel, precompute_features
from sprint5_daily_factor_and_engine_dev import load_daily_scores_v2
from sprint7a_new_families_dev import compute_extra_daily_features, make_safe_picker
from sprint9a_supercharge_daily_dev import compute_slope_and_r2
from run_10y_sharpe_study import stats


def ensure_daily_scores_fresh(force: bool = False) -> None:
    npz_path = DAILY_RES_DIR / 'DAILY_1159_SCORES.npz'
    adj_path = MONTHLY_DIR / 'panel/adj.csv.gz'
    need_rebuild = force or (not npz_path.exists())
    if not need_rebuild:
        adj_idx = pd.read_csv(adj_path, index_col=0, usecols=[0], parse_dates=True).index
        panel_last = str(adj_idx[-1].date())
        npz = np.load(npz_path, allow_pickle=True)
        cache_last = str(npz['dates'][-1])
        if panel_last > cache_last:
            need_rebuild = True
    if need_rebuild:
        print('[super-daily] Rebuilding DAILY_1159_SCORES.npz to match latest price panel...', flush=True)
        proc = subprocess.run(
            [sys.executable, str(DAILY_RES_DIR / 'build_daily_1159_scores.py')],
            cwd=ROOT, text=True, capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f'build_daily_1159_scores failed:\n{proc.stderr[-1200:]}')


def run_super_live_engine(
    adj, adj_open, feat, xfeat, smat, elig, sl63, clen90, *,
    start_date: str = '2020-12-31',
    K: int = 3,
    bear_rk_thr: int = 6,
    score_gap_delta: float = 0.075,
    cooldown_days: int = 3,
    vt_target: float = 0.0,
    vt_win: int = 21,
    vt_min_scale: float = 0.45,
    vt_step: float = 0.08,
    vol_shock_thr: float = 0.0,
    fee_bps: float = 5.0,
) -> dict:
    """Run exact causal simulation from start_date through latest available session AND evaluate
    the latest close's next-open pending order & full diagnostics."""
    fee = fee_bps / 10000.0
    idx = adj.index
    cols = list(adj.columns)
    col_i = {c: i for i, c in enumerate(cols)}
    spy_j, shv_j, tlt_j, gld_j = col_i['SPY'], col_i['SHV'], col_i['TLT'], col_i['GLD']
    safe_set = {shv_j, tlt_j, gld_j}

    A = feat['A']
    AO = adj_open.to_numpy(float)
    sma20 = feat['sma20']
    sma50 = feat['sma50']
    ret1 = xfeat['ret1']
    pick_safe = make_safe_picker(feat, col_i)

    t0 = idx.get_loc(pd.Timestamp(start_date))
    t1 = len(idx) - 1

    def get_ranked_all(t):
        m = elig[t] & np.isfinite(smat[t])
        c = np.flatnonzero(m)
        return [int(c[i]) for i in np.argsort(smat[t, c])[::-1]] if len(c) else []

    def cscore(t, j, spy_bull):
        mat = sl63 if spy_bull else clen90
        v = mat[t, j]
        return float(v) if np.isfinite(v) else -1e9

    def pick_champ(syms, t, spy_bull):
        if not syms:
            return None
        return max(syms, key=lambda j: cscore(t, j, spy_bull))

    def calc_vt(j_c, t):
        if vt_target <= 0 or j_c is None or t < vt_win + 2:
            return 1.0, 0.0
        p_r = np.nan_to_num(ret1[t - vt_win + 1:t + 1, j_c], 0.0)
        av = float(np.std(p_r, ddof=1) * np.sqrt(252.0))
        if not np.isfinite(av) or av <= 1e-6:
            sc = 1.0
            av = 0.0
        else:
            sc = float(np.clip(vt_target / av, vt_min_scale, 1.0))
        if vol_shock_thr > 0.0 and t >= 65:
            v5 = float(np.std(np.nan_to_num(ret1[t - 4:t + 1, j_c], 0.0), ddof=1))
            v63 = max(float(np.std(np.nan_to_num(ret1[t - 62:t + 1, j_c], 0.0), ddof=1)), 1e-6)
            if v5 / v63 > vol_shock_thr:
                sc = min(sc, 0.50)
        return sc, av

    units = {shv_j: 1.0 / A[t0, shv_j]}
    nav = np.zeros(t1 - t0 + 1)
    nav[0] = 1.0
    tot_trn = 0.0
    eq_exps = []
    log = []

    active = {}
    cooldown = {}
    cur_champ = None
    cur_safe = shv_j
    cur_vt = 1.0
    pend_tw = None
    last_exec_date = str(idx[t0].date())
    last_entry_prices: dict[int, float] = {}

    rk0 = get_ranked_all(t0)
    buy0 = [j for j in rk0 if A[t0, j] > sma20[t0, j]][:K]
    for j in buy0:
        active[j] = {'entry_t': t0 + 1}
    sb0 = A[t0, spy_j] > sma50[t0, spy_j]
    cur_champ = pick_champ(buy0, t0, sb0)
    cur_safe = pick_safe(t0)
    cur_vt, _ = calc_vt(cur_champ, t0)
    if cur_champ is None:
        tw0 = {cur_safe: 1.0}
    else:
        tw0 = {cur_champ: cur_vt}
        if 1.0 - cur_vt > 1e-4:
            tw0[cur_safe] = tw0.get(cur_safe, 0.0) + (1.0 - cur_vt)
    pend_tw = tw0
    log.append({
        'signal_date': str(idx[t0].date()),
        'exec_date': str(idx[t0 + 1].date()),
        'reason': 'init',
        'out': [],
        'in': [cols[j] for j in buy0],
        'weights': {cols[j]: round(w, 4) for j, w in tw0.items()},
    })

    next_open_order = None

    for step, t in enumerate(range(t0 + 1, t1 + 1), 1):
        if pend_tw is not None:
            eq_op = sum(u * AO[t, j] for j, u in units.items())
            aj = set(units) | set(pend_tw)
            ov = {j: units.get(j, 0.0) * AO[t, j] for j in aj}
            ea = eq_op
            tr = 0.0
            for _ in range(6):
                tr = sum(abs(ea * pend_tw.get(j, 0.0) - ov.get(j, 0.0)) for j in aj)
                ea = eq_op - tr * fee
            tot_trn += tr / max(eq_op, 1e-12)
            units = {j: (ea * w) / AO[t, j] for j, w in pend_tw.items() if w > 1e-6}
            last_exec_date = str(idx[t].date())
            last_entry_prices = {j: float(AO[t, j]) for j in pend_tw if pend_tw[j] > 1e-6}
            pend_tw = None

        eq_cl = sum(u * A[t, j] for j, u in units.items())
        nav[step] = eq_cl
        eq_exps.append(sum(u * A[t, j] for j, u in units.items() if j not in safe_set) / max(eq_cl, 1e-12))

        # Evaluate close of day t (including t == t1 to compute tomorrow's next-open action!)
        spy_bull = A[t, spy_j] > sma50[t, spy_j]
        rk_all = get_ranked_all(t)
        rk_map = {j: i + 1 for i, j in enumerate(rk_all)}
        rk_buy = [j for j in rk_all if A[t, j] > sma20[t, j]]
        safe_j = pick_safe(t)
        wl_changed = False
        rsns, outs, ins = [], [], []

        if bear_rk_thr > 0:
            for j in list(active.keys()):
                if (not spy_bull) and A[t, j] < sma20[t, j] and rk_map.get(j, 999) > bear_rk_thr:
                    active.pop(j, None)
                    outs.append(cols[j])
                    if cooldown_days > 0:
                        cooldown[j] = t + cooldown_days
                    wl_changed = True
                    rsns.append(f'bear_rk{bear_rk_thr}')

        if len(active) == K and rk_buy:
            eh = [j for j, info in active.items() if (t - info['entry_t']) >= 1]
            if eh:
                wj = min(eh, key=lambda j: smat[t, j] if np.isfinite(smat[t, j]) else -999.0)
                bi = next((c for c in rk_buy if c not in active and cooldown.get(c, -1) <= t), None)
                if bi is not None and smat[t, bi] - (smat[t, wj] if np.isfinite(smat[t, wj]) else -999.0) >= score_gap_delta:
                    active.pop(wj, None)
                    outs.append(cols[wj])
                    if cooldown_days > 0:
                        cooldown[wj] = t + cooldown_days
                    active[bi] = {'entry_t': t + 1}
                    ins.append(cols[bi])
                    wl_changed = True
                    rsns.append('score_gap')

        if len(active) < K:
            for c in rk_buy:
                if len(active) >= K:
                    break
                if c in active or cooldown.get(c, -1) > t:
                    continue
                active[c] = {'entry_t': t + 1}
                ins.append(cols[c])
                wl_changed = True
                rsns.append('fill')

        act_l = list(active.keys())
        new_champ = pick_champ(act_l, t, spy_bull) if (wl_changed or cur_champ not in active) else cur_champ
        new_vt, ann_vol_now = calc_vt(new_champ, t)
        vt_trig = bool(vt_target > 0 and abs(new_vt - cur_vt) >= vt_step)
        if vt_trig:
            rsns.append(f'vt_{new_vt:.2f}')

        need_trade = (
            (new_champ != cur_champ)
            or (new_champ is None and safe_j != cur_safe)
            or vt_trig
        )

        if t == t1:
            # Capture live diagnostics & tomorrow's pending next-open order!
            if need_trade:
                if new_champ is None:
                    tw_next = {safe_j: 1.0}
                else:
                    eff = new_vt if vt_target > 0 else 1.0
                    tw_next = {new_champ: eff}
                    if 1.0 - eff > 1e-4:
                        tw_next[safe_j] = tw_next.get(safe_j, 0.0) + (1.0 - eff)
                next_open_order = {
                    'action': 'REBALANCE',
                    'reason': '+'.join(rsns) or 'swap',
                    'watchlist_out': outs,
                    'watchlist_in': ins,
                    'target_weights': {cols[j]: round(w, 4) for j, w in tw_next.items()},
                }
            else:
                next_open_order = {
                    'action': 'HOLD',
                    'reason': 'no_trigger',
                    'watchlist_out': outs,
                    'watchlist_in': ins,
                    'target_weights': {
                        cols[j]: round((u * A[t, j]) / max(eq_cl, 1e-12), 4)
                        for j, u in units.items() if u * A[t, j] > 1e-6
                    },
                }

            # Build current holdings table & 3-stock curated watchlist table
            holdings = []
            for j, u in units.items():
                val = u * A[t, j]
                if val <= 1e-6:
                    continue
                epx = last_entry_prices.get(j, float(A[t, j]))
                holdings.append({
                    'symbol': cols[j],
                    'weight': float(val / max(eq_cl, 1e-12)),
                    'entry_date': last_exec_date,
                    'entry_open_adj': float(epx),
                    'current_close_adj': float(A[t, j]),
                    'trade_return': float(A[t, j] / max(epx, 1e-12) - 1.0),
                    'is_safe_asset': bool(j in safe_set),
                })
            holdings.sort(key=lambda r: r['weight'], reverse=True)

            watchlist = []
            for j in sorted(act_l, key=lambda x: rk_map.get(x, 999)):
                watchlist.append({
                    'symbol': cols[j],
                    'rank_1159': int(rk_map.get(j, 999)),
                    'score_1159': float(smat[t, j]) if np.isfinite(smat[t, j]) else None,
                    'slope63': float(sl63[t, j]) if np.isfinite(sl63[t, j]) else None,
                    'clenow90': float(clen90[t, j]) if np.isfinite(clen90[t, j]) else None,
                    'close': float(A[t, j]),
                    'sma20': float(sma20[t, j]),
                    'above_sma20': bool(A[t, j] > sma20[t, j]),
                    'is_champion': bool(j == cur_champ),
                })

            # Nearest challenger diagnostics
            best_challenger = next((c for c in rk_buy if c not in active and cooldown.get(c, -1) <= t), None)
            worst_wl = min(act_l, key=lambda j: smat[t, j] if np.isfinite(smat[t, j]) else -999.0) if act_l else None
            gap_now = None
            if best_challenger is not None and worst_wl is not None:
                gap_now = float(smat[t, best_challenger] - smat[t, worst_wl])

            live_diag = {
                'as_of': str(idx[t].date()),
                'spy_close': float(A[t, spy_j]),
                'spy_sma50': float(sma50[t, spy_j]),
                'bull_regime': bool(spy_bull),
                'active_selector': 'Slope63 (Bull Pure Velocity)' if spy_bull else 'Clenow90 (Bear Smooth Trend)',
                'holdings': holdings,
                'watchlist': watchlist,
                'next_open_order': next_open_order,
                'challenger': {
                    'symbol': cols[best_challenger] if best_challenger is not None else None,
                    'rank_1159': int(rk_map.get(best_challenger, 999)) if best_challenger is not None else None,
                    'score_1159': float(smat[t, best_challenger]) if best_challenger is not None else None,
                    'vs_worst_held': cols[worst_wl] if worst_wl is not None else None,
                    'score_gap': gap_now,
                    'trigger_delta': score_gap_delta,
                },
                'vt': {
                    'enabled': bool(vt_target > 0),
                    'target': vt_target,
                    'realized_vol21': float(ann_vol_now),
                    'current_scale': float(cur_vt),
                    'proposed_scale': float(new_vt),
                    'if_idle_safe_asset': cols[safe_j],
                    'vol_shock_thr': float(vol_shock_thr),
                    'vol5_over_vol63': (
                        round(
                            float(np.std(np.nan_to_num(ret1[t - 4:t + 1, new_champ], 0.0), ddof=1))
                            / max(float(np.std(np.nan_to_num(ret1[t - 62:t + 1, new_champ], 0.0), ddof=1)), 1e-6),
                            3,
                        )
                        if (new_champ is not None and t >= 65)
                        else None
                    ),
                },
            }
            break

        if need_trade:
            cur_champ = new_champ
            cur_safe = safe_j
            if vt_target > 0:
                cur_vt = new_vt
            if cur_champ is None:
                tw = {safe_j: 1.0}
            else:
                eff = cur_vt if vt_target > 0 else 1.0
                tw = {cur_champ: eff}
                if 1.0 - eff > 1e-4:
                    tw[safe_j] = tw.get(safe_j, 0.0) + (1.0 - eff)
            pend_tw = tw
            log.append({
                'signal_date': str(idx[t].date()),
                'exec_date': str(idx[t + 1].date()),
                'reason': '+'.join(rsns) or 'swap',
                'out': outs,
                'in': ins,
                'weights': {cols[j]: round(w, 4) for j, w in tw.items()},
            })

    s_nav = pd.Series(nav, index=idx[t0:t1 + 1])
    rf = adj['SHV']
    last_d = str(idx[t1].date())
    full_m = stats(s_nav, rf, start_date, last_d)
    dev_m = stats(s_nav, rf, start_date, '2024-06-28')
    val_m = stats(s_nav, rf, '2024-06-28', '2026-09-24')
    oos_sub = s_nav.loc['2026-09-24':last_d]
    oos_m = {
        'ret': float(oos_sub.iloc[-1] / oos_sub.iloc[0] - 1.0),
        'dd': float((oos_sub / oos_sub.cummax() - 1.0).min()),
    }

    yearly = {}
    for yr in range(2021, int(last_d[:4]) + 1):
        sub = s_nav.loc[f'{yr}-01-01':f'{yr}-12-31']
        if len(sub) == 0:
            continue
        prev = s_nav.loc[:sub.index[0]]
        prev_val = float(prev.iloc[-2]) if len(prev) >= 2 else float(s_nav.iloc[0])
        yearly[str(yr)] = float(sub.iloc[-1] / prev_val - 1.0)

    return {
        'nav': s_nav,
        'metrics': {
            'full': full_m,
            'dev': dev_m,
            'val': val_m,
            'oos_q4': oos_m,
            'multiple': float(s_nav.iloc[-1] / s_nav.iloc[0]),
            'turnover': float(tot_trn / max((t1 - t0) / 252.0, 1e-6)),
            'avg_equity_exp': float(np.mean(eq_exps)),
            'real_trades': len(log),
            'yearly': yearly,
        },
        'live': live_diag,
        'recent_trades': log[-12:],
    }


def compute_super_daily_live(refresh_scores: bool = False) -> dict:
    ensure_daily_scores_fresh(force=refresh_scores)
    adj, adj_open, adj_high, adj_low, member, cols, sec_map = load_pit_daily_panel()
    feat = precompute_features(adj, adj_high, adj_low, member)
    score_raw, score_lo, elig, calm = load_daily_scores_v2(adj)
    xfeat = compute_extra_daily_features(adj, adj_open, adj_high, adj_low, feat, elig)

    A = feat['A']
    sl63, _ = compute_slope_and_r2(A, 63)
    sl90, r2_90 = compute_slope_and_r2(A, 90)
    clen90 = sl90 * r2_90

    s3 = run_super_live_engine(adj, adj_open, feat, xfeat, score_raw, elig, sl63, clen90, vt_target=0.0)
    s8 = run_super_live_engine(adj, adj_open, feat, xfeat, score_raw, elig, sl63, clen90, vt_target=0.44)
    s8_shk = run_super_live_engine(adj, adj_open, feat, xfeat, score_raw, elig, sl63, clen90, vt_target=0.44, vol_shock_thr=1.8)

    # Sample weekly + daily tail since 2026-08-31 for compact dashboard charting
    idx = s3['nav'].index
    weekly_idx = list(idx[::5])
    tail_idx = list(idx[idx >= pd.Timestamp('2026-08-31')])
    curve_idx = sorted(set([idx[0]] + weekly_idx + tail_idx + [idx[-1]]))

    payload = {
        'generated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
        'as_of': str(idx[-1].date()),
        'curve_dates': [str(d.date()) for d in curve_idx],
        'strategies': {
            'SUPER3': {
                'name': 'SUPER3_BullSl63_BearCl90',
                'label': '日频极致收益冠军 (Bull Slope63 / Bear Clenow90)',
                'metrics': s3['metrics'],
                'live': s3['live'],
                'recent_trades': s3['recent_trades'],
                'curve': [round(float(s3['nav'].loc[d]), 4) for d in curve_idx],
            },
            'SUPER8_VT44': {
                'name': 'SUPER8_R3_VT44',
                'label': '日频高夏普控回撤冠军 (SUPER3 + SymVT 44%)',
                'metrics': s8['metrics'],
                'live': s8['live'],
                'recent_trades': s8['recent_trades'],
                'curve': [round(float(s8['nav'].loc[d]), 4) for d in curve_idx],
            },
            'SUPER8_VT44_SHOCK18': {
                'name': 'SUPER8_R3_VT44_SHOCK18',
                'label': '日频高夏普升级引擎 (SUPER8_VT44 + 5d/63d 1.8x 波动突刺熔断)',
                'metrics': s8_shk['metrics'],
                'live': s8_shk['live'],
                'recent_trades': s8_shk['recent_trades'],
                'curve': [round(float(s8_shk['nav'].loc[d]), 4) for d in curve_idx],
            },
        },
    }
    out_fp = DAILY_RES_DIR / 'SUPER_DAILY_LIVE.json'
    out_fp.write_text(json.dumps(payload, indent=2) + '\n')
    nav_df = pd.DataFrame({
        'SUPER3': s3['nav'],
        'SUPER8_VT44': s8['nav'],
        'SUPER8_VT44_SHOCK18': s8_shk['nav'],
    })
    nav_df.index.name = 'date'
    nav_df.to_csv(DAILY_RES_DIR / 'SUPER_DAILY_NAV.csv')
    return payload


def main():
    out = compute_super_daily_live(refresh_scores=False)
    print(f"Updated SUPER_DAILY_LIVE.json through {out['as_of']}:")
    for k, st in out['strategies'].items():
        m = st['metrics']
        lv = st['live']
        h_str = ', '.join(f"{r['symbol']} {r['weight']:.1%}" for r in lv['holdings'])
        act = lv['next_open_order']['action']
        print(
            f"  {k:12s} | 6Y CAGR {m['full']['cagr']:+.2%} / Shp {m['full']['sharpe']:.3f} / DD {m['full']['dd']:+.1%} / {m['multiple']:.1f}x "
            f"| Live: {h_str} | NextOpen: {act}"
        )


if __name__ == '__main__':
    main()
