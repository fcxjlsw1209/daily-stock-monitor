"""10.3-Year (2016-08-17 .. 2026-12-09) High-Sharpe Optimization Study on monthly_relative_sign1159.

Uses exact archived 1159 (`agree_only`) monthly selections for 2016-08-17 .. 2026-08-31 (122 months)
chained with our verified forward selections for 2026-09-30, 2026-10-30, 2026-11-30 (125 months total).

Strict chronological evaluation (ALL Next-Open + 5bps/side realistic execution):
  - Early 5.4Y : 2016-08-17 .. 2021-12-31 (2018 Q4 + 2020 COVID crash)
  - Mid   4.0Y : 2021-12-31 .. 2025-12-31 (2022 Bear + 2023-2025 Bull)
  - Dev   9.4Y : 2016-08-17 .. 2025-12-31 (Primary selection window — ZERO 2026 leakage!)
  - 2026  Pre  : 2025-12-31 .. 2026-09-24
  - 2026  OOS  : 2026-09-24 .. 2026-12-09 (Strict held-out post-cutoff stress test)
  - Full 10.3Y : 2016-08-17 .. 2026-12-09 (CAGR, Sharpe, Excess-over-SHV Sharpe, Sortino, MaxDD, Calmar)
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / 'work/monthly_1159_data/raw_prices'
OUT_DIR = ROOT / 'work/monthly_1159_optimization'
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARCH = ROOT / 'outputs/monthly_relative_sign1159'
ALIAS = {'research_equity_FB': 'META', 'BRK.B': 'BRK-B'}


def ensure_extra_symbols(symbols: list[str], cutoff='2026-12-09'):
    cutoff_ts = pd.Timestamp(cutoff)
    for s in symbols:
        p = RAW_DIR / f'{s}.csv.gz'
        if p.exists():
            df = pd.read_csv(p, index_col=0, parse_dates=True)
            if not df.empty and df.index[-1] >= cutoff_ts:
                continue
        print(f'Downloading {s} (2014-01-01 .. {cutoff})...', flush=True)
        h = yf.Ticker(s).history(start='2014-01-01', end='2026-12-10', interval='1d', auto_adjust=False, actions=True, timeout=30)
        h.index = pd.to_datetime(h.index).tz_convert('America/New_York').tz_localize(None).normalize()
        h = h.loc[:cutoff_ts]
        h = h[~h.index.duplicated(keep='last')]
        h.to_csv(p, compression='gzip')
        time.sleep(0.2)


def load_10y_data():
    orders_arch = json.loads((ARCH / 'ORDERS.json').read_text())['agree_only']
    # Extract exact 122 archived orders (2016-08-17 .. 2026-08-31)
    periods = []
    for row in orders_arch:
        periods.append({
            'date': row['date'],
            'symbols': [ALIAS.get(s, s) for s in row['symbols']],
        })
    # Append verified forward orders (2026-09-30, 2026-10-30, 2026-11-30)
    fwd = json.loads((ROOT / 'work/monthly_1159_data/VERIFICATION_AND_SIGNALS.json').read_text())['evaluations']
    for row in fwd:
        if row['date'] > '2026-08-31' and not row['is_live_preview']:
            periods.append({
                'date': row['date'],
                'symbols': list(row['selected']),
            })

    all_syms = sorted(set(s for p in periods for s in p['symbols']) | {'SPY', 'QQQ', 'GLD', 'TLT', 'SHV', 'BIL'})
    ensure_extra_symbols(all_syms)

    frames = {s: pd.read_csv(RAW_DIR / f'{s}.csv.gz', index_col=0, parse_dates=True) for s in all_syms}
    ix = frames['SPY'].index
    adj = pd.DataFrame({s: frames[s]['Adj Close'].reindex(ix) for s in all_syms}, index=ix)
    op_raw = pd.DataFrame({s: frames[s]['Open'].reindex(ix) for s in all_syms}, index=ix)
    cl_raw = pd.DataFrame({s: frames[s]['Close'].reindex(ix) for s in all_syms}, index=ix)
    adj_open = adj * op_raw / cl_raw
    rets = adj.pct_change(fill_method=None)
    sma200 = adj.rolling(200).mean()
    return periods, adj, adj_open, rets, sma200


def portfolio_vol_estimate(rets: pd.DataFrame, day: pd.Timestamp, syms: list[str], weights: np.ndarray,
                           estimator: str) -> float:
    t = rets.index.get_loc(day)
    R63 = rets.iloc[t - 62:t + 1][syms].dropna()
    if len(R63) < 20:
        return 0.25
    R21 = rets.iloc[t - 20:t + 1][syms].dropna()
    pr63 = (R63.to_numpy() @ weights)
    pr21 = (R21.to_numpy() @ weights) if len(R21) >= 10 else pr63

    if estimator == 'sym63':
        return float(np.std(pr63, ddof=1) * math.sqrt(252))
    elif estimator == 'max21_63':
        v63 = float(np.std(pr63, ddof=1) * math.sqrt(252))
        v21 = float(np.std(pr21, ddof=1) * math.sqrt(252))
        return max(v21, v63)
    elif estimator == 'ewma21':
        # Exponentially weighted std, half-life 21 trading days
        n = len(pr63)
        lam = 0.5 ** (1.0 / 21.0)
        w_e = lam ** np.arange(n - 1, -1, -1)
        w_e /= w_e.sum()
        mu = float(np.sum(w_e * pr63))
        var = float(np.sum(w_e * (pr63 - mu) ** 2))
        return math.sqrt(max(1e-12, var) * 252.0)
    elif estimator == 'downside63':
        # Downside semivolatility of portfolio returns (scaled by sqrt(2) so symmetric Gaussian matches total vol)
        neg = np.minimum(pr63, 0.0)
        dv = math.sqrt(float(np.mean(neg ** 2)) * 2.0 * 252.0)
        return max(dv, 1e-4)
    elif estimator == 'downside_max21_63':
        dv63 = math.sqrt(float(np.mean(np.minimum(pr63, 0.0) ** 2)) * 2.0 * 252.0)
        dv21 = math.sqrt(float(np.mean(np.minimum(pr21, 0.0) ** 2)) * 2.0 * 252.0)
        return max(dv21, dv63, 1e-4)
    elif estimator == 'asym_blend':
        # Blend: downside semivol + 0.5 * total vol (penalizes downside twice as hard as upside)
        v63 = float(np.std(pr63, ddof=1) * math.sqrt(252))
        dv63 = math.sqrt(float(np.mean(np.minimum(pr63, 0.0) ** 2)) * 2.0 * 252.0)
        return 0.5 * v63 + 0.5 * dv63
    else:
        raise ValueError(estimator)


def compute_base_weights(syms: list[str], rets: pd.DataFrame, day: pd.Timestamp, mode: str) -> np.ndarray:
    n = len(syms)
    if mode == 'equal':
        return np.full(n, 1.0 / n)
    elif mode == 'score_tilt':
        w = np.array([0.40, 0.35, 0.25][:n], float)
        return w / w.sum()
    elif mode == 'inv_vol63':
        t = rets.index.get_loc(day)
        vols = rets.iloc[t - 62:t + 1][syms].std(ddof=1).to_numpy(float)
        if not np.all(np.isfinite(vols) & (vols > 0)):
            return np.full(n, 1.0 / n)
        inv = 1.0 / vols
        return inv / inv.sum()
    elif mode == 'inv_vol_sqrt':
        t = rets.index.get_loc(day)
        vols = rets.iloc[t - 62:t + 1][syms].std(ddof=1).to_numpy(float)
        if not np.all(np.isfinite(vols) & (vols > 0)):
            return np.full(n, 1.0 / n)
        inv = 1.0 / np.sqrt(vols)
        return inv / inv.sum()
    elif mode == 'inv_downvol':
        t = rets.index.get_loc(day)
        R = rets.iloc[t - 62:t + 1][syms].to_numpy(float)
        dvol = np.sqrt(np.nanmean(np.minimum(R, 0.0) ** 2, axis=0))
        if not np.all(np.isfinite(dvol) & (dvol > 0)):
            return np.full(n, 1.0 / n)
        inv = 1.0 / dvol
        return inv / inv.sum()
    raise ValueError(mode)


def idle_allocation(idle_w: float, mode: str, day: pd.Timestamp, adj: pd.DataFrame, rets: pd.DataFrame, sma200: pd.DataFrame) -> dict[str, float]:
    if idle_w <= 1e-9 or mode == 'cash':
        return {}
    if mode == 'shv':
        return {'SHV': idle_w}
    if mode == 'shv_gld50':
        if bool(adj.at[day, 'GLD'] > sma200.at[day, 'GLD']):
            return {'SHV': 0.5 * idle_w, 'GLD': 0.5 * idle_w}
        return {'SHV': idle_w}
    if mode == 'def_mom':
        # Pick best risk-adj 63d performer among SHV, GLD (if >SMA200 & ret63>0), TLT (if >SMA200 & ret63>0)
        t = adj.index.get_loc(day)
        best_s, best_sc = 'SHV', -1e9
        for cand in ('SHV', 'GLD', 'TLT'):
            r63 = float(adj.iloc[t][cand] / adj.iloc[t - 63][cand] - 1.0)
            v63 = float(rets.iloc[t - 62:t + 1][cand].std(ddof=1) * math.sqrt(252))
            if cand != 'SHV':
                if not (adj.at[day, cand] > sma200.at[day, cand] and r63 > 0.02):
                    continue
            sc = r63 / max(v63, 0.01)
            if sc > best_sc:
                best_sc, best_s = sc, cand
        return {best_s: idle_w}
    raise ValueError(mode)


def simulate_10y(
    periods, adj, adj_open, rets, sma200, *,
    weight_mode: str = 'equal',
    vol_estimator: str | None = None,
    vol_target: float | None = None,
    idle_mode: str = 'cash',
    stop_mode: str | None = None,
    stop_param: float = 0.20,
    fee_bps: float = 5.0,
):
    fee = fee_bps / 10000.0
    idx = adj.index
    dates_list = [p['date'] for p in periods]
    end_dates = dates_list[1:] + [str(idx[-1].date())]

    holdings: dict[str, float] = {}
    cash = 1.0
    nav = {}
    t_first = pd.Timestamp(dates_list[0])
    nav[t_first] = 1.0
    stop_triggers = 0
    equity_exposures = []
    turnovers = []

    def next_session(d_str):
        pos = idx.get_loc(pd.Timestamp(d_str))
        return idx[pos + 1]

    for p_idx, (per, end_d) in enumerate(zip(periods, end_dates)):
        sig_d = per['date']
        day = pd.Timestamp(sig_d)
        t_exec = next_session(sig_d)
        t1 = pd.Timestamp(end_d)
        syms = per['symbols']

        w_vec = compute_base_weights(syms, rets, day, weight_mode)
        scale = 1.0
        if vol_estimator is not None and vol_target is not None:
            pvol = portfolio_vol_estimate(rets, day, syms, w_vec, vol_estimator)
            scale = min(1.0, vol_target / pvol)
        equity_exposures.append(scale)

        target_w = {s: float(w * scale) for s, w in zip(syms, w_vec)}
        idle_w = max(0.0, 1.0 - sum(target_w.values()))
        for s_def, w_def in idle_allocation(idle_w, idle_mode, day, adj, rets, sma200).items():
            target_w[s_def] = target_w.get(s_def, 0.0) + w_def

        # Execute rebalance at t_exec open
        eq_exec = cash + sum(u * float(adj_open.at[t_exec, s]) for s, u in holdings.items())
        all_s = set(holdings) | set(target_w)
        old_val = {s: holdings.get(s, 0.0) * float(adj_open.at[t_exec, s]) for s in all_s}
        eq_after = eq_exec
        for _ in range(8):
            traded = sum(abs(eq_after * target_w.get(s, 0.0) - old_val.get(s, 0.0)) for s in all_s)
            eq_after = eq_exec - traded * fee
        turnovers.append(0.5 * traded / eq_exec if eq_exec > 0 else 0.0)

        holdings = {s: (eq_after * w) / float(adj_open.at[t_exec, s]) for s, w in target_w.items() if w > 0}
        cash = eq_after * max(0.0, 1.0 - sum(target_w.values()))

        # Track per-equity stop thresholds (only for the 3 signal equities, not SHV/GLD/TLT)
        eq_syms = set(syms)
        entry_px = {s: float(adj_open.at[t_exec, s]) for s in eq_syms if s in holdings}
        peak_px = dict(entry_px)
        # Precompute vol-based stop threshold per equity if needed
        stock_stop = {}
        t_sig = rets.index.get_loc(day)
        for s in eq_syms:
            if stop_mode == 'vol_norm':
                v_d = float(rets.iloc[t_sig - 62:t_sig + 1][s].std(ddof=1))
                stock_stop[s] = min(0.25, max(0.12, stop_param * v_d * math.sqrt(21.0)))
            else:
                stock_stop[s] = stop_param

        days = idx[(idx >= t_exec) & (idx <= t1)]
        pending_stops = set()
        port_peak = eq_after
        port_braked = False
        pending_port_brake = False

        for d_cur in days:
            # Execute pending stops at today's open -> park in SHV (if idle_mode != cash) or cash
            if pending_stops:
                park_amt = 0.0
                for s in list(pending_stops):
                    if s in holdings:
                        proceeds = holdings.pop(s) * float(adj_open.at[d_cur, s]) * (1.0 - fee)
                        park_amt += proceeds
                        stop_triggers += 1
                pending_stops.clear()
                if idle_mode != 'cash' and park_amt > 0:
                    buy_amt = park_amt * (1.0 - fee)
                    holdings['SHV'] = holdings.get('SHV', 0.0) + buy_amt / float(adj_open.at[d_cur, 'SHV'])
                else:
                    cash += park_amt

            if pending_port_brake and not port_braked:
                park_amt = 0.0
                for s in list(eq_syms):
                    if s in holdings:
                        sell_u = holdings[s] * 0.5
                        holdings[s] -= sell_u
                        park_amt += sell_u * float(adj_open.at[d_cur, s]) * (1.0 - fee)
                stop_triggers += 1
                port_braked = True
                pending_port_brake = False
                if idle_mode != 'cash' and park_amt > 0:
                    holdings['SHV'] = holdings.get('SHV', 0.0) + (park_amt * (1.0 - fee)) / float(adj_open.at[d_cur, 'SHV'])
                else:
                    cash += park_amt

            eq_day = cash + sum(u * float(adj.at[d_cur, s]) for s, u in holdings.items())
            nav[d_cur] = eq_day
            if eq_day > port_peak:
                port_peak = eq_day

            if stop_mode is not None and d_cur < t1:
                if stop_mode in ('fixed', 'vol_norm'):
                    for s in list(eq_syms):
                        if s in holdings and float(adj.at[d_cur, s]) / entry_px[s] - 1.0 <= -stock_stop[s]:
                            pending_stops.add(s)
                elif stop_mode == 'trailing':
                    for s in list(eq_syms):
                        if s in holdings:
                            px_c = float(adj.at[d_cur, s])
                            if px_c > peak_px[s]:
                                peak_px[s] = px_c
                            if px_c / peak_px[s] - 1.0 <= -stock_stop[s]:
                                pending_stops.add(s)
                elif stop_mode == 'port_brake' and not port_braked:
                    if eq_day / port_peak - 1.0 <= -stop_param:
                        pending_port_brake = True

    s_nav = pd.Series(nav).sort_index()
    return s_nav, {
        'avg_equity_exposure': float(np.mean(equity_exposures)),
        'avg_monthly_turnover': float(np.mean(turnovers)),
        'stop_triggers': stop_triggers,
    }


def stats(nav: pd.Series, rf_nav: pd.Series, a: str, b: str) -> dict:
    sub = nav.loc[a:b]
    rf = rf_nav.loc[sub.index]
    norm = sub / sub.iloc[0]
    rets = norm.pct_change().dropna()
    rf_rets = (rf / rf.iloc[0]).pct_change().dropna()
    ex = rets - rf_rets
    years = (norm.index[-1] - norm.index[0]).days / 365.25
    tot = float(norm.iloc[-1] - 1.0)
    cagr = float(norm.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else tot
    vol = float(rets.std(ddof=1) * math.sqrt(252))
    sharpe = float((rets.mean() * 252) / vol) if vol > 0 else 0.0
    ex_vol = float(ex.std(ddof=1) * math.sqrt(252))
    ex_sharpe = float((ex.mean() * 252) / ex_vol) if ex_vol > 0 else 0.0
    down_std = float(np.sqrt(np.mean(np.minimum(rets.to_numpy(), 0.0) ** 2)) * math.sqrt(252))
    sortino = float((rets.mean() * 252) / down_std) if down_std > 0 else 0.0
    dd = float((norm / norm.cummax() - 1.0).min())
    calmar = float(cagr / abs(dd)) if dd < 0 else 0.0
    return dict(tot=tot, cagr=cagr, vol=vol, sharpe=sharpe, ex_sharpe=ex_sharpe, sortino=sortino, dd=dd, calmar=calmar)


def main():
    periods, adj, adj_open, rets, sma200 = load_10y_data()
    rf_nav = adj['SHV']
    print(f'Loaded 10.3Y exact 1159 schedule: {len(periods)} periods ({periods[0]["date"]} .. {periods[-1]["date"]}), {len(adj)} trading days', flush=True)

    # Check 10Y parity vs archived agree_only_next_open_cost.json
    base_nav, _ = simulate_10y(periods, adj, adj_open, rets, sma200)
    m_arch_window = stats(base_nav, rf_nav, '2016-08-17', '2026-09-24')
    print(f'Baseline 10Y parity check (2016-08-17..2026-09-24): CAGR={m_arch_window["cagr"]:.2%} (arch 67.42%), Sharpe={m_arch_window["sharpe"]:.3f} (arch 1.733), MaxDD={m_arch_window["dd"]:.2%} (arch -32.51%)\n')

    # Part 1: Systematic single-lever tests over FULL 10.3 YEARS
    experiments = [
        ('00_baseline_1159', dict()),
        # Group A: Volatility estimator comparison (all with SHV idle cash for fair apples-to-apples comparison)
        ('A1_sym63_vt35_shv', dict(vol_estimator='sym63', vol_target=0.35, idle_mode='shv')),
        ('A2_sym63_vt30_shv', dict(vol_estimator='sym63', vol_target=0.30, idle_mode='shv')),
        ('A3_max21_63_vt35_shv', dict(vol_estimator='max21_63', vol_target=0.35, idle_mode='shv')),
        ('A4_max21_63_vt30_shv', dict(vol_estimator='max21_63', vol_target=0.30, idle_mode='shv')),
        ('A5_ewma21_vt35_shv', dict(vol_estimator='ewma21', vol_target=0.35, idle_mode='shv')),
        ('A6_ewma21_vt30_shv', dict(vol_estimator='ewma21', vol_target=0.30, idle_mode='shv')),
        ('A7_down63_vt35_shv', dict(vol_estimator='downside63', vol_target=0.35, idle_mode='shv')),
        ('A8_down63_vt30_shv', dict(vol_estimator='downside63', vol_target=0.30, idle_mode='shv')),
        ('A9_downMax_vt35_shv', dict(vol_estimator='downside_max21_63', vol_target=0.35, idle_mode='shv')),
        ('A10_downMax_vt30_shv', dict(vol_estimator='downside_max21_63', vol_target=0.30, idle_mode='shv')),
        ('A11_asymBlend_vt35_shv', dict(vol_estimator='asym_blend', vol_target=0.35, idle_mode='shv')),
        # Group B: Idle cash vehicle comparison (holding VT=sym63 35% fixed)
        ('B0_sym63_vt35_cash0', dict(vol_estimator='sym63', vol_target=0.35, idle_mode='cash')),
        ('B1_sym63_vt35_shv_gld50', dict(vol_estimator='sym63', vol_target=0.35, idle_mode='shv_gld50')),
        ('B2_sym63_vt35_def_mom', dict(vol_estimator='sym63', vol_target=0.35, idle_mode='def_mom')),
        # Group C: Stop-loss designs (with SHV parking)
        ('C1_fixed_stop20_shv', dict(stop_mode='fixed', stop_param=0.20, idle_mode='shv')),
        ('C2_fixed_stop18_shv', dict(stop_mode='fixed', stop_param=0.18, idle_mode='shv')),
        ('C3_trail_stop20_shv', dict(stop_mode='trailing', stop_param=0.20, idle_mode='shv')),
        ('C4_trail_stop22_shv', dict(stop_mode='trailing', stop_param=0.22, idle_mode='shv')),
        ('C5_volnorm_stop25_shv', dict(stop_mode='vol_norm', stop_param=2.5, idle_mode='shv')),
        ('C6_port_brake15_shv', dict(stop_mode='port_brake', stop_param=0.15, idle_mode='shv')),
        # Group D: Intra-basket weighting (on top of sym63 VT35 + SHV)
        ('D1_scoreTilt_vt35_shv', dict(weight_mode='score_tilt', vol_estimator='sym63', vol_target=0.35, idle_mode='shv')),
        ('D2_invVolSqrt_vt35_shv', dict(weight_mode='inv_vol_sqrt', vol_estimator='sym63', vol_target=0.35, idle_mode='shv')),
        ('D3_invDownVol_vt35_shv', dict(weight_mode='inv_downvol', vol_estimator='sym63', vol_target=0.35, idle_mode='shv')),
    ]

    hdr = f'{"Experiment":25s} | {"Dev 16-25 CAGR":>14s} {"Shp":>5s} {"ExShp":>5s} {"DD":>7s} | {"26Pre":>7s} | {"OOS":>7s} {"DD":>7s} | {"10Y CAGR":>8s} {"Shp":>5s} {"ExShp":>5s} {"Sort":>5s} {"MaxDD":>7s} {"Calm":>5s} {"Exp":>4s}'
    print('=== PART 1: 10.3-YEAR SINGLE-LEVER SHARPE STUDY (Next-Open + 5bps/side) ===')
    print(hdr)
    print('-' * len(hdr))
    rows_out = []
    for name, kw in experiments:
        nav, info = simulate_10y(periods, adj, adj_open, rets, sma200, **kw)
        m_dev = stats(nav, rf_nav, '2016-08-17', '2025-12-31')
        m_pre = stats(nav, rf_nav, '2025-12-31', '2026-09-24')
        m_oos = stats(nav, rf_nav, '2026-09-24', '2026-12-09')
        m_all = stats(nav, rf_nav, '2016-08-17', '2026-12-09')
        print(
            f'{name:25s} | {m_dev["cagr"]:+13.2%} {m_dev["sharpe"]:5.2f} {m_dev["ex_sharpe"]:5.2f} {m_dev["dd"]:+7.2%} | '
            f'{m_pre["tot"]:+7.1%} | {m_oos["tot"]:+7.1%} {m_oos["dd"]:+7.1%} | '
            f'{m_all["cagr"]:+7.2%} {m_all["sharpe"]:5.2f} {m_all["ex_sharpe"]:5.2f} {m_all["sortino"]:5.2f} '
            f'{m_all["dd"]:+7.2%} {m_all["calmar"]:5.2f} {info["avg_equity_exposure"]*100:3.0f}%'
        )
        rows_out.append({'name': name, 'params': kw, 'info': info, 'dev_16_25': m_dev, 'pre26': m_pre, 'oos26': m_oos, 'full_10y': m_all})

    # Part 2: Clean orthogonal high-Sharpe combinations of the top mechanisms!
    combos = [
        ('E1_down63_vt35_shv_stop20', dict(vol_estimator='downside63', vol_target=0.35, idle_mode='shv', stop_mode='fixed', stop_param=0.20)),
        ('E2_down63_vt30_shv_stop20', dict(vol_estimator='downside63', vol_target=0.30, idle_mode='shv', stop_mode='fixed', stop_param=0.20)),
        ('E3_downMax_vt35_shv_stop20', dict(vol_estimator='downside_max21_63', vol_target=0.35, idle_mode='shv', stop_mode='fixed', stop_param=0.20)),
        ('E4_downMax_vt30_shv_stop20', dict(vol_estimator='downside_max21_63', vol_target=0.30, idle_mode='shv', stop_mode='fixed', stop_param=0.20)),
        ('E5_max21_63_vt35_shv_stop20', dict(vol_estimator='max21_63', vol_target=0.35, idle_mode='shv', stop_mode='fixed', stop_param=0.20)),
        ('E6_sym63_vt35_shv_stop20', dict(vol_estimator='sym63', vol_target=0.35, idle_mode='shv', stop_mode='fixed', stop_param=0.20)),
        ('E7_sym63_vt30_shv_stop20', dict(vol_estimator='sym63', vol_target=0.30, idle_mode='shv', stop_mode='fixed', stop_param=0.20)),
        ('E8_down63_vt35_shvGld_st20', dict(vol_estimator='downside63', vol_target=0.35, idle_mode='shv_gld50', stop_mode='fixed', stop_param=0.20)),
        ('E9_down63_vt35_defM_st20', dict(vol_estimator='downside63', vol_target=0.35, idle_mode='def_mom', stop_mode='fixed', stop_param=0.20)),
        ('E10_down63_vt35_shv_tr22', dict(vol_estimator='downside63', vol_target=0.35, idle_mode='shv', stop_mode='trailing', stop_param=0.22)),
        ('E11_downMax_vt35_shvGld_st20', dict(vol_estimator='downside_max21_63', vol_target=0.35, idle_mode='shv_gld50', stop_mode='fixed', stop_param=0.20)),
        ('E12_scoreTilt_down63_vt35_s20', dict(weight_mode='score_tilt', vol_estimator='downside63', vol_target=0.35, idle_mode='shv', stop_mode='fixed', stop_param=0.20)),
        ('E13_invDown_down63_vt35_s20', dict(weight_mode='inv_downvol', vol_estimator='downside63', vol_target=0.35, idle_mode='shv', stop_mode='fixed', stop_param=0.20)),
        ('E14_down63_vt32_shvGld_st20', dict(vol_estimator='downside63', vol_target=0.32, idle_mode='shv_gld50', stop_mode='fixed', stop_param=0.20)),
    ]

    print('\n=== PART 2: 10.3-YEAR HIGH-SHARPE COMBINATIONS (Next-Open + 5bps/side) ===')
    print(hdr)
    print('-' * len(hdr))
    for name, kw in combos:
        nav, info = simulate_10y(periods, adj, adj_open, rets, sma200, **kw)
        m_dev = stats(nav, rf_nav, '2016-08-17', '2025-12-31')
        m_pre = stats(nav, rf_nav, '2025-12-31', '2026-09-24')
        m_oos = stats(nav, rf_nav, '2026-09-24', '2026-12-09')
        m_all = stats(nav, rf_nav, '2016-08-17', '2026-12-09')
        print(
            f'{name:25s} | {m_dev["cagr"]:+13.2%} {m_dev["sharpe"]:5.2f} {m_dev["ex_sharpe"]:5.2f} {m_dev["dd"]:+7.2%} | '
            f'{m_pre["tot"]:+7.1%} | {m_oos["tot"]:+7.1%} {m_oos["dd"]:+7.1%} | '
            f'{m_all["cagr"]:+7.2%} {m_all["sharpe"]:5.2f} {m_all["ex_sharpe"]:5.2f} {m_all["sortino"]:5.2f} '
            f'{m_all["dd"]:+7.2%} {m_all["calmar"]:5.2f} {info["avg_equity_exposure"]*100:3.0f}%'
        )
        rows_out.append({'name': name, 'params': kw, 'info': info, 'dev_16_25': m_dev, 'pre26': m_pre, 'oos26': m_oos, 'full_10y': m_all})

    (OUT_DIR / 'STUDY_10Y_SHARPE.json').write_text(json.dumps({
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'results': rows_out,
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
