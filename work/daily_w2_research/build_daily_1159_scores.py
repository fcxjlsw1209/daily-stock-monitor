"""Build cached daily causal 1159-core + agree_only score matrix across PIT Top-32 + Theme17 (2020-12-31 .. latest).

Uses the exact frozen multi-factor engine (outputs/monthly_stability_monitor/strategy.py)
+ Round 1159 agree_only relative-sign directional variance on EVERY trading day t,
using ONLY the point-in-time Top-32 pool known at the prior completed month-end + Theme17 ETFs.
Zero future information, zero survivorship bias.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'work/monthly_1159_data'
PANEL_DIR = DATA_DIR / 'panel'
OUT_DIR = ROOT / 'work/daily_w2_research'
OUT_DIR.mkdir(parents=True, exist_ok=True)
O = ROOT / 'outputs'
FIELDS = ('adj', 'open', 'close', 'high', 'low', 'volume')


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ranks_centered(values) -> np.ndarray:
    return pd.Series(values, dtype=float).replace([np.inf, -np.inf], np.nan).rank(pct=True).fillna(0.5).to_numpy() - 0.5


def main():
    pools_doc = json.loads((DATA_DIR / 'POOLS.json').read_text())
    panel = {}
    for k in FIELDS:
        panel[k] = pd.read_csv(PANEL_DIR / f'{k}.csv.gz', index_col=0, parse_dates=True, low_memory=False)
    panel['sectors'] = pd.read_csv(PANEL_DIR / 'sectors.csv.gz', index_col=0, parse_dates=True, low_memory=False)
    panel['member'] = pd.read_csv(PANEL_DIR / 'member.csv.gz', index_col=0, parse_dates=True, low_memory=False).astype(bool)

    etfs = list(pools_doc['theme17_etfs'])
    etf_set = set(etfs)
    pools_32 = pools_doc['pools_32']
    pool_dates = sorted(pd.Timestamp(d) for d in pools_32.keys())

    sys.path.insert(0, str(O / 'monthly_stability_monitor'))
    strategy = load_mod('daily_frozen_strategy', O / 'monthly_stability_monitor/strategy.py')

    print('Precomputing strategy.factors(panel) across full 13y daily panel...', flush=True)
    vals, eligible_df, state_s, corr, tail_df, mom, eff_df, calm_s = strategy.factors(panel)

    close = panel['adj']
    daily_vol = close.pct_change(fill_method=None).rolling(63).std()
    sectors = panel['sectors']
    idx = close.index
    cols = list(close.columns)
    col_i = {c: i for i, c in enumerate(cols)}

    t0 = idx.get_loc(pd.Timestamp('2020-12-31'))
    T = len(idx)
    N = len(cols)

    score_mat = np.full((T, N), np.nan, dtype=np.float64)
    score_lo_mat = np.full((T, N), np.nan, dtype=np.float64)
    elig_mat = np.zeros((T, N), dtype=bool)
    calm_arr = np.zeros(T, dtype=bool)
    beta_arr = np.full(T, np.nan, dtype=np.float64)

    # Start 252+ sessions earlier (from 2019-11-01) so causal rolling 12x21d slope history is warm by 2020-12-31
    t_warm = max(300, idx.get_loc(pd.Timestamp('2019-11-01')))
    p_ptr = -1
    print(f'Computing daily causal 1159-core + lower_overlap + agree_only scores for {T - t_warm} sessions ({idx[t_warm].date()} .. {idx[-1].date()})...', flush=True)
    for t in range(t_warm, T):
        day = idx[t]
        while p_ptr + 1 < len(pool_dates) and pool_dates[p_ptr + 1] <= day:
            p_ptr += 1
        if p_ptr < 0:
            p_ptr = 0
        p_key = str(pool_dates[p_ptr].date())
        ss = sorted(set(pools_32[p_key]) | etf_set)
        ss = [s for s in ss if s in col_i]
        ss_idx = [col_i[s] for s in ss]

        tab = pd.DataFrame({k: v.iloc[t][ss] for k, v in vals.items()})
        q = tab.rank(pct=True).fillna(0.5) - 0.5
        st_val = float(state_s.iloc[t])
        q['regime_cmf'] *= st_val

        rel126 = {}
        rel252 = {}
        stable = {}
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
        calm_arr[t] = is_calm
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

        base_vec = sum(parts.values()).reindex(ss).to_numpy(dtype=float)
        core_vec = parts['core'].reindex(ss).to_numpy(dtype=float)
        el = eligible_df.iloc[t][ss].to_numpy(dtype=bool)

        # Causal daily beta_t for Round 1073 lower_overlap (rolling 12 prior 21-day intervals, zero calendar anchor!)
        lo_delta = np.zeros_like(base_vec)
        if el.sum() >= 5:
            x = core_vec[el]
            y = (base_vec - core_vec)[el]
            xc = x - math.fsum(x) / len(x)
            yc = y - math.fsum(y) / len(y)
            denom = math.fsum(xc ** 2)
            beta_t = math.fsum(xc * yc) / denom if denom > 1e-12 else 0.0
            beta_arr[t] = beta_t
            prior_idx = [t - 21 * k for k in range(1, 13) if (t - 21 * k) >= 0 and np.isfinite(beta_arr[t - 21 * k])]
            if len(prior_idx) == 12:
                prior_med = float(np.median(beta_arr[prior_idx]))
                if min(beta_t, prior_med) > 0:
                    lo_delta[el] = -0.5 * min(beta_t, prior_med) * xc

        sc = base_vec.copy()

        # Layer 4b: Calm volatility-scaled long momentum (exact 1073/1159 calm guard)
        spy_vol = float(daily_vol.iloc[t]['SPY'] * math.sqrt(252))
        hist_vol = daily_vol.iloc[max(0, t - 252):t]['SPY'].to_numpy() * math.sqrt(252)
        vol_q25 = float(np.quantile(hist_vol, 0.25)) if len(hist_vol) == 252 and np.isfinite(hist_vol).all() else np.nan
        dual_calm = bool(is_calm and np.isfinite(vol_q25) and spy_vol < vol_q25)
        calm_used = False
        if is_calm and not dual_calm:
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

        # Layer 5: Round 1159 agree_only relative-sign directional variance when 63d SPY < 0
        market_64 = close['SPY'].iloc[t - 63:t + 1].to_numpy()
        spy_ret63 = float(market_64[-1] / market_64[0] - 1.0)
        if (not is_calm or calm_used) and spy_ret63 < 0:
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

        if t >= t0:
            sc_lo = sc + lo_delta
            for k_i, j in enumerate(ss_idx):
                score_mat[t, j] = sc[k_i]
                score_lo_mat[t, j] = sc_lo[k_i]
                elig_mat[t, j] = el[k_i]

    out_path = OUT_DIR / 'DAILY_1159_SCORES.npz'
    np.savez_compressed(
        out_path,
        dates=np.array([str(d.date()) for d in idx]),
        cols=np.array(cols),
        score=score_mat,
        score_lo=score_lo_mat,
        elig=elig_mat,
        calm=calm_arr,
    )
    print(f'Saved daily 1159-core + lower_overlap score cache -> {out_path} (shape={score_mat.shape})', flush=True)


if __name__ == '__main__':
    main()
