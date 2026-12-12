"""Verify prepared monthly data against archived 1159 orders and compute latest monthly signals.

Implements the exact frozen pipeline of monthly_relative_sign1159 (`agree_only`, 70.76% same-close
zero-cost historical research CAGR):
  1. Frozen 65.34% baseline (outputs/monthly_stability_monitor/strategy.py)
  2. Market states (outputs/monthly_state_rank_research/state_rank.py)
  3. Same-security 5-session episode effects (outputs/monthly_daily_episodes/episodes.py, model id=2)
  4. Annual pooled + local-linear Ridge slot when calm10/weak_narrow is active
     (outputs/monthly_local_linear70/model.py, using 5y prior monthly plain10 training cohort)
  5. Round 1073 overlap consensus (`lower_overlap`: 12m prior slope median + dual-calm guard)
  6. Round 1159 relative-sign directional variance (`agree_only`)
  7. Frozen boundary selector (budget=0.05, ceiling=5, gap=0.02)

Outputs:
  - work/monthly_1159_data/VERIFICATION_AND_SIGNALS.json
  - work/monthly_1159_data/TRACKING_SUMMARY.md
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'work/monthly_1159_data'
PANEL_DIR = DATA_DIR / 'panel'
O = ROOT / 'outputs'

FIELDS = ('adj', 'open', 'close', 'high', 'low', 'volume')


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ranks_centered(values) -> np.ndarray:
    return pd.Series(values, dtype=float).replace([np.inf, -np.inf], np.nan).rank(pct=True).fillna(0.5).to_numpy() - 0.5


def load_panel_and_pools():
    pools_doc = json.loads((DATA_DIR / 'POOLS.json').read_text())
    panel = {}
    for k in FIELDS:
        panel[k] = pd.read_csv(PANEL_DIR / f'{k}.csv.gz', index_col=0, parse_dates=True, low_memory=False)
    panel['sectors'] = pd.read_csv(PANEL_DIR / 'sectors.csv.gz', index_col=0, parse_dates=True, low_memory=False)
    panel['member'] = pd.read_csv(PANEL_DIR / 'member.csv.gz', index_col=0, parse_dates=True, low_memory=False).astype(bool)
    return panel, pools_doc


def compute_baseline_row(panel, day: pd.Timestamp, ss: list[str], etfs: list[str], strategy, state_row_fn, precomp):
    vals, eligible, state, corr, tail, mom, efficiency, calm = precomp
    tab = pd.DataFrame({k: v.loc[day, ss] for k, v in vals.items()})
    q = tab.rank(pct=True).fillna(0.5) - 0.5
    q['regime_cmf'] *= state.at[day]
    rel = {126: {}, 252: {}}
    stable = {}
    sectors = panel['sectors']
    for s in ss:
        b = None if s in etfs else strategy.FOREIGN.get(
            s, strategy.SECTOR.get(sectors.at[day, s]) if s in sectors else None
        )
        for n in rel:
            if b is None or b not in mom[n]:
                rel[n][s] = np.nan
                continue
            a_val, z_val = mom[n].at[day, s], mom[n].at[day, b]
            rel[n][s] = (1 + a_val) / (1 + z_val) - 1 if np.isfinite(a_val) and np.isfinite(z_val) and z_val > -1 else np.nan
        stable[s] = -abs(corr[b][0].at[day, s] - corr[b][1].at[day, s]) if (b is not None and b in corr) else np.nan
    extra = pd.DataFrame({
        'sector126': pd.Series(rel[126]),
        'sector252': pd.Series(rel[252]),
        'stability': pd.Series(stable),
        'tail': tail.loc[day, ss],
        'raw_momentum': mom[252].loc[day, ss],
        'path': efficiency.loc[day, ss],
    })
    rnk = extra.replace([np.inf, -np.inf], np.nan).rank(pct=True).fillna(0.5) - 0.5
    is_calm = bool(calm.at[day])
    if is_calm:
        parts = dict(
            core=0.5 * rnk.raw_momentum,
            volatility=0.2 * q.volatility,
            sector=0.0875 * (rnk.sector126 + rnk.sector252),
            path=0.05 * rnk.path,
            cmf=0.075 * q.regime_cmf,
        )
        cw = 0.5
    else:
        support = sum(q[k] * w for k, w in strategy.WEIGHTS.items() if k != 'momentum')
        budget = 0.10 if state.at[day] > 0 else 0.0
        parts = dict(
            core=0.52 * q.momentum,
            support=(1 - budget / 0.48) * support,
            industry=budget * (0.25 * rnk.sector126 + 0.5 * rnk.stability + 0.25 * rnk['tail']),
        )
        cw = 0.52
    states = state_row_fn(panel['adj'], day, ss, set(etfs))
    base_vec = sum(parts.values()).reindex(ss).to_numpy(float)
    core_vec = parts['core'].reindex(ss).to_numpy(float)
    elig_vec = eligible.loc[day, ss].to_numpy(bool)
    return {
        'baseline': base_vec,
        'core': core_vec,
        'core_weight': cw,
        'eligible': elig_vec,
        'calm': is_calm,
        'weak_narrow': bool(states['weak_narrow']),
        'states': states,
    }


def compute_episode_effects_row(panel, day: pd.Timestamp, ss: list[str], elig_vec: np.ndarray, ep, ep_precomp):
    shape, market, signal, good, vol = ep_precomp
    dates = panel['adj'].index.to_numpy(dtype='datetime64[D]')
    target = np.datetime64(day.date(), 'D')
    limit = target - np.timedelta64(1827, 'D')
    normalized = panel['adj'] * panel['open'] / panel['close']
    spy = panel['adj']['SPY'].to_numpy()
    spy_open = normalized['SPY'].to_numpy()
    config = ep.models()[2]
    effects = np.zeros(len(ss), dtype=float)
    q_shape = np.column_stack([v.loc[day, ss].to_numpy() for v in shape])
    q_market = market.loc[day].to_numpy()
    q_signal = signal.loc[day, ss].to_numpy(int)
    q_vol = vol.loc[day, ss].to_numpy()
    for j, s in enumerate(ss):
        q = dict(
            symbol=s, date=target, eligible=bool(elig_vec[j]),
            shape=q_shape[j], market=q_market, signal=int(q_signal[j]), vol=float(q_vol[j]),
        )
        if not (np.isfinite(q['shape']).all() and np.isfinite(q['market']).all() and np.isfinite(q['vol'])):
            q['eligible'] = False
        ev = {k: [] for k in ('symbol', 'dates', 'signal', 'shape', 'market', 'ends_5', 'utility_5')}
        starts = ep.anchors(signal[s].to_numpy(), good[s].to_numpy())
        for idx in starts:
            if dates[idx] < limit or dates[idx] >= target or idx + 5 >= len(dates) or dates[idx + 5] > target:
                continue
            _, utility = ep.label_path(panel['adj'][s].to_numpy(), normalized[s].to_numpy(), spy, spy_open, int(idx), 5)
            ev['symbol'].append(s)
            ev['dates'].append(dates[idx])
            ev['signal'].append(int(signal[s].iloc[idx]))
            ev['shape'].append([v[s].iloc[idx] for v in shape])
            ev['market'].append(market.iloc[idx].to_numpy())
            ev['ends_5'].append(dates[idx + 5])
            ev['utility_5'].append(utility)
        events = {k: np.asarray(v, dtype='datetime64[D]' if k in ('dates', 'ends_5') else None) for k, v in ev.items()}
        effects[j], _ = ep.estimate(events, q, config)
    return effects


def main():
    panel, pools_doc = load_panel_and_pools()
    etfs = pools_doc['theme17_etfs']
    close = panel['adj']
    daily_vol = close.pct_change(fill_method=None).rolling(63).std()

    # Load frozen repo strategy & episode modules
    sys.path.insert(0, str(O / 'monthly_stability_monitor'))
    strategy = load_mod('track_frozen_strategy', O / 'monthly_stability_monitor/strategy.py')
    sys.path.insert(0, str(O / 'monthly_state_rank_research'))
    import state_rank as sr
    sys.path.insert(0, str(O / 'monthly_daily_episodes'))
    import episodes as ep

    print('Precomputing baseline and episode factor frames across full panel...', flush=True)
    base_precomp = strategy.factors(panel)
    ep_precomp = ep.features({k: panel[k] for k in FIELDS})

    # Compute baseline & overlap slope for every archived month (2024-01 .. 2026-11) + live 2026-12-09
    all_dates = sorted(d for d in pools_doc['pools_32'] if d >= '2024-01-01')
    # Add current live snapshot as a preview date
    live_date = pools_doc['as_of']
    live_top32 = [r['symbol'] for r in pools_doc['recent_details'][live_date]['top32']]

    # First compute baseline rows and monthly slopes for 2024-01 .. 2026-11
    slope_by_period: dict[pd.Period, float] = {}
    rows_cache: dict[str, dict] = {}
    for d in all_dates:
        day = pd.Timestamp(d)
        if day not in close.index:
            print(f'Skipping {d}: not in price index')
            continue
        ss = sorted(set(pools_doc['pools_32'][d]) | set(etfs))
        b = compute_baseline_row(panel, day, ss, etfs, strategy, sr.state_row, base_precomp)
        elig = b['eligible']
        aux = b['baseline'] - b['core']
        x = b['core'][elig]
        y = aux[elig]
        centered = x - math.fsum(x) / len(x)
        denom = math.fsum(centered ** 2)
        beta = math.fsum(centered * (y - math.fsum(y) / len(y))) / denom if denom > 0 else 0.0
        slope_by_period[pd.Period(d, freq='M')] = beta
        rows_cache[d] = {'ss': ss, 'b': b, 'beta': beta}

    # Also compute for live preview date (2026-12-09)
    live_day = pd.Timestamp(live_date)
    live_ss = sorted(set(live_top32) | set(etfs))
    live_b = compute_baseline_row(panel, live_day, live_ss, etfs, strategy, sr.state_row, base_precomp)
    elig = live_b['eligible']
    aux = live_b['baseline'] - live_b['core']
    x = live_b['core'][elig]
    y = aux[elig]
    centered = x - math.fsum(x) / len(x)
    live_beta = math.fsum(centered * (y - math.fsum(y) / len(y))) / math.fsum(centered ** 2)
    rows_cache[live_date] = {'ss': live_ss, 'b': live_b, 'beta': live_beta}

    # Evaluate exact 1159 (`agree_only`) for parity dates (2026-06-30 .. 2026-08-31)
    # and all subsequent completed month-ends plus latest live preview date
    eval_dates = [d for d in sorted(rows_cache) if d >= '2026-06-30']
    archived_orders = {
        r['date']: r for r in json.loads((O / 'monthly_relative_sign1159/ORDERS.json').read_text())['agree_only']
    }
    archived_facts = {
        r['date']: r for r in json.loads((O / 'monthly_relative_sign1159/PREPARED.json').read_text())['features']
    }

    # Load local_linear70 annual model & 5-year training cache if available
    ll_cache_path = DATA_DIR / 'LOCAL_LINEAR_TRAIN.npz'
    ll_model = load_mod('track_ll_model', O / 'monthly_local_linear70/model.py') if ll_cache_path.exists() else None
    ll_builder = load_mod('track_ll_builder', DATA_DIR / 'build_local_linear_train_cache.py') if ll_cache_path.exists() else None
    ll_npz = dict(np.load(ll_cache_path)) if ll_cache_path.exists() else None
    ll_targets = {k.replace('target_', ''): ll_npz[k] for k in ll_npz if k.startswith('target_')} if ll_npz else None
    p10_frames = ll_builder.raw_frames(panel) if ll_builder else None

    outputs = []
    for d in eval_dates:
        day = pd.Timestamp(d)
        rec = rows_cache[d]
        ss = rec['ss']
        b = rec['b']
        beta = rec['beta']
        elig = b['eligible']
        calm = b['calm']
        weak = b['weak_narrow']
        cw = b['core_weight']

        # Pre-score starts at baseline; if calm10 or weak_narrow is active, apply full local_linear70 slot
        pre = b['baseline'].copy()
        ml_gate_active = calm or weak
        ml_applied = False
        if ml_gate_active and ll_model is not None and ll_npz is not None:
            p10_f, p10_mom, _ = p10_frames
            ev_X = ll_builder.plain10_row(day, ss, p10_f, p10_mom, panel['sectors'], set(etfs))
            ev_good = elig & np.isfinite(ev_X).all(axis=1)
            fc = ll_model.annual_forecasts(
                ll_npz['dates'], ll_npz['ends'], ll_npz['symbols'], ll_npz['X'],
                ll_targets, ll_npz['train_good'],
                np.array([d] * len(ss), dtype='datetime64[D]'),
                np.array(ss, dtype=str), ev_X, ev_good,
            )
            use = fc['available'] & elig & np.isfinite(fc['raw']['source_log']) & np.isfinite(fc['raw']['local_linear'])
            if use.any():
                r_pool = ranks_centered(np.where(use, fc['raw']['source_log'], np.nan))
                r_loc = ranks_centered(np.where(use, fc['raw']['local_linear'], np.nan))
                support = (b['baseline'] - b['core']) / (1.0 - cw)
                eff_rank = 0.75 * r_pool + 0.25 * r_loc
                slot_w = 0.05 if weak else 0.01
                pre[use] += slot_w * (eff_rank[use] - support[use])
                ml_applied = True

        # Layer 4: Round 1073 conflict + lower_overlap
        delta = np.zeros_like(pre)
        aux_row = b['baseline'] - b['core']
        net_row = pre - b['baseline']
        conflict = elig & (((aux_row < 0) & (net_row > 0)) | ((aux_row > 0) & (net_row < 0)))
        delta[conflict] += 0.5 * net_row[conflict]
        when = pd.Period(d, freq='M')
        prior_slopes = [slope_by_period[when - j] for j in range(12, 0, -1) if (when - j) in slope_by_period]
        prior_median = float(np.median(prior_slopes)) if len(prior_slopes) == 12 else None
        overlap_applied = False
        lower_overlap = None
        if prior_median is not None and min(beta, prior_median) > 0:
            lower_overlap = min(beta, prior_median)
            x = b['core'][elig]
            centered = x - math.fsum(x) / len(x)
            delta[elig] += -0.5 * lower_overlap * centered
            overlap_applied = True

        t = close.index.get_loc(day)
        spy_vol = float(daily_vol.iloc[t]['SPY'] * math.sqrt(252))
        hist_vol = daily_vol.iloc[max(0, t - 252):t]['SPY'].to_numpy() * math.sqrt(252)
        vol_q25 = float(np.quantile(hist_vol, 0.25)) if len(hist_vol) == 252 and np.isfinite(hist_vol).all() else np.nan
        dual_calm = bool(calm and np.isfinite(vol_q25) and spy_vol < vol_q25)
        calm_used = False
        if calm and not dual_calm:
            end_px = close.iloc[t - 42].loc[ss].to_numpy()
            orig_start = close.iloc[t - 252].loc[ss].to_numpy()
            long_start = close.iloc[t - 294].loc[ss].to_numpy()
            sigma = daily_vol.iloc[t].loc[ss].to_numpy()
            with np.errstate(invalid='ignore', divide='ignore'):
                raw = end_px / orig_start - 1.0
            finite = np.isfinite(raw)
            ready = np.isfinite(long_start[finite]) & (long_start[finite] > 0) & np.isfinite(sigma[finite]) & (sigma[finite] > 0)
            if len(ready) and ready.all():
                orig_rank = ranks_centered(np.where(finite, raw, np.nan))
                alt = np.full(len(ss), np.nan)
                alt[finite] = (end_px[finite] / long_start[finite] - 1.0) / sigma[finite]
                delta[finite] += cw * (ranks_centered(alt)[finite] - orig_rank[finite])
                calm_used = True

        score_1073 = pre + delta

        # Layer 5: Round 1159 agree_only directional variance when 63-session SPY return < 0
        score_1159 = score_1073.copy()
        market_64 = close['SPY'].iloc[t - 63:t + 1].to_numpy()
        spy_ret63 = float(market_64[-1] / market_64[0] - 1.0)
        rel_sign_active = False
        if (not calm or calm_used) and spy_ret63 < 0:
            end_px = close.iloc[t - 42].loc[ss].to_numpy()
            sigma = daily_vol.iloc[t].loc[ss].to_numpy()
            with np.errstate(divide='ignore', invalid='ignore'):
                gain = end_px / close.iloc[t - 294].loc[ss].to_numpy() - 1.0
                ordinary = gain / sigma
                domain = np.isfinite(ordinary)
                if calm:
                    domain = np.isfinite(end_px / close.iloc[t - 252].loc[ss].to_numpy() - 1.0)
            if domain.any():
                p_mat = close.iloc[t - 63:t + 1].loc[:, ss].to_numpy()[:, domain]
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
                score_1159[domain] += 0.5 * cw * (after_r - before_r)
                rel_sign_active = True

        # Layer 6: Frozen episode effects (model id=2) + boundary selector
        effects = compute_episode_effects_row(panel, day, ss, elig, ep, ep_precomp)
        source_dict = dict(
            baseline=b['baseline'][None, :],
            core=b['core'][None, :],
            core_weight=np.array([[cw]]),
            eligible=elig[None, :],
            state_calm10=np.array([calm]),
            state_weak_narrow=np.array([weak]),
        )
        chosen_idx, final_scores = ep.select_boundary(
            score_1159[None, :], elig[None, :].copy(), [ss], effects[None, :],
            source_dict, dict(budget=0.05, ceiling=5, gap=0.02),
        )
        sel = [ss[j] for j in chosen_idx[0]]
        sel_scores = [float(final_scores[0, j]) for j in chosen_idx[0]]
        order_all = sorted(np.flatnonzero(elig).tolist(), key=lambda j: (-final_scores[0, j], ss[j]))
        top6 = [{'symbol': ss[j], 'score': float(final_scores[0, j]), 'close': float(panel['close'].at[day, ss[j]])} for j in order_all[:6]]

        arch_ord = archived_orders.get(d)
        arch_fact = archived_facts.get(d)
        parity_match = (sel == arch_ord['symbols']) if arch_ord else None
        max_score_diff = (
            float(np.max(np.abs(np.array(sel_scores) - np.array(arch_ord['scores']))))
            if (arch_ord and parity_match) else None
        )
        entry = {
            'date': d,
            'is_live_preview': (d == live_date) and (d not in pools_doc['pools_32']),
            'pool_source': pools_doc['pool_sources'].get(d, 'cmc_live_snapshot'),
            'eligible_count': int(elig.sum()),
            'calm10': calm,
            'weak_narrow': weak,
            'ml_gate_active': ml_gate_active,
            'spy_vol63_ann': spy_vol,
            'spy_ret63': spy_ret63,
            'overlap_slope_current': beta,
            'overlap_slope_prior12_median': prior_median,
            'lower_overlap_applied': lower_overlap if overlap_applied else None,
            'relative_sign_1159_active': rel_sign_active,
            'selected': sel,
            'selected_scores': sel_scores,
            'top6': top6,
            'archived_1159_symbols': arch_ord['symbols'] if arch_ord else None,
            'archived_1159_exact_match': parity_match,
            'archived_1159_max_score_diff': max_score_diff,
        }
        outputs.append(entry)
        tag = f"ARCHIVED_MATCH={parity_match} (max_diff={max_score_diff})" if arch_ord else ("LIVE_PREVIEW" if d == live_date else "FORWARD")
        print(f"{d} [{tag}]: selected={sel} | calm={calm} weak={weak} rel1159={rel_sign_active} overlap={entry['lower_overlap_applied']}", flush=True)

    result = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'strategy': 'monthly_relative_sign1159 (agree_only, 70.76% same-close zero-cost historical CAGR)',
        'data_as_of': live_date,
        'evaluations': outputs,
    }
    (DATA_DIR / 'VERIFICATION_AND_SIGNALS.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')

    # Write concise human-readable markdown summary
    lines = [
        '# 月度策略 1159 (`agree_only`) 数据校验与最新信号跟踪',
        '',
        f'生成时间：{result["generated_utc"]}；数据截至：{live_date}。',
        '',
        '| 信号日期 | 类型 | 选中标的（等权 1/3） | calm10 | weak_narrow | 1159相对符号激活 | 1073重叠修正 | 历史归档一致性 |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for e in outputs:
        kind = '历史复核' if e['archived_1159_symbols'] else ('盘中/月中预览' if e['is_live_preview'] else '月末新信号')
        ov = f"{e['lower_overlap_applied']:.4f}" if e['lower_overlap_applied'] is not None else '—'
        match = '—' if e['archived_1159_exact_match'] is None else (
            f"完全一致 (Δ={e['archived_1159_max_score_diff']:.2e})" if e['archived_1159_exact_match']
            else f"差异 (归档:{e['archived_1159_symbols']})"
        )
        lines.append(f"| {e['date']} | {kind} | {', '.join(e['selected'])} | {e['calm10']} | {e['weak_narrow']} | {e['relative_sign_1159_active']} | {ov} | {match} |")
    (DATA_DIR / 'TRACKING_SUMMARY.md').write_text('\n'.join(lines) + '\n')
    print(f'Wrote {DATA_DIR / "VERIFICATION_AND_SIGNALS.json"} and TRACKING_SUMMARY.md', flush=True)


if __name__ == '__main__':
    main()
