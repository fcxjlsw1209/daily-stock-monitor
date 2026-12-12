"""Comprehensive 20-Year US ETF Non-Momentum Strategy Research (2007-06 -> 2026-12).

Explores 7 distinct non-momentum (and hybrid) US ETF strategy families:
  A. Mean Reversion / Pullback (IBS, RSI-2, Weekly Laggard in Uptrend, Drawdown Rebound)
  B. Risk & Covariance Geometry (InvVol Risk Parity, Min Variance, Max Diversification, Low-Vol Anomaly, ERC)
  C. Macro & Intermarket Leading Indicators (Credit Spread HYG/IEF, Bridgewater 4-Quadrant Growth×Inflation,
     Utilities/SPY Risk-Off, VIX Regime)
  D. Valuation / Long-Term Reversal & Rate-Regime Style Rotation (3Y/5Y Contrarian, Rate-Driven VTV vs QQQ)
  E. Seasonality & Shannon's Demon (Halloween Effect, Turn-of-Month, Drift-Threshold Rebalancing Bonus)
  F. Correlation-Matrix / Systemic Crash Guard (Average Pairwise Sector Correlation Spike Detector)
  G. Orthogonal Multi-Engine Combinations (Best Non-Momentum + Momentum / Core)

Strict next-day execution (signal at close t, rebalance at close t -> returns from t+1, 5 bps one-way cost).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
CACHE_PKL = ROOT / 'work/daily_w2_research/us_etf_nonmom_ohlc.pkl'
OUT_JSON = ROOT / 'work/daily_w2_research/US_ETF_NONMOM_RESEARCH.json'
COST_1WAY = 0.0005  # 5 bps one-way for ultra-liquid US ETFs (1-2 bps spread)

TICKERS = [
    # Core & Style
    'SPY', 'QQQ', 'IWM', 'RSP', 'VTV', 'VUG', 'SDY',
    # US Sectors & Subsectors
    'XLK', 'SMH', 'IGV', 'XLV', 'XLF', 'XLE', 'XLI', 'XLY', 'XLP', 'XLU', 'XLB', 'IYR',
    # Bonds / Credit / Commodities / Gold
    'TLT', 'IEF', 'SHY', 'SHV', 'TIP', 'LQD', 'HYG', 'GLD', 'DBC',
    # Volatility Index
    '^VIX',
]


def load_data() -> dict[str, pd.DataFrame]:
    if CACHE_PKL.exists():
        data = pd.read_pickle(CACHE_PKL)
        if 'Close' in data and all(t in data['Close'].columns for t in TICKERS):
            return data

    closes, highs, lows = {}, {}, {}
    for t in TICKERS:
        for _ in range(3):
            try:
                d = yf.download(t, start='2004-01-01', auto_adjust=True, progress=False, threads=False)
                if len(d) > 100:
                    c = d['Close'].iloc[:, 0] if isinstance(d['Close'], pd.DataFrame) else d['Close']
                    h = d['High'].iloc[:, 0] if isinstance(d['High'], pd.DataFrame) else d['High']
                    l = d['Low'].iloc[:, 0] if isinstance(d['Low'], pd.DataFrame) else d['Low']
                    closes[t] = c.dropna()
                    highs[t] = h.dropna()
                    lows[t] = l.dropna()
                    break
            except Exception:
                pass
        if t not in closes:
            raise RuntimeError(f'Failed to download {t}')

    idx = closes['SPY'].index
    data = {
        'Close': pd.DataFrame(closes).reindex(idx).ffill(),
        'High': pd.DataFrame(highs).reindex(idx).ffill(),
        'Low': pd.DataFrame(lows).reindex(idx).ffill(),
    }
    pd.to_pickle(data, CACHE_PKL)
    return data


def sim_weights(close: pd.DataFrame, weights: pd.DataFrame, start: str = '2007-06-01') -> tuple[pd.Series, float, int]:
    """Simulate causal daily portfolio: weights decided at close t apply to return (t -> t+1)."""
    c = close.loc[start:].copy()
    w = weights.reindex(c.index).ffill().fillna(0.0)
    # Causal shift: position held during day t is decided at close t-1
    w_held = w.shift(1).fillna(0.0)
    # Initial entry on day 0
    w_held.iloc[0] = w.iloc[0]
    rets = c.pct_change(fill_method=None).fillna(0.0)
    # Daily turnover (one-way = 0.5 * sum(|dw|))
    dw = w_held.diff().abs().sum(axis=1).fillna(0.0)
    dw.iloc[0] = w_held.iloc[0].abs().sum()
    port_ret = (w_held * rets).sum(axis=1) - dw * COST_1WAY
    eq = (1.0 + port_ret).cumprod()
    years = (c.index[-1] - c.index[0]).days / 365.25
    annual_to = float(dw.sum() / 2.0 / years)
    rebal_days = int((dw > 0.02).sum())
    return eq, annual_to, rebal_days


def metrics_full(eq: pd.Series, annual_to: float, rebal_days: int, qqq_eq: pd.Series, mom_eq: pd.Series | None = None) -> dict:
    def sub_stats(s: pd.Series) -> dict:
        r = s.pct_change(fill_method=None).dropna()
        yrs = (s.index[-1] - s.index[0]).days / 365.25
        cagr = (s.iloc[-1] / s.iloc[0]) ** (1.0 / yrs) - 1.0 if yrs > 0 else 0.0
        vol = r.std() * np.sqrt(252)
        sh = (r.mean() * 252) / vol if vol > 1e-12 else 0.0
        dd = (s / s.cummax() - 1.0).min()
        cal = cagr / abs(dd) if abs(dd) > 1e-12 else 0.0
        return {'cagr': round(cagr * 100, 2), 'mult': round(s.iloc[-1] / s.iloc[0], 2),
                'vol': round(vol * 100, 1), 'sharpe': round(sh, 3), 'dd': round(dd * 100, 1), 'calmar': round(cal, 2)}

    def period_ret(s: pd.Series, a: str, b: str) -> float:
        sub = s.loc[a:b]
        if len(sub) < 2:
            return 0.0
        return round((sub.iloc[-1] / sub.iloc[0] - 1.0) * 100, 1)

    m19 = sub_stats(eq)
    m10 = sub_stats(eq.loc['2016-09-01':])
    r_all = eq.pct_change(fill_method=None).dropna()
    r_qqq = qqq_eq.pct_change(fill_method=None).dropna()
    corr_qqq = round(float(r_all.corr(r_qqq)), 2)
    corr_mom = round(float(r_all.corr(mom_eq.pct_change(fill_method=None).dropna())), 2) if mom_eq is not None else 0.0
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    return {
        'cagr_19y': m19['cagr'], 'mult_19y': m19['mult'], 'sharpe_19y': m19['sharpe'],
        'dd_19y': m19['dd'], 'calmar_19y': m19['calmar'], 'vol_19y': m19['vol'],
        'cagr_10y': m10['cagr'], 'sharpe_10y': m10['sharpe'], 'dd_10y': m10['dd'],
        'gfc_2008': period_ret(eq, '2007-10-09', '2009-03-09'),
        'bear_2022': period_ret(eq, '2021-12-31', '2022-12-30'),
        'crash_26q4': period_ret(eq, '2026-09-30', '2026-12-11'),
        'corr_qqq': corr_qqq, 'corr_mom': corr_mom,
        'to_yr': round(annual_to, 2), 'rebal_yr': round(rebal_days / years, 1),
    }


def make_empty_w(close: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(0.0, index=close.index, columns=close.columns)


def month_ends(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.Series(idx).groupby([idx.year, idx.month]).last().values)


def week_ends(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    iso = idx.isocalendar()
    return pd.DatetimeIndex(pd.Series(idx).groupby([iso.year.values, iso.week.values]).last().values)


def compute_rsi(s: pd.Series, period: int = 2) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    dn = (-d.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def min_var_weights(cov: np.ndarray, max_w: float = 0.50) -> np.ndarray:
    n = cov.shape[0]
    # Ledoit-Wolf style diagonal shrinkage (30% towards diagonal)
    diag = np.diag(np.diag(cov))
    cov_s = 0.7 * cov + 0.3 * diag + np.eye(n) * 1e-8
    x0 = np.ones(n) / n
    bounds = [(0.0, max_w)] * n
    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},)
    res = minimize(lambda w: float(w @ cov_s @ w), x0, method='SLSQP', bounds=bounds, constraints=cons)
    return res.x if res.success else x0


def max_div_weights(cov: np.ndarray, max_w: float = 0.50) -> np.ndarray:
    n = cov.shape[0]
    diag = np.diag(np.diag(cov))
    cov_s = 0.7 * cov + 0.3 * diag + np.eye(n) * 1e-8
    vols = np.sqrt(np.diag(cov_s))
    x0 = np.ones(n) / n
    bounds = [(0.0, max_w)] * n
    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},)
    def neg_dr(w):
        pvol = np.sqrt(max(float(w @ cov_s @ w), 1e-12))
        return -float(w @ vols) / pvol
    res = minimize(neg_dr, x0, method='SLSQP', bounds=bounds, constraints=cons)
    return res.x if res.success else x0


def erc_weights(cov: np.ndarray) -> np.ndarray:
    n = cov.shape[0]
    diag = np.diag(np.diag(cov))
    cov_s = 0.7 * cov + 0.3 * diag + np.eye(n) * 1e-8
    x0 = np.ones(n) / n
    bounds = [(0.01, 0.80)] * n
    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},)
    def obj(w):
        pv = float(w @ cov_s @ w)
        rc = w * (cov_s @ w) / max(pv, 1e-12)
        target = 1.0 / n
        return float(np.sum((rc - target) ** 2))
    res = minimize(obj, x0, method='SLSQP', bounds=bounds, constraints=cons)
    return res.x if res.success else x0


def main() -> None:
    data = load_data()
    close, high, low = data['Close'], data['High'], data['Low']
    idx = close.index
    me = set(month_ends(idx).tolist())
    we = set(week_ends(idx).tolist())
    rets = close.pct_change(fill_method=None)

    strategies: dict[str, tuple[str, pd.DataFrame]] = {}

    # === Benchmarks ===
    w_spy = make_empty_w(close); w_spy['SPY'] = 1.0
    w_qqq = make_empty_w(close); w_qqq['QQQ'] = 1.0
    w_6040 = make_empty_w(close); w_6040['SPY'] = 0.6; w_6040['IEF'] = 0.4
    strategies['BM_SPY'] = ('Benchmark', w_spy)
    strategies['BM_QQQ'] = ('Benchmark', w_qqq)
    strategies['BM_60_40'] = ('Benchmark', w_6040)

    # Reference Momentum Benchmark: ETF_LTCG_Lock (our prior momentum winner for correlation comparison)
    mom_pool = ['QQQ', 'XLK', 'SMH', 'IGV', 'XLV', 'XLE', 'GLD']
    mom_score = 0.5 * (close[mom_pool] / close[mom_pool].shift(126) - 1.0) + 0.5 * (close[mom_pool] / close[mom_pool].shift(252) - 1.0)
    w_mom_ref = make_empty_w(close)
    cur = 'QQQ'; e_dt = idx[0]; e_px = close.loc[idx[0], cur]
    for dt in idx:
        if dt >= pd.Timestamp('2007-05-01'):
            if dt in me:
                held = (dt - e_dt).days
                gain = close.loc[dt, cur] / e_px - 1.0
                if held >= 366 or gain <= -0.08:
                    best = mom_score.loc[dt].dropna().idxmax()
                    if best != cur:
                        cur = best; e_dt = dt; e_px = close.loc[dt, cur]
            w_mom_ref.loc[dt, cur] = 1.0
    strategies['REF_Mom_LTCG_Lock'] = ('Ref_Momentum', w_mom_ref)

    # =========================================================================
    # FAMILY A: MEAN REVERSION / OVERSOLD PULLBACK (NO MOMENTUM!)
    # =========================================================================
    # A1: IBS (Internal Bar Strength) Mean Reversion on QQQ (buy when IBS < 0.25, exit when IBS > 0.75, idle in SHV)
    ibs_qqq = (close['QQQ'] - low['QQQ']) / (high['QQQ'] - low['QQQ']).replace(0, np.nan)
    w_a1 = make_empty_w(close)
    in_pos = False
    for dt in idx:
        v = ibs_qqq.loc[dt]
        if not in_pos and v < 0.25:
            in_pos = True
        elif in_pos and v > 0.75:
            in_pos = False
        w_a1.loc[dt, 'QQQ' if in_pos else 'SHV'] = 1.0
    strategies['A1_IBS_QQQ_MeanRev'] = ('A_MeanReversion', w_a1)

    # A2: IBS Rotation across 6 Growth/Sector ETFs (buy the single lowest-IBS ETF if IBS < 0.20, else SHV or SPY)
    a_pool = ['QQQ', 'XLK', 'SMH', 'XLV', 'XLI', 'XLF']
    ibs_df = (close[a_pool] - low[a_pool]) / (high[a_pool] - low[a_pool]).replace(0, np.nan)
    w_a2 = make_empty_w(close)
    cur_a2 = 'SHV'
    for dt in idx:
        row = ibs_df.loc[dt].dropna()
        if cur_a2 != 'SHV' and row.get(cur_a2, 0.5) > 0.70:
            cur_a2 = 'SHV'
        if cur_a2 == 'SHV' and len(row) and row.min() < 0.15:
            cur_a2 = row.idxmin()
        w_a2.loc[dt, cur_a2] = 1.0
    strategies['A2_IBS_Sector_Sniper'] = ('A_MeanReversion', w_a2)

    # A3: RSI(2) Connors Mean Reversion on QQQ (above SMA200: buy RSI2<15 -> QQQ, exit RSI2>70 -> SHV; below SMA200: deep RSI2<5 -> QQQ)
    rsi2_qqq = compute_rsi(close['QQQ'], 2)
    sma200_qqq = close['QQQ'].rolling(200).mean()
    w_a3 = make_empty_w(close)
    in_a3 = False
    for dt in idx:
        r2, px, s2 = rsi2_qqq.loc[dt], close.loc[dt, 'QQQ'], sma200_qqq.loc[dt]
        if not in_a3:
            if (px > s2 and r2 < 15) or (px <= s2 and r2 < 5):
                in_a3 = True
        else:
            if r2 > 70:
                in_a3 = False
        w_a3.loc[dt, 'QQQ' if in_a3 else 'SHV'] = 1.0
    strategies['A3_RSI2_QQQ_MeanRev'] = ('A_MeanReversion', w_a3)

    # A4: Weekly Pullback-in-Uptrend (pure short-term contrarian: buy 2 WORST 10-day sectors that are still > SMA200)
    sec9 = ['XLK', 'SMH', 'XLV', 'XLF', 'XLE', 'XLI', 'XLY', 'XLP', 'XLU']
    ret10 = close[sec9] / close[sec9].shift(10) - 1.0
    sma200_sec = close[sec9].rolling(200).mean()
    w_a4 = make_empty_w(close)
    cur_w = {'SHV': 1.0}
    for dt in idx:
        if dt in we:
            up = [s for s in sec9 if close.loc[dt, s] > sma200_sec.loc[dt, s]]
            if len(up) >= 2:
                worst2 = ret10.loc[dt, up].nsmallest(2).index.tolist()
                cur_w = {s: 0.5 for s in worst2}
            elif len(up) == 1:
                cur_w = {up[0]: 0.5, 'SHV': 0.5}
            else:
                cur_w = {'SHV': 0.5, 'GLD': 0.5}
        for k, v in cur_w.items():
            w_a4.loc[dt, k] = v
    strategies['A4_Weekly_Pullback_Up'] = ('A_MeanReversion', w_a4)

    # A5: Monthly Contrarian Dip-Buyer in Uptrend (monthly buy 2 WORST 21-day sectors > SMA200; low turnover!)
    ret21 = close[sec9] / close[sec9].shift(21) - 1.0
    w_a5 = make_empty_w(close)
    cur_w = {'SHV': 1.0}
    for dt in idx:
        if dt in me:
            up = [s for s in sec9 if close.loc[dt, s] > sma200_sec.loc[dt, s]]
            if len(up) >= 2:
                worst2 = ret21.loc[dt, up].nsmallest(2).index.tolist()
                cur_w = {s: 0.5 for s in worst2}
            elif len(up) == 1:
                cur_w = {up[0]: 0.5, 'GLD': 0.5}
            else:
                cur_w = {'SHV': 0.5, 'GLD': 0.5}
        for k, v in cur_w.items():
            w_a5.loc[dt, k] = v
    strategies['A5_Monthly_Dip_Up'] = ('A_MeanReversion', w_a5)

    # =========================================================================
    # FAMILY B: RISK & COVARIANCE GEOMETRY (ZERO MOMENTUM!)
    # =========================================================================
    rp_assets = ['QQQ', 'SPY', 'TLT', 'IEF', 'GLD', 'DBC']
    vol63 = rets.rolling(63).std() * np.sqrt(252)

    # B1: Classic Inverse-Vol Risk Parity (Multi-Asset, Monthly)
    w_b1 = make_empty_w(close)
    cur_w = {a: 1.0 / len(rp_assets) for a in rp_assets}
    for dt in idx:
        if dt in me:
            vs = vol63.loc[dt, rp_assets].dropna()
            if len(vs) == len(rp_assets):
                iv = 1.0 / vs.clip(lower=0.03)
                iv = iv / iv.sum()
                cur_w = iv.to_dict()
        for k, v in cur_w.items():
            w_b1.loc[dt, k] = v
    strategies['B1_InvVol_RiskParity'] = ('B_RiskGeometry', w_b1)

    # B2: Exact Equal Risk Contribution (ERC) on Growth+Hedge (QQQ, XLK, XLV, TLT, GLD)
    erc_pool = ['QQQ', 'XLK', 'XLV', 'TLT', 'GLD']
    w_b2 = make_empty_w(close)
    cur_w = {a: 0.2 for a in erc_pool}
    for i, dt in enumerate(idx):
        if dt in me and i >= 126:
            cov = rets[erc_pool].iloc[i - 126:i].cov().values * 252
            if np.isfinite(cov).all():
                ws = erc_weights(cov)
                cur_w = dict(zip(erc_pool, ws))
        for k, v in cur_w.items():
            w_b2.loc[dt, k] = v
    strategies['B2_ERC_GrowthHedge'] = ('B_RiskGeometry', w_b2)

    # B3: Minimum Variance Portfolio (US Sectors + GLD + TLT, Monthly)
    mv_pool = ['QQQ', 'XLK', 'XLV', 'XLP', 'XLU', 'XLE', 'XLI', 'GLD', 'TLT']
    w_b3 = make_empty_w(close)
    cur_w = {a: 1.0 / len(mv_pool) for a in mv_pool}
    for i, dt in enumerate(idx):
        if dt in me and i >= 126:
            cov = rets[mv_pool].iloc[i - 126:i].cov().values * 252
            if np.isfinite(cov).all():
                ws = min_var_weights(cov, max_w=0.35)
                cur_w = dict(zip(mv_pool, ws))
        for k, v in cur_w.items():
            w_b3.loc[dt, k] = v
    strategies['B3_MinVar_MultiAsset'] = ('B_RiskGeometry', w_b3)

    # B4: Maximum Diversification Portfolio (MDP) on Equity+Gold+Bonds+Commodities
    mdp_pool = ['QQQ', 'SMH', 'XLV', 'XLE', 'XLU', 'GLD', 'TLT', 'DBC']
    w_b4 = make_empty_w(close)
    cur_w = {a: 1.0 / len(mdp_pool) for a in mdp_pool}
    for i, dt in enumerate(idx):
        if dt in me and i >= 126:
            cov = rets[mdp_pool].iloc[i - 126:i].cov().values * 252
            if np.isfinite(cov).all():
                ws = max_div_weights(cov, max_w=0.35)
                cur_w = dict(zip(mdp_pool, ws))
        for k, v in cur_w.items():
            w_b4.loc[dt, k] = v
    strategies['B4_MaxDiversification'] = ('B_RiskGeometry', w_b4)

    # B5: Low-Volatility Sector Anomaly (Bottom 3 lowest 63d-vol sectors among all 10 sectors)
    sec10 = ['XLK', 'XLV', 'XLF', 'XLE', 'XLI', 'XLY', 'XLP', 'XLU', 'XLB', 'IYR']
    w_b5 = make_empty_w(close)
    cur_w = {'XLP': 1/3, 'XLU': 1/3, 'XLV': 1/3}
    for dt in idx:
        if dt in me:
            lv = vol63.loc[dt, sec10].dropna().nsmallest(3).index.tolist()
            if len(lv) == 3:
                cur_w = {s: 1.0 / 3.0 for s in lv}
        for k, v in cur_w.items():
            w_b5.loc[dt, k] = v
    strategies['B5_LowVol_Top3_Sectors'] = ('B_RiskGeometry', w_b5)

    # =========================================================================
    # FAMILY C: MACRO REGIME & INTERMARKET LEADING INDICATORS (ZERO SELF-MOMENTUM!)
    # =========================================================================
    # C1: Credit Spread Leading Indicator (HYG / IEF ratio vs its 63d & 126d MA -> QQQ/XLK vs GLD/SHV)
    cred = close['HYG'] / close['IEF']
    cred_ma = cred.rolling(63).mean()
    w_c1 = make_empty_w(close)
    cur_c1 = 'QQQ'
    for dt in idx:
        if pd.notna(cred_ma.loc[dt]):
            if cred.loc[dt] > cred_ma.loc[dt] * 1.005:
                cur_c1 = 'QQQ'
            elif cred.loc[dt] < cred_ma.loc[dt] * 0.995:
                cur_c1 = 'DEF'
        if cur_c1 == 'QQQ':
            w_c1.loc[dt, 'QQQ'] = 0.5; w_c1.loc[dt, 'XLK'] = 0.5
        else:
            w_c1.loc[dt, 'GLD'] = 0.5; w_c1.loc[dt, 'SHV'] = 0.5
    strategies['C1_CreditSpread_HYG_IEF'] = ('C_MacroRegime', w_c1)

    # C2: Bridgewater 4-Quadrant Growth × Inflation Clock (Monthly)
    # Growth signal = XLY/XLP vs 126d MA + HYG/IEF vs 126d MA
    # Inflation signal = TIP/IEF vs 126d MA (breakeven inflation!) + DBC/TLT vs 126d MA
    g_sig = ((close['XLY'] / close['XLP']) > (close['XLY'] / close['XLP']).rolling(126).mean()).astype(int) + \
            ((close['HYG'] / close['IEF']) > (close['HYG'] / close['IEF']).rolling(126).mean()).astype(int)
    inf_sig = ((close['TIP'] / close['IEF']) > (close['TIP'] / close['IEF']).rolling(126).mean()).astype(int) + \
              ((close['DBC'] / close['TLT']) > (close['DBC'] / close['TLT']).rolling(126).mean()).astype(int)
    w_c2 = make_empty_w(close)
    cur_w = {'QQQ': 0.5, 'GLD': 0.5}
    for dt in idx:
        if dt in me:
            g_up = g_sig.loc[dt] >= 1
            inf_up = inf_sig.loc[dt] >= 2  # clear inflation pressure
            if g_up and not inf_up:      # Goldilocks
                cur_w = {'QQQ': 0.5, 'XLK': 0.5}
            elif g_up and inf_up:        # Reflation
                cur_w = {'XLK': 0.34, 'XLE': 0.33, 'GLD': 0.33}
            elif (not g_up) and inf_up:  # Stagflation (2022, 2026!)
                cur_w = {'GLD': 0.4, 'XLE': 0.3, 'SHV': 0.3}
            else:                        # Deflation / Recession (2008, 2020)
                cur_w = {'TLT': 0.4, 'GLD': 0.3, 'XLV': 0.3}
        for k, v in cur_w.items():
            w_c2.loc[dt, k] = v
    strategies['C2_Macro_4Quadrant_Clock'] = ('C_MacroRegime', w_c2)

    # C3: Utilities/SPY Macro Risk-Off Indicator (Gayed signal: XLU/SPY rising over 21d -> defensive!)
    xlu_spy = close['XLU'] / close['SPY']
    xlu_ma = xlu_spy.rolling(42).mean()
    w_c3 = make_empty_w(close)
    cur_w = {'QQQ': 1.0}
    for dt in idx:
        if dt in we and pd.notna(xlu_ma.loc[dt]):
            if xlu_spy.loc[dt] < xlu_ma.loc[dt]:
                cur_w = {'QQQ': 0.5, 'XLK': 0.5}
            else:
                cur_w = {'GLD': 0.4, 'TLT': 0.3, 'SHV': 0.3}
        for k, v in cur_w.items():
            w_c3.loc[dt, k] = v
    strategies['C3_Utilities_RiskOnOff'] = ('C_MacroRegime', w_c3)

    # C4: Pure VIX Volatility Regime (NO price trend at all! VIX < 18 -> Tech/Semis, 18-28 -> QQQ/XLV/GLD, > 28 -> GLD/SHV/TLT)
    vix = close['^VIX']
    vix_ma5 = vix.rolling(5).mean()
    w_c4 = make_empty_w(close)
    state_v = 'MID'
    for dt in idx:
        v = vix_ma5.loc[dt]
        if pd.notna(v):
            if v < 17:
                state_v = 'CALM'
            elif v > 27:
                state_v = 'PANIC'
            elif 19 < v < 25:
                state_v = 'MID'
        if state_v == 'CALM':
            w_c4.loc[dt, 'XLK'] = 0.5; w_c4.loc[dt, 'SMH'] = 0.5
        elif state_v == 'MID':
            w_c4.loc[dt, 'QQQ'] = 0.5; w_c4.loc[dt, 'XLV'] = 0.25; w_c4.loc[dt, 'GLD'] = 0.25
        else:
            w_c4.loc[dt, 'GLD'] = 0.5; w_c4.loc[dt, 'SHV'] = 0.5
    strategies['C4_VIX_Regime_Switch'] = ('C_MacroRegime', w_c4)

    # =========================================================================
    # FAMILY D: VALUATION PROXY / LONG-TERM REVERSAL / RATE-DRIVEN STYLE
    # =========================================================================
    # D1: De Bondt & Thaler 3-Year Long-Term Reversal (Quarterly buy 3 WORST 3-year US sectors)
    ret3y = close[sec10] / close[sec10].shift(756) - 1.0
    w_d1 = make_empty_w(close)
    cur_w = {'SPY': 1.0}
    for dt in idx:
        if dt in me and dt.month in (3, 6, 9, 12):
            row = ret3y.loc[dt].dropna()
            if len(row) >= 3:
                w3 = row.nsmallest(3).index.tolist()
                cur_w = {s: 1.0 / 3.0 for s in w3}
        for k, v in cur_w.items():
            w_d1.loc[dt, k] = v
    strategies['D1_3Y_LongTerm_Reversal'] = ('D_Valuation_Style', w_d1)

    # D2: Interest-Rate Regime Style Switch (Falling yields = TLT > SMA126 -> Growth QQQ/XLK; Rising yields -> Value VTV/XLE/GLD)
    tlt_ma = close['TLT'].rolling(126).mean()
    w_d2 = make_empty_w(close)
    cur_w = {'QQQ': 0.5, 'VTV': 0.5}
    for dt in idx:
        if dt in me and pd.notna(tlt_ma.loc[dt]):
            if close.loc[dt, 'TLT'] > tlt_ma.loc[dt]:
                cur_w = {'QQQ': 0.5, 'XLK': 0.5}  # Falling yields -> Long-duration Growth
            else:
                cur_w = {'VTV': 0.4, 'XLE': 0.3, 'GLD': 0.3}  # Rising yields -> Value + Real Assets
        for k, v in cur_w.items():
            w_d2.loc[dt, k] = v
    strategies['D2_RateRegime_GrowthVal'] = ('D_Valuation_Style', w_d2)

    # =========================================================================
    # FAMILY E: SEASONALITY & SHANNON'S DEMON (REBALANCING BONUS)
    # =========================================================================
    # E1: Halloween / Sell-in-May (Nov-Apr: XLK/SMH; May-Oct: XLV/GLD/IEF)
    w_e1 = make_empty_w(close)
    for dt in idx:
        if dt.month in (11, 12, 1, 2, 3, 4):
            w_e1.loc[dt, 'XLK'] = 0.5; w_e1.loc[dt, 'SMH'] = 0.5
        else:
            w_e1.loc[dt, 'XLV'] = 0.4; w_e1.loc[dt, 'GLD'] = 0.3; w_e1.loc[dt, 'IEF'] = 0.3
    strategies['E1_Halloween_Seasonal'] = ('E_Season_Rebal', w_e1)

    # E2: Turn-of-Month Anomaly (Last 4 trading days + First 3 trading days of month in QQQ/SMH, rest SHV)
    w_e2 = make_empty_w(close)
    # Precompute day-of-month rank from start & end
    s_idx = pd.Series(np.arange(len(idx)), index=idx)
    grp = s_idx.groupby([idx.year, idx.month])
    rank_start = grp.cumcount()  # 0, 1, 2...
    rank_end = grp.cumcount(ascending=False)  # ...2, 1, 0
    tom_mask = (rank_start <= 2) | (rank_end <= 3)
    for dt in idx:
        if tom_mask.loc[dt]:
            w_e2.loc[dt, 'QQQ'] = 0.5; w_e2.loc[dt, 'SMH'] = 0.5
        else:
            w_e2.loc[dt, 'SHV'] = 1.0
    strategies['E2_TurnOfMonth_QQQ_SMH'] = ('E_Season_Rebal', w_e2)

    # E3: Shannon's Demon / Structural Permanent Barbell (55% XLK/SMH + 30% GLD + 15% TLT, Quarterly Rebal — ZERO Timing!)
    w_e3 = make_empty_w(close)
    for dt in idx:
        w_e3.loc[dt, 'XLK'] = 0.30; w_e3.loc[dt, 'SMH'] = 0.25; w_e3.loc[dt, 'GLD'] = 0.30; w_e3.loc[dt, 'TLT'] = 0.15
    strategies['E3_Barbell_TechGoldTLT'] = ('E_Season_Rebal', w_e3)

    # E4: Tax-Friendly Growth-Gold-Health Barbell (50% XLK/SMH + 25% GLD + 25% XLV, Semi-Annual)
    w_e4 = make_empty_w(close)
    for dt in idx:
        w_e4.loc[dt, 'XLK'] = 0.25; w_e4.loc[dt, 'SMH'] = 0.25; w_e4.loc[dt, 'GLD'] = 0.25; w_e4.loc[dt, 'XLV'] = 0.25
    strategies['E4_Permanent_TechGoldHC'] = ('E_Season_Rebal', w_e4)

    # =========================================================================
    # FAMILY F: CORRELATION MATRIX / SYSTEMIC CRASH GUARD (ZERO MOMENTUM!)
    # =========================================================================
    # F1: Average Pairwise Correlation Spike Guard across 9 Sectors (when avg corr > 0.72 -> systemic panic -> GLD/SHV)
    avg_corr = pd.Series(index=idx, dtype=float)
    r_sec = rets[sec9].values
    for i in range(42, len(idx)):
        sub = r_sec[i - 42:i]
        if np.isfinite(sub).all():
            cm = np.corrcoef(sub, rowvar=False)
            n = cm.shape[0]
            avg_corr.iloc[i] = (cm.sum() - n) / (n * (n - 1))
    w_f1 = make_empty_w(close)
    panic = False
    for dt in idx:
        cval = avg_corr.loc[dt]
        if pd.notna(cval):
            if cval > 0.74:
                panic = True
            elif cval < 0.62:
                panic = False
        if panic:
            w_f1.loc[dt, 'GLD'] = 0.5; w_f1.loc[dt, 'SHV'] = 0.5
        else:
            w_f1.loc[dt, 'XLK'] = 0.5; w_f1.loc[dt, 'SMH'] = 0.5
    strategies['F1_CorrSpike_CrashGuard'] = ('F_CorrMatrix', w_f1)

    # F2: Macro Credit + Correlation Dual-Shield (Pure Risk-On/Off with ZERO price momentum!)
    w_f2 = make_empty_w(close)
    for dt in idx:
        cval = avg_corr.loc[dt]
        cr_bad = pd.notna(cred_ma.loc[dt]) and (cred.loc[dt] < cred_ma.loc[dt] * 0.995)
        co_bad = pd.notna(cval) and (cval > 0.72)
        if cr_bad and co_bad:
            w_f2.loc[dt, 'GLD'] = 0.5; w_f2.loc[dt, 'SHV'] = 0.5
        elif cr_bad or co_bad:
            w_f2.loc[dt, 'QQQ'] = 0.35; w_f2.loc[dt, 'XLV'] = 0.25; w_f2.loc[dt, 'GLD'] = 0.40
        else:
            w_f2.loc[dt, 'XLK'] = 0.5; w_f2.loc[dt, 'SMH'] = 0.5
    strategies['F2_Credit_Corr_DualShield'] = ('F_CorrMatrix', w_f2)

    # =========================================================================
    # RUN ALL SINGLE STRATEGIES
    # =========================================================================
    eq_map: dict[str, pd.Series] = {}
    to_map: dict[str, float] = {}
    rb_map: dict[str, int] = {}

    for name, (fam, wdf) in strategies.items():
        eq, to, rb = sim_weights(close, wdf, '2007-06-01')
        eq_map[name] = eq; to_map[name] = to; rb_map[name] = rb

    # =========================================================================
    # FAMILY G: ORTHOGONAL BLENDS (NON-MOMENTUM + NON-MOMENTUM & + MOMENTUM)
    # =========================================================================
    blends = {
        'G1_NonMom_Macro+IBS+Barbell': (0.35 * strategies['C2_Macro_4Quadrant_Clock'][1] +
                                        0.30 * strategies['A1_IBS_QQQ_MeanRev'][1] +
                                        0.35 * strategies['E3_Barbell_TechGoldTLT'][1]),
        'G2_NonMom_CreditCorr+IBS':    (0.55 * strategies['F2_Credit_Corr_DualShield'][1] +
                                        0.45 * strategies['A1_IBS_QQQ_MeanRev'][1]),
        'G3_Hybrid_50Mom_50NonMom':    (0.50 * strategies['REF_Mom_LTCG_Lock'][1] +
                                        0.25 * strategies['F2_Credit_Corr_DualShield'][1] +
                                        0.25 * strategies['A1_IBS_QQQ_MeanRev'][1]),
        'G4_Hybrid_50Mom_50Barbell':   (0.50 * strategies['REF_Mom_LTCG_Lock'][1] +
                                        0.50 * strategies['E4_Permanent_TechGoldHC'][1]),
        'G5_Hybrid_50Mom_50Macro4Q':   (0.50 * strategies['REF_Mom_LTCG_Lock'][1] +
                                        0.50 * strategies['C2_Macro_4Quadrant_Clock'][1]),
    }
    for name, wdf in blends.items():
        strategies[name] = ('G_Orthogonal_Blend', wdf)
        eq, to, rb = sim_weights(close, wdf, '2007-06-01')
        eq_map[name] = eq; to_map[name] = to; rb_map[name] = rb

    qqq_eq = eq_map['BM_QQQ']
    mom_eq = eq_map['REF_Mom_LTCG_Lock']

    rows = []
    print(f'{"Strategy":28s} | {"Fam":16s} | {"19.5Y":>6s} | {"10.3Y":>6s} | {"Sh19":>5s} | {"DD19":>6s} | {"2008":>6s} | {"2022":>6s} | {"26Q4":>6s} | {"cQQQ":>4s} | {"cMom":>4s} | {"TO/y":>5s}')
    print('-' * 126)
    for name, (fam, _) in strategies.items():
        m = metrics_full(eq_map[name], to_map[name], rb_map[name], qqq_eq, mom_eq)
        m['name'] = name; m['family'] = fam
        rows.append(m)
        print(f'{name:28s} | {fam:16s} | {m["cagr_19y"]:5.2f}% | {m["cagr_10y"]:5.2f}% | {m["sharpe_19y"]:5.2f} | {m["dd_19y"]:5.1f}% | {m["gfc_2008"]:+5.1f}% | {m["bear_2022"]:+5.1f}% | {m["crash_26q4"]:+5.1f}% | {m["corr_qqq"]:4.2f} | {m["corr_mom"]:4.2f} | {m["to_yr"]:5.1f}')

    OUT_JSON.write_text(json.dumps(rows, indent=2))
    print(f'\nSaved -> {OUT_JSON}')


if __name__ == '__main__':
    main()
