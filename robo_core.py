# -*- coding: utf-8 -*-
"""Robo-Advisor project core: TEJ data, feature engineering, ML, MPT, BL and walk-forward backtest."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

TRADING_DAYS = 252
FEATURE_NAMES = [
    "momentum_5", "momentum_20", "momentum_60", "momentum_120",
    "volatility_20", "volatility_60", "downside_vol_60",
    "drawdown_60", "sharpe_60", "relative_momentum_60", "market_corr_60",
]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def config_hash(config: dict, data_hash: str) -> str:
    payload = json.dumps({"config": config, "data_hash": data_hash}, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_teJ_long(path_or_buffer) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the normalized TEJ long CSV. Returns (returns, prices, raw)."""
    raw = pd.read_csv(path_or_buffer, encoding="utf-8-sig")
    raw.columns = [str(c).strip() for c in raw.columns]
    date_col = next((c for c in ["交易日期", "年月日", "日期", "date"] if c in raw.columns), None)
    ticker_col = next((c for c in ["ETF代碼", "證券代碼", "資產代碼", "ticker"] if c in raw.columns), None)
    ret_col = next((c for c in ["報酬率(小數)", "TEJ報酬率(%)", "報酬率％", "報酬率%", "return"] if c in raw.columns), None)
    price_col = next((c for c in ["收盤價(元)", "調整後收盤價", "收盤價", "close", "price"] if c in raw.columns), None)
    if not date_col or not ticker_col or not ret_col:
        raise ValueError("TEJ 長表至少需要交易日期、ETF代碼及報酬率欄位。")
    raw[date_col] = pd.to_datetime(raw[date_col].astype(str).str.replace(r"\.0$", "", regex=True), errors="coerce")
    raw[ticker_col] = raw[ticker_col].astype(str).str.strip()
    raw[ret_col] = pd.to_numeric(raw[ret_col], errors="coerce")
    # The normalized export contains decimal returns; a percentage field is converted to decimal.
    if ret_col != "報酬率(小數)":
        raw[ret_col] = raw[ret_col] / 100.0
    if price_col:
        raw[price_col] = pd.to_numeric(raw[price_col], errors="coerce")
    raw = raw.dropna(subset=[date_col, ticker_col, ret_col]).sort_values([date_col, ticker_col])
    raw = raw.drop_duplicates([date_col, ticker_col], keep="last")
    returns = raw.pivot(index=date_col, columns=ticker_col, values=ret_col).sort_index()
    prices = raw.pivot(index=date_col, columns=ticker_col, values=price_col).sort_index() if price_col else pd.DataFrame(index=returns.index)
    # Use only common observations for a multi-asset covariance matrix; do not fill pre-inception dates with zero.
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    prices = prices.reindex(index=returns.index, columns=returns.columns)
    returns.columns.name = None
    prices.columns.name = None
    return returns.astype(float), prices.astype(float), raw


def load_risk_free(path_or_buffer) -> pd.Series:
    raw = pd.read_csv(path_or_buffer, encoding="utf-8-sig")
    raw.columns = [str(c).strip() for c in raw.columns]
    if "month" in raw.columns:
        month = raw["month"].astype(str).str.extract(r"(\d{4})M(\d{1,2})")
        dates = pd.to_datetime(month[0] + "-" + month[1].str.zfill(2) + "-01", errors="coerce") + pd.offsets.MonthEnd(0)
    else:
        dcol = next((c for c in ["date", "日期", "年月日"] if c in raw.columns), raw.columns[0])
        dates = pd.to_datetime(raw[dcol], errors="coerce")
    if "risk_free_rate_decimal" in raw.columns:
        rate = pd.to_numeric(raw["risk_free_rate_decimal"], errors="coerce")
    elif "risk_free_rate_percent" in raw.columns:
        rate = pd.to_numeric(raw["risk_free_rate_percent"], errors="coerce") / 100.0
    else:
        rcol = next((c for c in raw.columns if "31-90天" in c or "rf" in c.lower() or "利率" in c), None)
        if not rcol:
            raise ValueError("無法辨識無風險利率欄位。")
        rate = pd.to_numeric(raw[rcol], errors="coerce") / 100.0
    out = pd.Series(rate.values, index=dates, name="rf").dropna().sort_index()
    return out[~out.index.duplicated(keep="last")]


def align_risk_free(index: pd.DatetimeIndex, rf_monthly: Optional[pd.Series], fallback: float = 0.015) -> pd.Series:
    if rf_monthly is None or rf_monthly.empty:
        return pd.Series(float(fallback), index=index, name="rf")
    aligned = rf_monthly.reindex(index, method="ffill")
    # For periods before the first published monthly observation, use the explicit fallback rather than look-ahead filling.
    aligned = aligned.fillna(float(fallback))
    return aligned.astype(float)


def feature_and_target_data(returns: pd.DataFrame, horizon: int = 20) -> Dict[str, dict]:
    benchmark = returns.mean(axis=1)
    store = {}
    for ticker in returns.columns:
        r = returns[ticker].astype(float)
        wealth = (1.0 + r).cumprod()
        mom = {w: (1.0 + r).rolling(w).apply(np.prod, raw=True) - 1.0 for w in [5, 20, 60, 120]}
        vol20 = r.rolling(20).std(ddof=1) * np.sqrt(TRADING_DAYS)
        vol60 = r.rolling(60).std(ddof=1) * np.sqrt(TRADING_DAYS)
        downside = r.clip(upper=0).pow(2).rolling(60).mean().pow(0.5) * np.sqrt(TRADING_DAYS)
        drawdown = wealth / wealth.rolling(60, min_periods=1).max() - 1.0
        sharpe60 = (r.rolling(60).mean() * TRADING_DAYS) / (r.rolling(60).std(ddof=1) * np.sqrt(TRADING_DAYS)).replace(0, np.nan)
        market_mom60 = (1.0 + benchmark).rolling(60).apply(np.prod, raw=True) - 1.0
        rel_mom = mom[60] - market_mom60
        corr = r.rolling(60).corr(benchmark)
        X = pd.DataFrame({
            "momentum_5": mom[5], "momentum_20": mom[20], "momentum_60": mom[60], "momentum_120": mom[120],
            "volatility_20": vol20, "volatility_60": vol60, "downside_vol_60": downside,
            "drawdown_60": drawdown, "sharpe_60": sharpe60,
            "relative_momentum_60": rel_mom, "market_corr_60": corr,
        }, index=returns.index)
        y = pd.Series(np.nan, index=returns.index, dtype=float)
        maturity_pos = np.full(len(returns), -1, dtype=int)
        vals = r.to_numpy()
        for i in range(len(vals) - horizon):
            y.iloc[i] = np.prod(1.0 + vals[i + 1:i + horizon + 1]) - 1.0
            maturity_pos[i] = i + horizon
        store[ticker] = {"X": X, "y": y, "maturity_pos": maturity_pos}
    return store


def annualize_horizon_return(ret_h: float, horizon: int) -> float:
    # Linear annualization followed by smooth tanh shrinkage prevents short-horizon
    # estimation noise from producing extreme annualized views while preserving rank order.
    safe = float(np.clip(ret_h, -0.90, 2.0))
    raw_annual = safe * TRADING_DAYS / horizon
    limit = 0.30
    return float(limit * np.tanh(raw_annual / limit))


def train_ai_views(
    returns: pd.DataFrame,
    feature_store: Dict[str, dict],
    formation_pos: int,
    training_window: int = 504,
    horizon: int = 20,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Train RF + HistGradientBoosting per ETF, calibrate on chronological validation, return annualized views and Omega."""
    rows, q_values, omega_values = [], [], []
    formation_date = returns.index[formation_pos]
    start_pos = max(0, formation_pos - training_window + 1)
    for j, ticker in enumerate(returns.columns):
        Xall = feature_store[ticker]["X"]
        yall = feature_store[ticker]["y"]
        maturity = feature_store[ticker]["maturity_pos"]
        current_x = Xall.iloc[[formation_pos]].replace([np.inf, -np.inf], np.nan)
        if current_x.isna().any(axis=None):
            # A small fallback to keep the strategy operational when features are not yet populated.
            current_pred = float((1 + returns[ticker].iloc[max(0, formation_pos-19):formation_pos+1]).prod() - 1)
            current_pred = current_pred * 0.25
            raw_pred = current_pred
            rmse = 0.08
            mae = 0.08
            validation_r2 = np.nan
            n_train = 0
            calibrated = current_pred
            calibration_slope = 0.0
            validation_direction = np.nan
        else:
            positions = np.arange(len(returns))
            mask = (positions >= start_pos) & (positions < formation_pos) & (maturity <= formation_pos)
            mask &= yall.notna().to_numpy()
            mask &= Xall.notna().all(axis=1).to_numpy()
            train_pos = positions[mask]
            X = Xall.iloc[train_pos].to_numpy(dtype=float)
            y = yall.iloc[train_pos].to_numpy(dtype=float)
            n_train = len(y)
            if n_train < 100:
                current_pred = float((1 + returns[ticker].iloc[max(0, formation_pos-19):formation_pos+1]).prod() - 1) * 0.25
                raw_pred = current_pred
                rmse = 0.08
                mae = 0.08
                validation_r2 = np.nan
                calibrated = current_pred
                calibration_slope = 0.0
                validation_direction = np.nan
            else:
                # Chronological 70/15/15 split: fit the ML models, calibrate on a later block,
                # then estimate view uncertainty on a separate untouched validation block.
                fit_end = int(n_train * 0.70)
                cal_end = int(n_train * 0.85)
                fit_end = min(max(fit_end, 60), n_train - 40)
                cal_end = min(max(cal_end, fit_end + 20), n_train - 20)
                X_fit, y_fit = X[:fit_end], y[:fit_end]
                X_cal, y_cal = X[fit_end:cal_end], y[fit_end:cal_end]
                X_val, y_val = X[cal_end:], y[cal_end:]
                model_a = RandomForestRegressor(
                    n_estimators=100, max_depth=5, min_samples_leaf=6,
                    max_features=0.9, random_state=random_state + j, n_jobs=1
                )
                model_b = HistGradientBoostingRegressor(
                    max_iter=100, max_leaf_nodes=15, learning_rate=0.05,
                    l2_regularization=1.0, random_state=random_state + j
                )
                model_a.fit(X_fit, y_fit)
                model_b.fit(X_fit, y_fit)
                cal_pred = (model_a.predict(X_cal) + model_b.predict(X_cal)) / 2.0
                if np.std(cal_pred) > 1e-8:
                    slope, intercept = np.polyfit(cal_pred, y_cal, 1)
                else:
                    slope, intercept = 0.0, float(np.mean(y_cal))
                hold_pred = (model_a.predict(X_val) + model_b.predict(X_val)) / 2.0
                calibrated_hold = intercept + slope * hold_pred
                residual = y_val - calibrated_hold
                rmse = float(np.sqrt(np.mean(residual ** 2)))
                mae = float(mean_absolute_error(y_val, calibrated_hold))
                validation_r2 = float(r2_score(y_val, calibrated_hold)) if len(y_val) > 1 else np.nan
                validation_direction = float(np.mean(np.sign(calibrated_hold) == np.sign(y_val)))
                # Refit with all matured training observations for the live forecast.
                model_a.fit(X, y)
                model_b.fit(X, y)
                raw_pred = float((model_a.predict(current_x.to_numpy(dtype=float))[0] + model_b.predict(current_x.to_numpy(dtype=float))[0]) / 2.0)
                calibrated = float(intercept + slope * raw_pred)
                calibration_slope = float(slope)
        calibrated = float(np.clip(calibrated, -0.25, 0.40))
        q_ann = annualize_horizon_return(calibrated, horizon)
        # Delta-method annualization of the historical validation RMSE; clipped for numerical stability.
        scale = TRADING_DAYS / horizon
        omega = float(np.clip((max(rmse, 0.002) * scale) ** 2, 1e-4, 4.0))
        q_values.append(q_ann)
        omega_values.append(omega)
        rows.append({
            "ETF": ticker, "形成日": formation_date, "訓練樣本數": int(n_train),
            "模型預測持有期報酬": float(current_pred if n_train == 0 else raw_pred),
            "校準後持有期報酬": calibrated, "AI年化預期報酬": q_ann,
            "驗證RMSE_持有期": rmse, "驗證MAE_持有期": mae, "驗證R2": validation_r2,
            "驗證方向命中率": validation_direction,
            "校準斜率": calibration_slope, "Omega_年化": omega,
        })
    return pd.DataFrame(rows), np.asarray(q_values, dtype=float), np.diag(np.asarray(omega_values, dtype=float))



def volatility_regime(returns: pd.DataFrame, formation_pos: int, lookback: int = 504):
    """Point-in-time low/neutral/high volatility regime based on the equal-weight ETF basket."""
    market_return = returns.mean(axis=1)
    market_vol = market_return.rolling(60).std(ddof=1) * np.sqrt(TRADING_DAYS)
    start = max(59, formation_pos - lookback + 1)
    history = market_vol.iloc[start:formation_pos+1].dropna()
    current = float(market_vol.iloc[formation_pos]) if pd.notna(market_vol.iloc[formation_pos]) else np.nan
    if len(history) < 60 or not np.isfinite(current):
        return "中波動", current, np.nan, np.nan, 1.0
    q33, q67 = [float(x) for x in history.quantile([1/3, 2/3]).values]
    if current <= q33:
        return "低波動", current, q33, q67, 0.75
    if current >= q67:
        return "高波動", current, q33, q67, 2.00
    return "中波動", current, q33, q67, 1.00

def _equal_with_cap(total: float, count: int, cap: float) -> np.ndarray:
    """Create a simple feasible starting allocation for a group of assets."""
    if count <= 0:
        return np.array([], dtype=float)
    out = np.zeros(count, dtype=float)
    remaining = float(total)
    active = list(range(count))
    while active:
        share = remaining / len(active)
        if share <= cap + 1e-10:
            for idx in active:
                out[idx] = share
            break
        capped = [idx for idx in active if share > cap]
        for idx in capped:
            out[idx] = cap
            remaining -= cap
        active = [idx for idx in active if idx not in capped]
    return out


def optimize_weights(mu: np.ndarray, cov: np.ndarray, rf: float, method: str = "utility", gamma: float = 2.5,
                     max_weight: float = 0.40, equity_mask: Optional[np.ndarray] = None,
                     equity_bounds: Optional[Tuple[float, float]] = None) -> np.ndarray:
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    n = len(mu)
    cap = max(float(max_weight), 1.0 / n)
    cap = min(cap, 1.0)
    x0 = np.repeat(1.0 / n, n)
    bounds = tuple((0.0, cap) for _ in range(n))
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    mask = None if equity_mask is None else np.asarray(equity_mask, dtype=bool)
    if mask is not None and mask.shape != (n,):
        raise ValueError("equity_mask 長度必須與資產數量相同。")
    if mask is not None and equity_bounds is not None:
        low, high = map(float, equity_bounds)
        if not (0 <= low <= high <= 1):
            raise ValueError("equity_bounds 必須介於 0 與 1，且下限不得大於上限。")
        if mask.sum() == 0 or (~mask).sum() == 0:
            raise ValueError("股票與債券類資產都必須至少有一檔。")
        if low > mask.sum() * cap + 1e-9 or high < 1 - (~mask).sum() * cap - 1e-9:
            raise ValueError("目前單一 ETF 權重上限與股票比例範圍無法同時滿足。")
        target_equity = (low + high) / 2.0
        x0[mask] = _equal_with_cap(target_equity, int(mask.sum()), cap)
        x0[~mask] = _equal_with_cap(1.0 - target_equity, int((~mask).sum()), cap)
        constraints.extend([
            {"type": "ineq", "fun": lambda w, m=mask, lo=low: float(np.sum(w[m]) - lo)},
            {"type": "ineq", "fun": lambda w, m=mask, hi=high: float(hi - np.sum(w[m]))},
        ])
    else:
        # A capped equal-weight start avoids beginning SLSQP from an infeasible point.
        x0 = _equal_with_cap(1.0, n, cap)

    def objective(w):
        ret = float(w @ mu)
        var = max(float(w @ cov @ w), 0.0)
        if method == "mvp":
            return np.sqrt(var)
        if method == "max_return":
            return -ret
        if method == "max_sharpe":
            return -((ret - rf) / max(np.sqrt(var), 1e-9))
        return -(ret - rf - 0.5 * gamma * var)

    res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints,
                   options={"maxiter": 1000, "ftol": 1e-10})
    if not res.success or not np.isfinite(res.x).all():
        return x0
    w = np.clip(res.x, 0.0, cap)
    return w / w.sum()


def black_litterman(mu: np.ndarray, cov: np.ndarray, market_weights: np.ndarray, rf: float, tau: float,
                    q_views: np.ndarray, omega: np.ndarray, P: Optional[np.ndarray] = None):
    n = len(mu)
    w_mkt = np.asarray(market_weights, dtype=float)
    w_mkt = np.clip(w_mkt, 0, None)
    w_mkt = w_mkt / max(w_mkt.sum(), 1e-12)
    delta = float(np.clip(((mu @ w_mkt) - rf) / max(w_mkt @ cov @ w_mkt, 1e-10), 0.1, 25.0))
    pi = delta * (cov @ w_mkt) + rf * np.ones(n)
    if P is None:
        P = np.eye(n)
    P = np.asarray(P, dtype=float)
    Q = np.asarray(q_views, dtype=float)
    Omega = np.asarray(omega, dtype=float)
    tau_cov = max(float(tau), 1e-4) * cov
    prior_precision = np.linalg.pinv(tau_cov)
    view_precision = np.linalg.pinv(Omega)
    post_uncertainty = np.linalg.pinv(prior_precision + P.T @ view_precision @ P)
    post_mu = post_uncertainty @ (prior_precision @ pi + P.T @ view_precision @ Q)
    post_cov = cov + post_uncertainty
    return post_mu, post_cov, pi, delta


def portfolio_stats(w: np.ndarray, mu: np.ndarray, cov: np.ndarray, rf: float) -> dict:
    ret = float(w @ mu)
    vol = float(np.sqrt(max(w @ cov @ w, 0)))
    return {"年化預期報酬": ret, "年化預期波動": vol, "預期Sharpe": (ret-rf)/vol if vol > 1e-10 else np.nan}


def efficient_frontier(mu: np.ndarray, cov: np.ndarray, max_weight: float = 0.40, points: int = 35,
                       equity_mask: Optional[np.ndarray] = None,
                       equity_bounds: Optional[Tuple[float, float]] = None):
    n = len(mu)
    cap = max(max_weight, 1.0/n)
    min_w = optimize_weights(mu, cov, 0.0, "mvp", max_weight=cap,
                             equity_mask=equity_mask, equity_bounds=equity_bounds)
    max_w = optimize_weights(mu, cov, 0.0, "max_return", max_weight=cap,
                             equity_mask=equity_mask, equity_bounds=equity_bounds)
    targets = np.linspace(float(min_w @ mu), float(max_w @ mu), points)
    vols = []
    for target in targets:
        cons = [{"type": "eq", "fun": lambda w: np.sum(w)-1.0},
                {"type": "eq", "fun": lambda w, t=target: w @ mu-t}]
        if equity_mask is not None and equity_bounds is not None:
            mask = np.asarray(equity_mask, dtype=bool)
            low, high = map(float, equity_bounds)
            cons.extend([
                {"type": "ineq", "fun": lambda w, m=mask, lo=low: float(np.sum(w[m])-lo)},
                {"type": "ineq", "fun": lambda w, m=mask, hi=high: float(hi-np.sum(w[m]))},
            ])
        res = minimize(lambda w: np.sqrt(max(float(w @ cov @ w), 0.0)), min_w,
                       method="SLSQP", bounds=tuple((0.0, cap) for _ in range(n)), constraints=cons,
                       options={"maxiter": 400, "ftol": 1e-8})
        vols.append(float(res.fun) if res.success else np.nan)
    return np.asarray(vols), targets


def performance_summary(net_returns: pd.Series, rf_series: pd.Series, turnovers: List[float], costs: List[float]) -> dict:
    r = net_returns.dropna().astype(float)
    if r.empty:
        return {}
    wealth = (1+r).cumprod()
    years = max(len(r)/TRADING_DAYS, 1/TRADING_DAYS)
    cagr = float(wealth.iloc[-1] ** (1/years) - 1)
    vol = float(r.std(ddof=1)*np.sqrt(TRADING_DAYS))
    if rf_series is not None:
        rf_annual = rf_series.reindex(r.index).ffill().fillna(0.0).clip(lower=-0.99).to_numpy(dtype=float)
        rf_daily = np.power(1.0 + rf_annual, 1.0 / TRADING_DAYS) - 1.0
        excess_daily = r.to_numpy(dtype=float) - rf_daily
        sharpe = float(np.mean(excess_daily) * np.sqrt(TRADING_DAYS) / r.std(ddof=1)) if r.std(ddof=1) > 1e-10 else np.nan
    else:
        sharpe = float(r.mean() * np.sqrt(TRADING_DAYS) / r.std(ddof=1)) if r.std(ddof=1) > 1e-10 else np.nan
    dd = wealth/wealth.cummax()-1
    return {
        "累積報酬率": float(wealth.iloc[-1]-1), "年化報酬率": cagr,
        "年化波動率": vol, "Sharpe Ratio": sharpe,
        "最大回撤": float(dd.min()), "平均單邊換手率": float(np.mean([x for x in turnovers if x > 0])) if any(x > 0 for x in turnovers) else 0.0,
        "累計交易成本率": float(np.sum(costs)), "交易日數": int(len(r)),
    }


def simulate_strategy(returns: pd.DataFrame, prices: pd.DataFrame, targets: Dict[pd.Timestamp, np.ndarray],
                      transaction_cost_bps: float, strategy_name: str, rf_daily: pd.Series,
                      initial_capital: float = 1_000_000.0):
    assets = list(returns.columns)
    # Begin in cash. The first target on the first OOS execution date creates explicit
    # initial-buy records and incurs one-way purchase costs before subsequent returns.
    current_w = np.zeros(len(assets), dtype=float)
    wealth = float(initial_capital)
    net_values, gross_values, turnover_values, cost_values, trade_rows = [], [], [], [], []
    for d in returns.index:
        daily = returns.loc[d].to_numpy(dtype=float)
        prev_wealth = wealth
        gross_port_ret = float(current_w @ daily)
        gross_values.append(gross_port_ret)
        gross_factor = max(1.0 + gross_port_ret, 1e-8)
        wealth *= gross_factor
        drifted = current_w * (1.0 + daily) / gross_factor
        turnover, cost, reported_turnover = 0.0, 0.0, 0.0
        if d in targets:
            target = np.asarray(targets[d], dtype=float)
            delta = target - drifted
            turnover = float(0.5 * np.abs(delta).sum())
            is_initial_build = float(np.abs(current_w).sum()) < 1e-10
            # For a fully invested rebalance, 2*turnover equals buy plus sell notional.
            # For the initial cash-to-assets purchase, it correctly equals 100% buy notional.
            cost = turnover * 2.0 * transaction_cost_bps / 10000.0
            reported_turnover = 0.0 if is_initial_build else turnover
            pre_trade_wealth = wealth
            if cost > 0:
                wealth *= max(1.0-cost, 0.0)
            p = prices.loc[d] if d in prices.index else pd.Series(index=assets, dtype=float)
            for k, ticker in enumerate(assets):
                if abs(delta[k]) < 1e-5:
                    continue
                px = float(p[ticker]) if ticker in p.index and pd.notna(p[ticker]) and p[ticker] > 0 else np.nan
                notional = abs(float(delta[k])) * pre_trade_wealth
                shares = notional / px if np.isfinite(px) else np.nan
                trade_rows.append({
                    "策略": strategy_name, "交易日期": d, "交易類型": "期初建倉" if is_initial_build else "定期再平衡",
                    "標的": ticker, "動作": "買入" if delta[k] > 0 else "賣出", "成交價格參考": px,
                    "交易前權重": float(drifted[k]), "目標權重": float(target[k]),
                    "權重變化": float(delta[k]), "交易金額估計": notional,
                    "數量估計(股/單位)": shares,
                    "交易成本估計": notional * transaction_cost_bps / 10000.0,
                })
            current_w = target.copy()
        else:
            current_w = drifted
        net_values.append(wealth/prev_wealth - 1.0)
        turnover_values.append(reported_turnover)
        cost_values.append(cost)
    net_series = pd.Series(net_values, index=returns.index, name=strategy_name)
    wealth_series = (1.0 + net_series).cumprod()
    metrics = performance_summary(net_series, rf_daily, turnover_values, cost_values)
    gross_series = pd.Series(gross_values, index=returns.index, name=f"{strategy_name}_gross")
    gross_metrics = performance_summary(gross_series, rf_daily, [], [])
    metrics["累積報酬率_未扣成本"] = gross_metrics.get("累積報酬率", np.nan)
    metrics["年化報酬率_未扣成本"] = gross_metrics.get("年化報酬率", np.nan)
    metrics["Sharpe_未扣成本"] = gross_metrics.get("Sharpe Ratio", np.nan)
    metrics["成本拖累_累積報酬差"] = metrics.get("累積報酬率", np.nan) - metrics["累積報酬率_未扣成本"]
    return net_series, wealth_series, metrics, pd.DataFrame(trade_rows)


def rebalance_dates(index: pd.DatetimeIndex, frequency: str = "月", start_pos: int = 505) -> List[int]:
    s = pd.Series(np.arange(len(index)), index=index)
    if frequency == "季":
        last = s.groupby(index.to_period("Q")).last().to_list()
    else:
        last = s.groupby(index.to_period("M")).last().to_list()
    return [int(i) for i in last if int(i) >= start_pos and int(i) < len(index)-2]


def circular_block_bootstrap_sharpe_diff(strategy: pd.Series, benchmark: pd.Series, rf: pd.Series,
                                            n_boot: int = 500, block_length: int = 20,
                                            random_state: int = 42) -> dict:
    """Paired circular moving-block bootstrap for annualized Sharpe differences."""
    frame = pd.concat([strategy.rename("s"), benchmark.rename("b"), rf.rename("rf")], axis=1).dropna()
    s = frame["s"].to_numpy(dtype=float); b = frame["b"].to_numpy(dtype=float)
    rfv = frame["rf"].to_numpy(dtype=float); n = len(frame)
    def sharpe(x, r):
        vol_daily = np.std(x, ddof=1)
        daily_rf = np.power(1.0 + np.clip(r, -0.99, None), 1.0 / TRADING_DAYS) - 1.0
        return (np.mean(x - daily_rf) * np.sqrt(TRADING_DAYS) / vol_daily) if vol_daily > 1e-12 else np.nan
    observed = float(sharpe(s, rfv) - sharpe(b, rfv))
    rng = np.random.default_rng(random_state)
    blocks_needed = int(np.ceil(n / block_length))
    diffs = []
    for _ in range(int(n_boot)):
        starts = rng.integers(0, n, size=blocks_needed)
        indices = np.concatenate([(start + np.arange(block_length)) % n for start in starts])[:n]
        value = sharpe(s[indices], rfv[indices]) - sharpe(b[indices], rfv[indices])
        if np.isfinite(value):
            diffs.append(value)
    diffs = np.asarray(diffs, dtype=float)
    if len(diffs) == 0:
        return {"Sharpe差": observed, "CI下限": np.nan, "CI上限": np.nan, "p值": np.nan, "重抽樣次數": 0}
    centered_null = diffs - observed
    p_value = float((1 + np.sum(np.abs(centered_null) >= abs(observed))) / (len(diffs) + 1))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"Sharpe差": observed, "CI下限": float(lo), "CI上限": float(hi), "p值": p_value, "重抽樣次數": int(len(diffs))}


def walk_forward_backtest(
    returns: pd.DataFrame,
    prices: pd.DataFrame,
    rf_daily: pd.Series,
    training_window: int = 504,
    horizon: int = 20,
    rebalance_frequency: str = "月",
    transaction_cost_bps: float = 15.0,
    max_weight: float = 0.60,
    gamma: float = 2.5,
    tau: float = 0.05,
    market_weights: Optional[np.ndarray] = None,
    random_state: int = 42,
    initial_capital: float = 1_000_000.0,
    equity_mask: Optional[np.ndarray] = None,
    equity_bounds: Optional[Tuple[float, float]] = None,
):
    """Strictly historical rolling backtest. Signal at close t, execution at close t+1."""
    if market_weights is None:
        market_weights = np.repeat(1.0/returns.shape[1], returns.shape[1])
    market_weights = np.asarray(market_weights, dtype=float)
    market_weights = market_weights / market_weights.sum()
    features = feature_and_target_data(returns, horizon)
    forms = rebalance_dates(returns.index, rebalance_frequency, start_pos=max(training_window, 150))
    target_map = {"1/N 等權": {}, "MPT": {}, "BL-動能觀點": {}, "AI＋BL": {}}
    prediction_logs = []
    signal_eval_rows = []
    for fpos in forms:
        fdate = returns.index[fpos]
        train_start = max(0, fpos-training_window+1)
        train = returns.iloc[train_start:fpos+1]
        if len(train) < 120:
            continue
        mu = train.mean().to_numpy()*TRADING_DAYS
        cov = train.cov().to_numpy()*TRADING_DAYS
        cov = cov + np.eye(len(mu))*1e-8
        rf = float(rf_daily.loc[:fdate].iloc[-1]) if fdate in rf_daily.index or (rf_daily.index <= fdate).any() else 0.015
        next_pos = fpos + 1
        execution_date = returns.index[next_pos]
        target_map["1/N 等權"][execution_date] = np.repeat(1.0/len(mu), len(mu))
        target_map["MPT"][execution_date] = optimize_weights(
            mu, cov, rf, "utility", gamma, max_weight, equity_mask, equity_bounds
        )
        # Rule-based BL comparator: a modest, fixed-confidence 60-day momentum view.
        mom = np.array([(1.0+returns[a].iloc[max(0,fpos-59):fpos+1]).prod()-1.0 for a in returns.columns])
        q_rule = mu + np.clip(mom*(TRADING_DAYS/60.0)*0.15, -0.12, 0.12)
        conf_rule = 0.35
        omega_rule = np.diag(np.maximum(np.diag(tau*cov)*(1-conf_rule)/conf_rule, 1e-5))
        bl_rule_mu, bl_rule_cov, _, _ = black_litterman(mu, cov, market_weights, rf, tau, q_rule, omega_rule)
        target_map["BL-動能觀點"][execution_date] = optimize_weights(
            bl_rule_mu, bl_rule_cov, rf, "utility", gamma, max_weight, equity_mask, equity_bounds
        )
        # AI views are trained only on labels that have fully matured by formation date.
        pred_df, q_ai, omega_ai = train_ai_views(returns, features, fpos, training_window, horizon, random_state)
        regime, market_vol, vol_q33, vol_q67, omega_scale = volatility_regime(returns, fpos, training_window)
        # Adapt the confidence in market-based ETF signals to the observable volatility state.
        # In high-volatility states, the system shrinks more strongly toward the equilibrium prior.
        omega_ai_adjusted = omega_ai * omega_scale
        ai_mu, ai_cov, _, _ = black_litterman(mu, cov, market_weights, rf, tau, q_ai, omega_ai_adjusted)
        target_map["AI＋BL"][execution_date] = optimize_weights(
            ai_mu, ai_cov, rf, "utility", gamma, max_weight, equity_mask, equity_bounds
        )
        pred_df.insert(0, "執行日", execution_date)
        pred_df["市場波動狀態"] = regime
        pred_df["市場年化波動率"] = market_vol
        pred_df["AI_Omega調整倍數"] = omega_scale
        # Ex-post signal evaluation is kept separate from model inputs and portfolio formation.
        realized = []
        for ticker in returns.columns:
            if fpos + horizon < len(returns):
                realized.append(float(np.prod(1.0 + returns[ticker].iloc[fpos+1:fpos+horizon+1].to_numpy()) - 1.0))
            else:
                realized.append(np.nan)
        pred_df["實際後續持有期報酬"] = realized
        if np.isfinite(realized).all():
            if np.std(q_ai) > 1e-12 and np.std(realized) > 1e-12:
                ic = float(spearmanr(pred_df["AI年化預期報酬"], realized).statistic)
            else:
                ic = np.nan
            if np.std(q_ai) > 1e-12:
                top_idx = int(np.argmax(q_ai)); bottom_idx = int(np.argmin(q_ai))
                spread = float(realized[top_idx] - realized[bottom_idx])
            else:
                spread = np.nan
            pred_df["當期Rank IC"] = ic
            pred_df["Top1-Bottom1報酬差"] = spread
            signal_eval_rows.append({"形成日":fdate,"執行日":execution_date,"市場波動狀態":regime,
                                     "市場年化波動率":market_vol,"Rank IC":ic,"Top1-Bottom1報酬差":spread})
        else:
            pred_df["當期Rank IC"] = np.nan
            pred_df["Top1-Bottom1報酬差"] = np.nan
        prediction_logs.append(pred_df)
    # Start OOS evaluation at the first rebalance execution to avoid reporting the in-sample warm-up as strategy performance.
    first_exec = min([d for x in target_map.values() for d in x.keys()]) if any(target_map.values()) else None
    if first_exec is None:
        raise ValueError("回測期間不足：請縮短訓練窗口或增加歷史資料。")
    oos_returns = returns.loc[first_exec:].copy()
    oos_prices = prices.reindex(oos_returns.index)
    oos_rf = rf_daily.reindex(oos_returns.index)
    results, trade_logs = {}, []
    for name, targets in target_map.items():
        sliced_targets = {d:w for d,w in targets.items() if d >= first_exec}
        net, wealth, metrics, trades = simulate_strategy(oos_returns, oos_prices, sliced_targets,
                                                          transaction_cost_bps, name, oos_rf, initial_capital)
        results[name] = {"returns": net, "wealth": wealth, "metrics": metrics}
        if not trades.empty:
            trade_logs.append(trades)
    all_trades = pd.concat(trade_logs, ignore_index=True) if trade_logs else pd.DataFrame()
    all_predictions = pd.concat(prediction_logs, ignore_index=True) if prediction_logs else pd.DataFrame()
    performance = pd.DataFrame({k:v["metrics"] for k,v in results.items()}).T
    signal_eval = pd.DataFrame(signal_eval_rows)
    bootstrap_rows = []
    benchmark_returns = results["1/N 等權"]["returns"]
    for strategy_name in ["MPT", "BL-動能觀點", "AI＋BL"]:
        stats = circular_block_bootstrap_sharpe_diff(
            results[strategy_name]["returns"], benchmark_returns, oos_rf,
            n_boot=500, block_length=20, random_state=random_state
        )
        stats["策略比較"] = f"{strategy_name} − 1/N 等權"
        bootstrap_rows.append(stats)
    bootstrap_table = pd.DataFrame(bootstrap_rows).set_index("策略比較")
    return {"results": results, "performance": performance, "trades": all_trades,
            "predictions": all_predictions, "signal_eval": signal_eval, "bootstrap": bootstrap_table,
            "first_oos_date": first_exec, "formation_dates": forms, "target_maps": target_map}
