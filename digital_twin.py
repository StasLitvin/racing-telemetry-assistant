"""GP-суррогат + Bayesian Optimization по схождению."""
import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from scipy.stats import norm

from config import config

@dataclass
class Recommendation:
    front_toe: float
    rear_toe: float
    expected_gain_s: float
    predicted_delta_s: float
    sigma_s: float

def aggregate_push_per_run(feat: pd.DataFrame, target: str = 'lap_time_s') -> pd.DataFrame:
    """Среднее значение метрики по push-кругам каждого заезда."""
    push = feat[(feat['is_push']) & (feat['lap_invalidated'] == 0)].copy()
    g = (push.groupby(['run', 'type', 'front_toe', 'rear_toe'], dropna=False)[target]
              .mean().reset_index())
    return g

def normalize_against_base(feat: pd.DataFrame, target: str = 'lap_time_s') -> pd.DataFrame:
    """
    Дельта TEST относительно среднего соседних BASE (run-1, run+1).
    Убирает дрейф пилота между сессиями.
    """
    g = aggregate_push_per_run(feat, target)
    base = g[g['type'] == 'BASE'].set_index('run')[target]

    out = []
    for _, r in g[g['type'] == 'TEST'].iterrows():
        run = int(r['run'])
        neighbours = [run - 1, run + 1]
        base_vals = base.reindex(neighbours).dropna()
        base_avg = base_vals.mean() if not base_vals.empty else np.nan
        if pd.isna(base_avg):
            continue
        out.append({
            'run':        run,
            'front_toe':  float(r['front_toe']),
            'rear_toe':   float(r['rear_toe']),
            f'abs_{target}':   float(r[target]),
            f'base_{target}':  float(base_avg),
            f'delta_{target}': float(r[target] - base_avg),
        })
    return pd.DataFrame(out)

def fit_surrogate(deltas: pd.DataFrame, target_col: str = 'delta_lap_time_s'):
    if len(deltas) < 3:
        return None
    X = deltas[['front_toe', 'rear_toe']].values
    y = deltas[target_col].values
    kernel = (C(1.0, (1e-3, 1e3))
              * Matern(length_scale=[0.15, 0.15],
                       length_scale_bounds=(1e-2, 1e1), nu=2.5)
              + WhiteKernel(1e-3, noise_level_bounds=(1e-6, 1e0)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                  n_restarts_optimizer=8, alpha=1e-6)
    gp.fit(X, y)
    return gp

def _snap_to_grid(value: float, step: float = config.TOE_STEP) -> float:
    return round(round(value / step) * step, 3)

def recommend_next_setup(gp,
                         f_bounds=config.TOE_F_BOUNDS,
                         r_bounds=config.TOE_R_BOUNDS,
                         n_random=20000,
                         seed: int = 42) -> Recommendation:
    """Expected Improvement (минимизация delta_lap_time_s)."""
    rng = np.random.default_rng(seed)
    f_grid = rng.uniform(*f_bounds, n_random)
    r_grid = rng.uniform(*r_bounds, n_random)
    X = np.column_stack([f_grid, r_grid])
    mu, sigma = gp.predict(X, return_std=True)
    f_best = mu.min()
    sigma = np.maximum(sigma, 1e-9)
    imp = f_best - mu
    Z = imp / sigma
    ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
    ei[sigma < 1e-9] = 0
    k = int(ei.argmax())

    f_t = _snap_to_grid(float(X[k, 0]))
    r_t = _snap_to_grid(float(X[k, 1]))
    mu_at, sd_at = gp.predict([[f_t, r_t]], return_std=True)
    return Recommendation(
        front_toe=f_t, rear_toe=r_t,
        expected_gain_s=float(ei[k]),
        predicted_delta_s=float(mu_at[0]),
        sigma_s=float(sd_at[0]),
    )

def best_tested_setup(deltas: pd.DataFrame, target_col: str = 'delta_lap_time_s', top_n: int = 5) -> pd.DataFrame:
    return deltas.nsmallest(top_n, target_col).reset_index(drop=True)
