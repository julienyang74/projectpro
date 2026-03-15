"""
Calibration Engine  —  FFT-accelerated
=======================================
Key speedup: instead of calling vanilla_price() per option (one FFT per call),
we group market data by maturity and call vanilla_price_grid() once per maturity.
This reduces FFT calls from N_options to N_maturities (e.g. 117 -> 13).
"""

import numpy as np
from scipy.optimize import differential_evolution, minimize
from dataclasses import dataclass
from typing import List, Dict, Any, Callable
import warnings

from models import (
    HestonParams, BatesParams, DoubleHestonParams,
    vanilla_price, vanilla_price_grid, implied_vol, implied_vol_grid,
    maturity_to_years, validate_params, ValidationIssue,
)

# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------

HESTON_BOUNDS = [
    (1e-4, 1.0),    # v0
    (0.01, 20.0),   # kappa
    (1e-4, 1.0),    # theta
    (0.01, 2.0),    # sigma
    (-0.99, 0.99),  # rho
]
BATES_BOUNDS = HESTON_BOUNDS + [
    (0.0,  5.0),    # lam
    (-0.5, 0.5),    # mu_j
    (0.01, 0.5),    # sigma_j
]
DOUBLE_HESTON_BOUNDS = [
    (1e-4, 1.0), (0.01, 20.0), (1e-4, 1.0), (0.01, 2.0), (-0.99, 0.99),  # factor 1
    (1e-4, 1.0), (0.01, 20.0), (1e-4, 1.0), (0.01, 2.0), (-0.99, 0.99),  # factor 2
]

BOUNDS_MAP = {"Heston": HESTON_BOUNDS, "Bates": BATES_BOUNDS,
              "DoubleHeston": DOUBLE_HESTON_BOUNDS}

# ---------------------------------------------------------------------------
# Parameter packers
# ---------------------------------------------------------------------------

def _pack_heston(x):
    return HestonParams(v0=x[0], kappa=x[1], theta=x[2], sigma=x[3], rho=x[4])

def _pack_bates(x):
    return BatesParams(v0=x[0], kappa=x[1], theta=x[2], sigma=x[3], rho=x[4],
                       lam=x[5], mu_j=x[6], sigma_j=x[7])

def _pack_double_heston(x):
    return DoubleHestonParams(
        v1_0=x[0], kappa1=x[1], theta1=x[2], sigma1=x[3], rho1=x[4],
        v2_0=x[5], kappa2=x[6], theta2=x[7], sigma2=x[8], rho2=x[9],
    )

PACKERS = {"Heston": _pack_heston, "Bates": _pack_bates,
           "DoubleHeston": _pack_double_heston}

# ---------------------------------------------------------------------------
# Feller penalty
# ---------------------------------------------------------------------------

def _feller(kappa, theta, sigma, w=10.0):
    return w * max(sigma**2 - 2.0 * kappa * theta, 0.0)**2

# ---------------------------------------------------------------------------
# FFT-accelerated objective  (ONE FFT per maturity, not per option)
# ---------------------------------------------------------------------------

def build_objective(market_data: List[Dict], S: float, r: float, q: float,
                    model_name: str, use_price: bool = False,
                    fft_n: int = 1024) -> Callable:
    """
    Group market data by maturity so each call to the objective function
    uses ONE FFT per maturity instead of one per option.
    fft_n: FFT grid size. 1024 for calibration (fast), 2048 for final pricing.
    """
    packer = PACKERS[model_name]

    # Pre-group by (T, option_type) for fast slicing
    groups: Dict[tuple, Dict] = {}
    for row in market_data:
        key = (round(row["T"], 6), row.get("type", "call"))
        if key not in groups:
            groups[key] = {"strikes": [], "mkt_iv": [], "mkt_price": []}
        groups[key]["strikes"].append(row["K"])
        groups[key]["mkt_iv"].append(row.get("iv", np.nan))
        groups[key]["mkt_price"].append(row.get("price", np.nan))

    # Convert to numpy arrays once
    for key in groups:
        groups[key]["strikes"]   = np.array(groups[key]["strikes"])
        groups[key]["mkt_iv"]    = np.array(groups[key]["mkt_iv"])
        groups[key]["mkt_price"] = np.array(groups[key]["mkt_price"])

    # ── Pre-compute market BS prices & vegas ONCE (outside the objective) ──
    # This avoids recomputing them on every objective evaluation.
    from scipy.stats import norm as _norm
    for (T, opt_type), g in groups.items():
        iv_mkt = g["mkt_iv"] / 100.0
        K_v    = g["strikes"]
        valid  = ~np.isnan(iv_mkt)
        p_mkt  = np.full(len(K_v), np.nan)
        vega   = np.full(len(K_v), 1e-8)
        if valid.any():
            sqT  = np.sqrt(T)
            df_q = np.exp(-q * T)
            iv_v = iv_mkt[valid]
            K_vv = K_v[valid]
            d1   = (np.log(S / K_vv) + (r - q + 0.5*iv_v**2)*T) / (iv_v*sqT)
            d2   = d1 - iv_v * sqT
            if opt_type == "call":
                pm = S*df_q*_norm.cdf(d1) - K_vv*np.exp(-r*T)*_norm.cdf(d2)
            else:
                pm = K_vv*np.exp(-r*T)*_norm.cdf(-d2) - S*df_q*_norm.cdf(-d1)
            vg = np.maximum(S * df_q * _norm.pdf(d1) * sqT, 1e-8)
            p_mkt[valid] = pm
            vega[valid]  = vg
        g["p_mkt"] = p_mkt
        g["vega"]  = vega

    total_points = sum(len(g["strikes"]) for g in groups.values())

    def objective(x):
        params = packer(x)
        err_sq = 0.0
        n      = 0

        # Feller condition penalty
        if model_name in ("Heston", "Bates"):
            err_sq += _feller(params.kappa, params.theta, params.sigma)
        elif model_name == "DoubleHeston":
            err_sq += _feller(params.kappa1, params.theta1, params.sigma1)
            err_sq += _feller(params.kappa2, params.theta2, params.sigma2)

        # ONE FFT per maturity group
        for (T, opt_type), g in groups.items():
            strikes   = g["strikes"]
            mkt_iv    = g["mkt_iv"]
            mkt_price = g["mkt_price"]
            try:
                prices = vanilla_price_grid(S, strikes, T, r, q, params,
                                            option_type=opt_type, N=fft_n)
            except Exception:
                err_sq += 1e4 * len(strikes)
                n      += len(strikes)
                continue

            if use_price:
                valid = ~np.isnan(mkt_price)
                if valid.any():
                    diff    = prices[valid] - mkt_price[valid]
                    err_sq += np.sum(diff**2)
                    n      += valid.sum()
            else:
                # Normalised price error ≈ IV error in vol% — zero IV inversions
                p_mkt = g["p_mkt"]
                vega  = g["vega"]
                valid = ~np.isnan(p_mkt)
                if valid.any():
                    diff    = (prices[valid] - p_mkt[valid]) / vega[valid] * 100.0
                    err_sq += np.sum(diff**2)
                    n      += valid.sum()

        return err_sq / max(n, 1)

    return objective

# ---------------------------------------------------------------------------
# CalibrationResult
# ---------------------------------------------------------------------------

@dataclass
class CalibrationResult:
    model:             str
    params:            Any
    rmse:              float
    n_points:          int
    success:           bool
    message:           str
    param_dict:        Dict
    validation_issues: List = None   # List[ValidationIssue] from post-calib checks

    def __post_init__(self):
        if self.validation_issues is None:
            self.validation_issues = []

    @property
    def has_errors(self):
        return any(i.level == "error" for i in self.validation_issues)

    @property
    def has_warnings(self):
        return any(i.level == "warning" for i in self.validation_issues)

# ---------------------------------------------------------------------------
# Main calibration routine
# ---------------------------------------------------------------------------

def calibrate(market_data: List[Dict], S: float, r: float, q: float,
              model_name: str = "Heston",
              use_price: bool = False,
              de_maxiter: int = 150,
              de_popsize: int = 8,
              fast_mode: bool = False,
              progress_callback: Callable = None) -> CalibrationResult:
    """
    Two-stage calibration:
      Stage 1 — Differential Evolution (global search, N=1024 FFT)
      Stage 2 — L-BFGS-B polish of the DE winner (N=2048 FFT for accuracy)

    fast_mode=True uses tighter DE budget (fewer iters, smaller pop) with
    a coarse→fine strategy: short DE at popsize//2 to seed L-BFGS-B.
    Suitable for the "Calibrate All 3" button where speed matters more.
    """
    if not market_data:
        return CalibrationResult(model=model_name, params=None, rmse=np.nan,
                                 n_points=0, success=False,
                                 message="No market data provided.", param_dict={})

    bounds = BOUNDS_MAP[model_name]
    packer = PACKERS[model_name]

    # ── Warm the FFT grid cache before timing starts ────────────────────────
    # First call for each N builds the cached arrays; subsequent calls reuse them.
    from models import _get_fft_grid
    _get_fft_grid(1024, 0.25, 1.5)
    _get_fft_grid(2048, 0.25, 1.5)

    # ── Build objectives (calibration uses N=1024, polish uses N=2048) ──────
    obj_fast   = build_objective(market_data, S, r, q, model_name, use_price,
                                 fft_n=1024)
    obj_polish = build_objective(market_data, S, r, q, model_name, use_price,
                                 fft_n=2048)

    iter_count = [0]

    def callback(xk, convergence):
        iter_count[0] += 1
        if progress_callback:
            rmse = np.sqrt(max(obj_fast(xk), 0.0))
            progress_callback(iter_count[0], rmse)

    if fast_mode:
        # ── Fast path: reduced DE + aggressive polish ────────────────────
        # Use half the population for a short global sweep, rely on L-BFGS-B
        # to do the precision work.  Typical 2-3x faster than standard mode.
        fast_maxiter = max(de_maxiter // 3, 30)
        fast_popsize = max(de_popsize - 2, 4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            de = differential_evolution(
                obj_fast, bounds,
                maxiter=fast_maxiter,
                popsize=fast_popsize,
                seed=42,
                tol=1e-5,
                mutation=(0.6, 1.2),
                recombination=0.85,
                init="latinhypercube",
                updating="deferred",   # batch eval: slightly better DE dynamics
                callback=callback,
                polish=False,
                workers=1,
            )
    else:
        # ── Standard path ────────────────────────────────────────────────
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            de = differential_evolution(
                obj_fast, bounds,
                maxiter=de_maxiter,
                popsize=de_popsize,
                seed=42,
                tol=1e-7,
                mutation=(0.5, 1.5),
                recombination=0.9,
                init="latinhypercube",
                updating="deferred",
                callback=callback,
                polish=False,
                workers=1,
            )

    # ── L-BFGS-B polish — always runs on the high-accuracy N=2048 objective ─
    loc = minimize(obj_polish, de.x, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8})

    best_x   = loc.x   if loc.fun < obj_polish(de.x) else de.x
    best_val = obj_polish(best_x)
    params   = packer(best_x)

    # ── Post-calibration validation (Tests 7, 10, RMSE threshold) ──────────
    issues: List[ValidationIssue] = []
    issues.extend(validate_params(params, S=S, r=r, q=q, T_check=1.0))

    rmse_val = float(np.sqrt(max(best_val, 0.0)))
    if rmse_val > 2.0:
        issues.append(ValidationIssue(
            level="error", test="rmse",
            message=(f"Calibration RMSE = {rmse_val:.3f} vol% exceeds 2.0 vol%. "
                     "Fit quality is poor — consider more iterations, a richer model, "
                     "or checking for data outliers.")))
    elif rmse_val > 1.0:
        issues.append(ValidationIssue(
            level="warning", test="rmse",
            message=(f"Calibration RMSE = {rmse_val:.3f} vol% exceeds 1.0 vol%. "
                     "Fit is acceptable but not excellent. "
                     "Try increasing DE iterations or population size.")))

    return CalibrationResult(
        model=model_name, params=params,
        rmse=rmse_val,
        n_points=len(market_data),
        success=True,
        message=f"Calibration complete. RMSE = {rmse_val:.4f} vol%",
        param_dict=_params_to_dict(params),
        validation_issues=issues,
    )

# ---------------------------------------------------------------------------
# Residual diagnostics
# ---------------------------------------------------------------------------

def compute_residuals(market_data, S, r, q, params):
    rows = []
    for row in market_data:
        T, K, mkt_iv = row["T"], row["K"], row.get("iv", np.nan)
        opt = row.get("type", "call")
        try:
            p    = vanilla_price(S, K, T, r, q, params, option_type=opt)
            iv_m = implied_vol(p, S, K, T, r, q, option_type=opt)
            iv_m_pct = iv_m * 100.0 if not np.isnan(iv_m) else np.nan
        except Exception:
            iv_m_pct = np.nan
        err = round(iv_m_pct - mkt_iv, 4) if not np.isnan(iv_m_pct) and not np.isnan(mkt_iv) else np.nan
        rows.append({"T": T, "K": K, "market_iv": mkt_iv,
                     "model_iv": round(iv_m_pct, 4) if not np.isnan(iv_m_pct) else np.nan,
                     "error": err})
    return rows

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _params_to_dict(params):
    if isinstance(params, HestonParams):
        return {"v0": round(params.v0,6), "kappa": round(params.kappa,4),
                "theta": round(params.theta,6), "sigma": round(params.sigma,4),
                "rho": round(params.rho,4)}
    elif isinstance(params, BatesParams):
        return {"v0": round(params.v0,6), "kappa": round(params.kappa,4),
                "theta": round(params.theta,6), "sigma": round(params.sigma,4),
                "rho": round(params.rho,4), "lambda": round(params.lam,4),
                "mu_j": round(params.mu_j,4), "sigma_j": round(params.sigma_j,4)}
    elif isinstance(params, DoubleHestonParams):
        return {"v1_0": round(params.v1_0,6), "kappa1": round(params.kappa1,4),
                "theta1": round(params.theta1,6), "sigma1": round(params.sigma1,4),
                "rho1": round(params.rho1,4), "v2_0": round(params.v2_0,6),
                "kappa2": round(params.kappa2,4), "theta2": round(params.theta2,6),
                "sigma2": round(params.sigma2,4), "rho2": round(params.rho2,4)}
    return {}

# ---------------------------------------------------------------------------
# Parallel calibration  (Solution 3)
# ---------------------------------------------------------------------------
# Top-level worker — must be defined at module level (not a closure) so that
# Python's multiprocessing can pickle it when spawning worker processes.

def _parallel_worker(args: tuple) -> tuple:
    """Picklable top-level worker for multiprocessing.Pool."""
    model_name, market_data, S, r, q, use_price, de_maxiter, de_popsize, fast_mode = args
    result = calibrate(
        market_data, S, r, q,
        model_name=model_name,
        use_price=use_price,
        de_maxiter=de_maxiter,
        de_popsize=de_popsize,
        fast_mode=fast_mode,
        progress_callback=None,   # callbacks can't cross process boundaries
    )
    return model_name, result


def calibrate_parallel(
    market_data: List[Dict],
    S: float, r: float, q: float,
    models: List[str] = None,
    use_price: bool = False,
    de_maxiter: int = 150,
    de_popsize: int = 8,
    fast_mode: bool = True,
    n_workers: int = None,
) -> Dict[str, "CalibrationResult"]:
    """
    Calibrate multiple models in parallel using multiprocessing.Pool.

    Because each model's calibration is CPU-bound and independent, true
    parallelism is achieved via separate processes (bypassing the GIL).
    Progress callbacks are not supported in parallel mode — use the returned
    dict to inspect results after completion.

    Parameters
    ----------
    models     : list of model names, default ["Heston", "Bates", "DoubleHeston"]
    n_workers  : number of worker processes; defaults to min(len(models), cpu_count)

    Returns
    -------
    dict  {model_name: CalibrationResult}  — same order as `models`
    """
    import multiprocessing as mp

    if models is None:
        models = ["Heston", "Bates", "DoubleHeston"]

    n_workers = n_workers or min(len(models), mp.cpu_count())

    task_args = [
        (mn, market_data, S, r, q, use_price, de_maxiter, de_popsize, fast_mode)
        for mn in models
    ]

    # 'fork' start method (Linux/macOS default) means child processes inherit
    # the already-warmed FFT grid cache — no cold-start cost.
    with mp.Pool(processes=n_workers) as pool:
        pairs = pool.map(_parallel_worker, task_args)

    return {name: result for name, result in pairs}
