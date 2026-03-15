"""
Bid / Offer Spread Engine
=========================
Computes market-maker bid-offer spreads for each instrument type, applying
the three adjustment factors described in the quoting framework:

  1. Calibration quality  (RMSE → wider spread if model fit is poor)
  2. Greek / hedging cost (Vega, Vanna → wider spread for hard-to-hedge risk)
  3. Maturity             (long-dated or very short-dated → wider spread)

Instrument conventions
-----------------------
• Vanilla options   – spread expressed in implied volatility points (vol%)
                      Bid IV = mid IV − half_spread
                      Offer IV = mid IV + half_spread
                      Prices are re-derived from those IVs via BS.

• Binary options    – spread expressed in percentage points of the payoff
                      (0–100 scale, where the payoff = 1 for cash-or-nothing)
                      Bid price  = mid × (1 − spread_pct / 200)  ... approx
                      Offer price = mid × (1 + spread_pct / 200)

• Variance swaps    – spread expressed in vol points on the strike
                      Bid vol strike  = mid_vol_strike − half_spread
                      Offer vol strike = mid_vol_strike + half_spread
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Literal

from models import (
    HestonParams, BatesParams, DoubleHestonParams,
    vanilla_price, implied_vol, bs_price,
)

# ──────────────────────────────────────────────────────────────────────────
# Dataclasses
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class VanillaQuote:
    mid_price:    float
    bid_price:    float
    offer_price:  float
    mid_iv:       float   # vol%
    bid_iv:       float   # vol%
    offer_iv:     float   # vol%
    half_spread_iv: float  # vol% — half the total spread
    spread_breakdown: dict  # explains each adjustment component


@dataclass
class BinaryQuote:
    mid_price:    float
    bid_price:    float
    offer_price:  float
    half_spread_pct: float   # in payoff % points (half)
    spread_breakdown: dict


@dataclass
class VarSwapQuote:
    mid_vol:      float   # vol%
    bid_vol:      float   # vol%
    offer_vol:    float   # vol%
    half_spread_vol: float  # vol points (half)
    spread_breakdown: dict


# ──────────────────────────────────────────────────────────────────────────
# Base spread tables  (half-spreads in their respective units)
# ──────────────────────────────────────────────────────────────────────────

# Vanilla  — half-spread in vol% (so total spread = 2×)
_VANILLA_BASE = {
    "index":  0.30,   # Major indices: 0.2–0.8 vol% total → 0.30 half
    "equity": 0.75,   # Liquid equity: 0.5–1.5 vol% total → 0.75 half
}

# Binary   — half-spread in payoff % points
_BINARY_BASE = {
    "standard":    2.0,   # 2–5 pts total → 2.0 half
}

# Variance swap — half-spread in vol points
_VARSWAP_BASE = {
    "index":  0.50,   # 0.5–1.0 vol pts total → 0.50 half
    "equity": 1.75,   # 1.5–3.0 vol pts total → 1.75 half
}


# ──────────────────────────────────────────────────────────────────────────
# Adjustment factors
# ──────────────────────────────────────────────────────────────────────────

def _rmse_multiplier(rmse: float | None) -> tuple[float, str]:
    """
    Calibration quality adjustment.
    RMSE is in vol%. Higher RMSE → wider spread to buffer model uncertainty.
    Returns (multiplier, description).
    """
    if rmse is None or np.isnan(rmse):
        return 1.0, "RMSE unknown (×1.00)"
    if rmse <= 0.5:
        return 1.00, f"RMSE {rmse:.2f}% — excellent fit (×1.00)"
    if rmse <= 1.0:
        return 1.15, f"RMSE {rmse:.2f}% — good fit (×1.15)"
    if rmse <= 2.0:
        return 1.40, f"RMSE {rmse:.2f}% — fair fit — model uncertainty buffer (×1.40)"
    return 1.75, f"RMSE {rmse:.2f}% — poor fit — significant uncertainty buffer (×1.75)"


def _maturity_multiplier_vanilla(T: float) -> tuple[float, str]:
    """
    Maturity adjustment for vanilla options.
    Long-dated options: long-run variance θ harder to hedge → wider.
    Very short-dated: jump risk dominates → moderately wider.
    """
    if T < 1 / 12:          # < 1 month
        return 1.30, f"T={T:.3f}Y < 1M — jump risk dominant (×1.30)"
    if T <= 2.0:
        return 1.00, f"T={T:.3f}Y — standard maturity (×1.00)"
    if T <= 5.0:
        return 1.50, f"T={T:.3f}Y > 2Y — long-dated, θ uncertainty (×1.50)"
    return 2.00, f"T={T:.3f}Y > 5Y — very long-dated, doubled spread (×2.00)"


def _maturity_multiplier_binary(T: float) -> tuple[float, str]:
    """
    Binary options: digital gamma spikes near expiry.
    The closer to expiry and the closer to ATM, the larger the gamma risk.
    """
    if T < 1 / 52:          # < 1 week
        return 3.50, f"T={T:.4f}Y < 1W — digital gamma extreme (×3.50)"
    if T < 1 / 12:          # < 1 month
        return 2.00, f"T={T:.3f}Y < 1M — digital gamma elevated (×2.00)"
    if T <= 1.0:
        return 1.00, f"T={T:.3f}Y — standard (×1.00)"
    return 1.30, f"T={T:.3f}Y > 1Y — long-dated binary (×1.30)"


def _atm_proximity_multiplier(S: float, K: float, T: float,
                               iv_mid: float) -> tuple[float, str]:
    """
    For binary options, spread widens when spot is near strike at expiry.
    Uses number of standard deviations from ATM as proxy.
    """
    if T <= 0 or iv_mid <= 0:
        return 1.0, "ATM proximity: unknown"
    sigma_T = iv_mid / 100.0 * np.sqrt(T)
    n_stdev = abs(np.log(S / K)) / sigma_T if sigma_T > 1e-8 else 99.0
    if n_stdev < 0.25:
        return 2.50, f"{n_stdev:.2f}σ from ATM — near-ATM digital risk (×2.50)"
    if n_stdev < 0.75:
        return 1.50, f"{n_stdev:.2f}σ from ATM — moderate digital risk (×1.50)"
    return 1.00, f"{n_stdev:.2f}σ from ATM — away-from-ATM (×1.00)"


def _greek_multiplier_vanilla(S: float, K: float, T: float, r: float, q: float,
                               params, option_type: str) -> tuple[float, str]:
    """
    Hedging cost adjustment based on Vega and Vanna.

    Vega ≈ vanilla hedge cost; Vanna (dVega/dS) measures skew hedging cost.
    Both are estimated via central finite differences.
    """
    try:
        dv   = 0.001          # bump in v0 for vega
        ds   = spot_bump = max(S * 0.005, 0.5)  # 0.5% spot bump for vanna

        p0   = vanilla_price(S, K, T, r, q, params, option_type)
        p_vu = vanilla_price(S, K, T, r, q, _bump_v0(params, +dv), option_type)
        p_vd = vanilla_price(S, K, T, r, q, _bump_v0(params, -dv), option_type)
        vega = (p_vu - p_vd) / (2 * dv)

        # Vanna: dVega/dS (central diff in S of vega)
        p_su_vu = vanilla_price(S + ds, K, T, r, q, _bump_v0(params, +dv), option_type)
        p_su_vd = vanilla_price(S + ds, K, T, r, q, _bump_v0(params, -dv), option_type)
        p_sd_vu = vanilla_price(S - ds, K, T, r, q, _bump_v0(params, +dv), option_type)
        p_sd_vd = vanilla_price(S - ds, K, T, r, q, _bump_v0(params, -dv), option_type)
        vega_up   = (p_su_vu - p_su_vd) / (2 * dv)
        vega_down = (p_sd_vu - p_sd_vd) / (2 * dv)
        vanna = (vega_up - vega_down) / (2 * ds)

        # Normalise: vega relative to spot, vanna relative to spot²/100
        norm_vega  = abs(vega)  / S
        norm_vanna = abs(vanna) * S / 100.0

        # Vanna contributes an additional spread if it is large
        vanna_extra = min(norm_vanna * 0.10, 0.50)   # cap contribution at 0.5×
        mult = 1.0 + vanna_extra
        return mult, (f"Vega={vega:.3f}, Vanna={vanna:.4f} → "
                      f"hedging cost multiplier (×{mult:.2f})")
    except Exception:
        return 1.0, "Greek calculation failed (×1.00)"


def _bump_v0(params, dv: float):
    """Return a copy of params with v0 (or v1_0+v2_0) bumped by dv."""
    if isinstance(params, HestonParams):
        import copy; p = copy.copy(params)
        p.v0 = max(p.v0 + dv, 1e-6)
        return p
    if isinstance(params, BatesParams):
        import copy; p = copy.copy(params)
        p.v0 = max(p.v0 + dv, 1e-6)
        return p
    if isinstance(params, DoubleHestonParams):
        import copy; p = copy.copy(params)
        p.v1_0 = max(p.v1_0 + dv / 2, 1e-6)
        p.v2_0 = max(p.v2_0 + dv / 2, 1e-6)
        return p
    return params


# ──────────────────────────────────────────────────────────────────────────
# Public quoting functions
# ──────────────────────────────────────────────────────────────────────────

def quote_vanilla(
    S: float, K: float, T: float, r: float, q: float,
    params,
    option_type: str = "call",
    underlying_type: Literal["index", "equity"] = "index",
    rmse: float | None = None,
) -> VanillaQuote:
    """
    Compute a full bid/offer quote for a European vanilla option.

    Parameters
    ----------
    S, K, T, r, q : standard option inputs
    params         : calibrated Heston/Bates/DoubleHeston parameters
    option_type    : "call" or "put"
    underlying_type: "index" or "equity" — drives the base spread table
    rmse           : calibration RMSE in vol% (from CalibrationResult.rmse)

    Returns
    -------
    VanillaQuote
    """
    mid_price = vanilla_price(S, K, T, r, q, params, option_type)
    mid_iv    = implied_vol(mid_price, S, K, T, r, q, option_type)
    if mid_iv is None or np.isnan(mid_iv):
        mid_iv = 0.20   # fallback for deep OTM/ITM

    mid_iv_pct = mid_iv * 100.0

    # Base half-spread
    base = _VANILLA_BASE[underlying_type]

    # Adjustment multipliers
    rmse_mult,  rmse_desc  = _rmse_multiplier(rmse)
    mat_mult,   mat_desc   = _maturity_multiplier_vanilla(T)
    greek_mult, greek_desc = _greek_multiplier_vanilla(S, K, T, r, q, params, option_type)

    half_spread = base * rmse_mult * mat_mult * greek_mult

    bid_iv_pct   = mid_iv_pct - half_spread
    offer_iv_pct = mid_iv_pct + half_spread

    bid_price   = bs_price(S, K, T, r, q, max(bid_iv_pct / 100.0, 1e-4), option_type)
    offer_price = bs_price(S, K, T, r, q, offer_iv_pct / 100.0, option_type)

    return VanillaQuote(
        mid_price=mid_price,
        bid_price=bid_price,
        offer_price=offer_price,
        mid_iv=mid_iv_pct,
        bid_iv=bid_iv_pct,
        offer_iv=offer_iv_pct,
        half_spread_iv=half_spread,
        spread_breakdown={
            "Base half-spread":      f"{base:.2f} vol%  ({underlying_type})",
            "RMSE adjustment":       rmse_desc,
            "Maturity adjustment":   mat_desc,
            "Greek / hedge cost":    greek_desc,
            "Final half-spread":     f"{half_spread:.3f} vol%  →  "
                                     f"total spread {2*half_spread:.3f} vol%",
        },
    )


def quote_binary(
    S: float, K: float, T: float, r: float, q: float,
    params,
    option_type: str = "call",
    binary_type: str = "cash",   # "cash" or "asset"
    rmse: float | None = None,
) -> BinaryQuote:
    """
    Compute a bid/offer quote for a binary (digital) option.
    The payoff is normalised to 1 (cash-or-nothing).

    Returns
    -------
    BinaryQuote  — prices as fractions of payoff  (×100 = pct of payoff)
    """
    from models import binary_cash_or_nothing, binary_asset_or_nothing
    if binary_type == "cash":
        mid_price = binary_cash_or_nothing(S, K, T, r, q, params, option_type)
    else:
        mid_price = binary_asset_or_nothing(S, K, T, r, q, params, option_type)

    # Mid IV for ATM proximity check
    try:
        atm_p  = vanilla_price(S, S, T, r, q, params, "call")
        atm_iv = implied_vol(atm_p, S, S, T, r, q, "call")
        if atm_iv is None or np.isnan(atm_iv):
            atm_iv = 0.20
    except Exception:
        atm_iv = 0.20

    # Base half-spread (in payoff % points)
    base = _BINARY_BASE["standard"]

    # Adjustments
    rmse_mult,  rmse_desc  = _rmse_multiplier(rmse)
    mat_mult,   mat_desc   = _maturity_multiplier_binary(T)
    atm_mult,   atm_desc   = _atm_proximity_multiplier(S, K, T, atm_iv * 100.0)

    half_spread_pct = base * rmse_mult * mat_mult * atm_mult   # in payoff % pts

    # Convert to price space: mid_price is in [0, e^{-rT}]
    # half_spread_pct/100 × e^{-rT} converts pts to price units
    df = np.exp(-r * T)
    half_spread_price = (half_spread_pct / 100.0) * df

    bid_price   = max(mid_price - half_spread_price, 0.0)
    offer_price = min(mid_price + half_spread_price, df)

    return BinaryQuote(
        mid_price=mid_price,
        bid_price=bid_price,
        offer_price=offer_price,
        half_spread_pct=half_spread_pct,
        spread_breakdown={
            "Base half-spread":      f"{base:.1f} payoff%  (standard binary)",
            "RMSE adjustment":       rmse_desc,
            "Maturity adjustment":   mat_desc,
            "ATM proximity":         atm_desc,
            "Final half-spread":     f"{half_spread_pct:.2f} payoff pts  →  "
                                     f"total spread {2*half_spread_pct:.2f} pts",
        },
    )


def quote_varswap(
    S: float, T: float, r: float, q: float,
    params,
    underlying_type: Literal["index", "equity"] = "index",
    rmse: float | None = None,
) -> VarSwapQuote:
    """
    Compute a bid/offer quote for a variance swap.
    Spread is in vol points on the fair vol strike.

    Returns
    -------
    VarSwapQuote
    """
    from models import variance_swap_strike
    mid_vol = variance_swap_strike(S, T, r, q, params)   # already in vol%

    base = _VARSWAP_BASE[underlying_type]

    rmse_mult, rmse_desc = _rmse_multiplier(rmse)

    # Maturity: longer tenors have more discretisation / jump risk
    if T < 1 / 12:
        mat_mult, mat_desc = 1.50, f"T={T:.3f}Y < 1M — jump/discrete risk (×1.50)"
    elif T <= 2.0:
        mat_mult, mat_desc = 1.00, f"T={T:.3f}Y — standard (×1.00)"
    elif T <= 5.0:
        mat_mult, mat_desc = 1.30, f"T={T:.3f}Y > 2Y — long-dated (×1.30)"
    else:
        mat_mult, mat_desc = 1.60, f"T={T:.3f}Y > 5Y — very long-dated (×1.60)"

    # Bates model: jump risk is already priced in — apply a small rebate
    # (the model explicitly captures jump risk, reducing uncertainty vs Heston)
    if isinstance(params, BatesParams):
        jump_mult, jump_desc = 0.85, "Bates model — jump risk priced in (×0.85)"
    else:
        jump_mult, jump_desc = 1.00, "Heston/DoubleHeston — no jump model (×1.00)"

    half_spread = base * rmse_mult * mat_mult * jump_mult

    bid_vol   = mid_vol - half_spread
    offer_vol = mid_vol + half_spread

    return VarSwapQuote(
        mid_vol=mid_vol,
        bid_vol=bid_vol,
        offer_vol=offer_vol,
        half_spread_vol=half_spread,
        spread_breakdown={
            "Base half-spread":      f"{base:.2f} vol pts  ({underlying_type})",
            "RMSE adjustment":       rmse_desc,
            "Maturity adjustment":   mat_desc,
            "Jump model credit":     jump_desc,
            "Final half-spread":     f"{half_spread:.3f} vol pts  →  "
                                     f"total spread {2*half_spread:.3f} vol pts",
        },
    )
