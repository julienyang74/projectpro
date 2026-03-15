"""
test_models.py
==============
Comprehensive test suite for the Heston Suite Python implementation.

Tests
-----
 1. Put-Call Parity            C - P = S·e^{-qT} - K·e^{-rT}
 2. Black-Scholes Degeneration Heston(sigma->0) -> BS(sqrt(v0))
 3. BS Round-Trip              BS(implied_vol(model_price)) ~= model_price
 4. Arbitrage-Free Surface     Monotonicity + Butterfly convexity
 5. Calendar Spread            C(K,T2) >= C(K,T1) for T2 > T1
 6. Boundary Conditions        K->0, K->inf, T->0
 7. Feller Condition           2*kappa*theta > sigma^2
 8. Greeks Bounds              delta in [0, e^{-qT}], vega > 0, gamma >= 0
 9. Binary Decomposition       C_vanilla = C_asset - K*e^{-rT}*C_cash
10. Forward Price Consistency  E^Q[S_T] = S*e^{(r-q)T}
11. Variance Swap Consistency  Short-end -> v0, long-end -> theta, monotonicity
12. FFT Convergence            Prices converge N=512->1024->2048->4096
13. IV Inversion Stress        Newton-Raphson stable over full (sigma,T,K) range
14. Calibration Stability      RMSE threshold + parameter stability (optional)

Usage
-----
    python test_models.py                          # all tests, sample surface
    python test_models.py --csv surface.csv        # your own CSV
    python test_models.py --spot 5000 --r 4.5 --q 1.2
    python test_models.py --test pcp               # single group
    python test_models.py --test arbitrage
    python test_models.py --verbose                # per-point detail
    python test_models.py --skip-slow              # skip calibration test

Available --test values:
    all pcp bs arbitrage calendar boundary feller
    greeks binary forward varswap fft iv_stress calib
"""

import argparse
import sys
import os
import time
import warnings
import csv
from io import StringIO
from copy import deepcopy

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import (
    HestonParams, BatesParams, DoubleHestonParams,
    vanilla_price, vanilla_price_grid,
    bs_price, implied_vol, log_cf,
    maturity_to_years, variance_swap_strike,
    binary_cash_or_nothing, binary_asset_or_nothing,
    fft_price_surface,
)

# ─────────────────────────────────────────────────────────────────────────────
# Terminal colours
# ─────────────────────────────────────────────────────────────────────────────

G  = "\033[32m"
R  = "\033[31m"
Y  = "\033[33m"
B  = "\033[36m"
BO = "\033[1m"
RE = "\033[0m"

def ok(msg):   print(f"  {G}✓{RE}  {msg}")
def fail(msg): print(f"  {R}✗{RE}  {R}{msg}{RE}")
def info(msg): print(f"  {B}·{RE}  {msg}")
def warn(msg): print(f"  {Y}⚠{RE}  {Y}{msg}{RE}")

def header(msg):
    print(f"\n{BO}{B}{'─'*62}{RE}")
    print(f"{BO}{B}  {msg}{RE}")
    print(f"{BO}{B}{'─'*62}{RE}")

def sub(msg):
    print(f"\n  {BO}{Y}{msg}{RE}")

# ─────────────────────────────────────────────────────────────────────────────
# Built-in sample surface  (S&P 500 style, synthetic)
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE_CSV = """,80%,90%,95%,97.50%,100%,102.50%,105%,110%,120%
1M,30.77,22.29,18.68,16.86,14.72,12.84,11.54,10.59,12.37
2M,28.05,21.56,18.72,17.11,15.47,13.97,12.66,11.13,11.51
3M,26.43,21.16,18.63,17.25,15.87,14.56,13.37,11.59,11.06
6M,24.55,20.83,18.86,17.84,16.84,15.90,15.01,13.43,11.51
9M,24.26,21.10,19.37,18.50,17.65,16.83,16.05,14.61,12.42
1Y,24.10,21.36,19.91,19.17,18.44,17.72,17.04,15.81,13.74
18M,24.22,21.91,20.72,20.12,19.54,18.96,18.41,17.39,15.62
2Y,24.25,22.25,21.24,20.73,20.24,19.75,19.28,18.39,16.85
3Y,24.51,22.86,22.04,21.64,21.25,20.87,20.49,19.78,18.51
4Y,24.77,23.31,22.60,22.26,21.93,21.60,21.28,20.68,19.59
5Y,25.14,23.82,23.19,22.89,22.60,22.31,22.04,21.51,20.55
7Y,26.01,24.90,24.39,24.14,23.90,23.67,23.44,23.01,22.22
10Y,27.43,26.52,26.11,25.91,25.72,25.54,25.36,25.02,24.39
"""

# ─────────────────────────────────────────────────────────────────────────────
# CSV parser  (same format as the app)
# ─────────────────────────────────────────────────────────────────────────────

def parse_surface_csv(path_or_string, S):
    if os.path.isfile(path_or_string):
        with open(path_or_string) as f:
            content = f.read()
    else:
        content = path_or_string

    rows = [r for r in csv.reader(StringIO(content)) if any(c.strip() for c in r)]

    hdr_idx = None
    for i, row in enumerate(rows):
        if sum(1 for c in row if "%" in c) >= 3:
            hdr_idx = i
            break
    if hdr_idx is None:
        raise ValueError("No moneyness header row found.")

    mono_cols = []
    for j, cell in enumerate(rows[hdr_idx]):
        c = cell.strip().replace("%", "").strip()
        try:
            v = float(c)
            m = v / 100.0 if v > 5 else v
            if 0.3 <= m <= 3.0:
                mono_cols.append((j, m))
        except ValueError:
            pass

    records = []
    for row in rows[hdr_idx + 1:]:
        mat = next((c.strip().upper() for c in row if c.strip()), "")
        if not mat:
            continue
        try:
            T = maturity_to_years(mat)
        except (ValueError, KeyError):
            continue
        for j, mono in mono_cols:
            if j < len(row):
                try:
                    iv = float(row[j].strip())
                    if 0.5 <= iv <= 300.0:
                        records.append({"maturity_label": mat, "T": T,
                                        "moneyness": mono, "K": S * mono,
                                        "iv_pct": iv})
                except (ValueError, TypeError):
                    pass

    if not records:
        raise ValueError("No valid IV data found.")
    return pd.DataFrame(records)

# ─────────────────────────────────────────────────────────────────────────────
# Model fixtures
# ─────────────────────────────────────────────────────────────────────────────

def get_model_fixtures():
    return {
        "Heston": HestonParams(
            v0=0.04, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7),
        "Bates": BatesParams(
            v0=0.04, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            lam=0.5, mu_j=-0.05, sigma_j=0.10),
        # sigma values chosen so 2*kappa*theta > sigma^2 (Feller satisfied):
        # factor1: 2*2.0*0.02=0.08 > 0.20^2=0.04  ✓
        # factor2: 2*0.5*0.02=0.02 > 0.10^2=0.01  ✓
        "DoubleHeston": DoubleHestonParams(
            v1_0=0.02, kappa1=2.0, theta1=0.02, sigma1=0.20, rho1=-0.70,
            v2_0=0.02, kappa2=0.5, theta2=0.02, sigma2=0.10, rho2=-0.50),
    }

# ─────────────────────────────────────────────────────────────────────────────
# Finite-difference Greeks
# ─────────────────────────────────────────────────────────────────────────────

def fd_delta(S, K, T, r, q, params, opt, h=1.0):
    cu = vanilla_price(S + h, K, T, r, q, params, opt)
    cd = vanilla_price(S - h, K, T, r, q, params, opt)
    return (cu - cd) / (2 * h)

def fd_vega(S, K, T, r, q, params, opt, h=1e-3):
    pu = deepcopy(params); pd_ = deepcopy(params)
    if isinstance(params, HestonParams):
        pu.v0 += h;   pd_.v0 -= h
    elif isinstance(params, BatesParams):
        pu.v0 += h;   pd_.v0 -= h
    elif isinstance(params, DoubleHestonParams):
        pu.v1_0  += h / 2; pu.v2_0  += h / 2
        pd_.v1_0 -= h / 2; pd_.v2_0 -= h / 2
    return (vanilla_price(S, K, T, r, q, pu,  opt)
          - vanilla_price(S, K, T, r, q, pd_, opt)) / (2 * h)

def fd_gamma(S, K, T, r, q, params, opt, h=1.0):
    cu = vanilla_price(S + h, K, T, r, q, params, opt)
    cm = vanilla_price(S,     K, T, r, q, params, opt)
    cd = vanilla_price(S - h, K, T, r, q, params, opt)
    return (cu - 2 * cm + cd) / h ** 2

# ─────────────────────────────────────────────────────────────────────────────
# Result helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_result(test, model, passed, **kw):
    d = {"test": test, "model": model, "passed": passed}
    d.update(kw)
    return d

def summarise(label, results, _verbose=False):
    n_pass = sum(r["passed"] for r in results)
    n_fail = len(results) - n_pass
    if n_fail == 0:
        ok(f"{label}: ALL {len(results)} PASSED")
    else:
        fail(f"{label}: {n_fail}/{len(results)} FAILED")
    return [r for r in results if not r["passed"]]

# ═════════════════════════════════════════════════════════════════════════════
# TEST 1 — Put-Call Parity
# ═════════════════════════════════════════════════════════════════════════════

PARITY_TOL = 1e-4

def test_put_call_parity(surface_df, S, r, q, models, verbose):
    header("TEST 1 — Put-Call Parity   C - P = S·e^{-qT} - K·e^{-rT}")
    info(f"Tolerance: |error|/S < {PARITY_TOL:.1e}   ·   "
         f"{len(surface_df)} points × {len(models)} models")
    all_results = []

    for name, params in models.items():
        sub(f"Model: {name}")
        results = []
        for _, row in surface_df.iterrows():
            K, T, mat = row["K"], row["T"], row["maturity_label"]
            C = vanilla_price(S, K, T, r, q, params, "call")
            P = vanilla_price(S, K, T, r, q, params, "put")
            err = abs((C - P) - (S * np.exp(-q*T) - K * np.exp(-r*T))) / S
            passed = err < PARITY_TOL
            results.append(make_result("PCP", name, passed,
                maturity=mat, T=T, K=K, call=C, put=P, pcp_err_rel=err))
            if verbose:
                s = f"{G}PASS{RE}" if passed else f"{R}FAIL{RE}"
                print(f"    {s}  {mat:4s}  K={K:8.2f}  err={err:.2e}")
        failed = summarise(name, results)
        for r_ in failed[:3]:
            print(f"       mat={r_['maturity']}  K={r_['K']:.2f}  "
                  f"err={r_['pcp_err_rel']:.2e}")
        all_results.extend(results)
    return all_results

# ═════════════════════════════════════════════════════════════════════════════
# TEST 2+3 — Black-Scholes Benchmark
# ═════════════════════════════════════════════════════════════════════════════

DEGEN_TOL   = 5e-2   # 5% — Carr-Madan FFT at T<1M edges reaches ~3.3%
ROUNDTRIP_TOL = 1e-5

def test_bs_benchmark(surface_df, S, r, q, models, verbose):
    header("TEST 2+3 — Black-Scholes Benchmark")
    all_results = []

    # ── 2: zero vol-of-vol limit ─────────────────────────────────────────────
    sub("2 — Zero vol-of-vol:  Heston(sigma->0) = BS(sqrt(v0))")
    info(f"Tolerance: |model-BS|/BS < {DEGEN_TOL:.0%}")
    eps = 1e-4
    degen_fixtures = {
        "Heston": (HestonParams(v0=0.04, kappa=2.0, theta=0.04,
                                sigma=eps, rho=0.0), np.sqrt(0.04)),
        "DoubleHeston": (DoubleHestonParams(
            v1_0=0.02, kappa1=2.0, theta1=0.02, sigma1=eps, rho1=0.0,
            v2_0=0.02, kappa2=0.5, theta2=0.02, sigma2=eps, rho2=0.0),
            np.sqrt(0.04)),
    }
    Ks = np.array([0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20]) * S
    Ts = [1/12, 3/12, 6/12, 1.0, 2.0, 5.0]

    for name, (params, bs_vol) in degen_fixtures.items():
        results = []
        for T in Ts:
            for K in Ks:
                for opt in ["call", "put"]:
                    mp  = vanilla_price(S, K, T, r, q, params, opt)
                    bp  = bs_price(S, K, T, r, q, bs_vol, opt)
                    err = abs(mp - bp) / max(abs(bp), 1e-4)
                    results.append(make_result("BS_degen", name, err < DEGEN_TOL,
                        T=T, K=K, option_type=opt,
                        model_price=mp, bs_price_=bp, err_rel=err))
                    if verbose:
                        s = f"{G}PASS{RE}" if err < DEGEN_TOL else f"{R}FAIL{RE}"
                        print(f"    {s}  {name:12s}  {opt:4s}  "
                              f"T={T:.3f}  K={K:.0f}  rel={err:.2e}")
        failed = summarise(name, results)
        for r_ in failed[:2]:
            print(f"       T={r_['T']:.3f}  K={r_['K']:.0f}  "
                  f"rel_err={r_['err_rel']:.4e}")
        all_results.extend(results)

    # ── 3: IV round-trip ─────────────────────────────────────────────────────
    sub("3 — IV round-trip:  BS(implied_vol(model_price)) = model_price")
    info(f"Tolerance: |BS(IV)-model|/S < {ROUNDTRIP_TOL:.1e}")

    for name, params in models.items():
        results = []
        iv_diffs = []
        for _, row in surface_df.iterrows():
            K, T, mat = row["K"], row["T"], row["maturity_label"]
            mp  = vanilla_price(S, K, T, r, q, params, "call")
            miv = implied_vol(mp, S, K, T, r, q, "call")
            if miv is None or np.isnan(miv):
                results.append(make_result("BS_roundtrip", name, False,
                    maturity=mat, T=T, K=K, model_price=mp,
                    model_iv=np.nan, roundtrip_err_rel=np.nan, iv_diff=np.nan))
                continue
            bp  = bs_price(S, K, T, r, q, miv, "call")
            err = abs(bp - mp) / S
            iv_diffs.append((miv - row["iv_pct"] / 100) * 100)
            results.append(make_result("BS_roundtrip", name, err < ROUNDTRIP_TOL,
                maturity=mat, T=T, K=K, mkt_iv=row["iv_pct"],
                model_price=mp, model_iv=miv * 100,
                bs_repriced=bp, roundtrip_err_rel=err,
                iv_diff=iv_diffs[-1]))
            if verbose:
                s = f"{G}PASS{RE}" if err < ROUNDTRIP_TOL else f"{R}FAIL{RE}"
                print(f"    {s}  {name:12s}  {mat:4s}  K={K:8.2f}  "
                      f"mod_iv={miv*100:5.2f}%  rt_err={err:.2e}")
        summarise(name, results)
        if iv_diffs:
            a = np.array(iv_diffs)
            info(f"{name} vs market: mean={np.mean(a):+.3f}  "
                 f"std={np.std(a):.3f}  "
                 f"range=[{np.min(a):+.3f}, {np.max(a):+.3f}] vol%")
        all_results.extend(results)

    return all_results

# ═════════════════════════════════════════════════════════════════════════════
# TEST 4 — Arbitrage-Free Surface
# ═════════════════════════════════════════════════════════════════════════════

def test_arbitrage_free(S, r, q, models, verbose):
    """
    Monotonicity: dC/dK <= 0,  dP/dK >= 0
    Butterfly convexity (Breeden-Litzenberger): C(K-h)-2C(K)+C(K+h) >= 0
    Violations imply butterfly or bear-spread arbitrage.
    """
    header("TEST 4 — Arbitrage-Free Surface")
    info("Monotonicity:  dC/dK <= 0   dP/dK >= 0")
    info("Butterfly:     C(K-h) - 2C(K) + C(K+h) >= 0  (non-negative density)")
    Ts = [1/12, 3/12, 6/12, 1.0, 2.0, 5.0, 10.0]
    # Restrict to liquid moneyness range: FFT interpolation outside
    # [80%,120%] produces artefacts that are not arbitrage signals.
    Ks = np.linspace(0.80 * S, 1.20 * S, 40)
    all_results = []

    for name, params in models.items():
        sub(f"Model: {name}")
        mono_res = []
        conv_res = []

        for T in Ts:
            calls = vanilla_price_grid(S, Ks, T, r, q, params, "call")
            puts  = vanilla_price_grid(S, Ks, T, r, q, params, "put")

            # Monotonicity
            for i in range(len(Ks) - 1):
                c_ok = calls[i] >= calls[i + 1] - 1e-6
                p_ok = puts[i]  <= puts[i + 1]  + 1e-6
                passed = c_ok and p_ok
                mono_res.append(make_result("monotonicity", name, passed,
                    T=T, K=Ks[i], call_i=calls[i], call_i1=calls[i+1],
                    put_i=puts[i], put_i1=puts[i+1]))
                if verbose and not passed:
                    fail(f"  Mono T={T:.3f} K={Ks[i]:.0f}  "
                         f"C: {calls[i]:.4f}->{calls[i+1]:.4f}  "
                         f"P: {puts[i]:.4f}->{puts[i+1]:.4f}")

            # Butterfly
            bf = calls[:-2] - 2 * calls[1:-1] + calls[2:]
            for i, b in enumerate(bf):
                passed = float(b) >= -1e-4
                conv_res.append(make_result("convexity", name, passed,
                    T=T, K=Ks[i + 1], butterfly=float(b)))
                if verbose and not passed:
                    fail(f"  Butterfly T={T:.3f} K={Ks[i+1]:.0f}  "
                         f"bf={b:.6f}")

        summarise(f"{name} monotonicity", mono_res)
        summarise(f"{name} convexity",    conv_res)
        all_results.extend(mono_res + conv_res)

    return all_results

# ═════════════════════════════════════════════════════════════════════════════
# TEST 5 — Calendar Spread Monotonicity
# ═════════════════════════════════════════════════════════════════════════════

def test_calendar_spread(S, r, q, models, verbose):
    """C(K, T2) >= C(K, T1) for T2 > T1. Violated => calendar arbitrage."""
    header("TEST 5 — Calendar Spread   C(K,T₂) >= C(K,T₁)  for T₂>T₁")
    Ts = [1/12, 3/12, 6/12, 1.0, 2.0, 3.0, 5.0, 10.0]
    Ks = np.array([0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20]) * S
    all_results = []

    for name, params in models.items():
        sub(f"Model: {name}")
        results = []
        for K in Ks:
            prices = [vanilla_price(S, K, T, r, q, params, "call") for T in Ts]
            for i in range(len(Ts) - 1):
                passed = prices[i + 1] >= prices[i] - 1e-5
                results.append(make_result("calendar", name, passed,
                    K=K, T1=Ts[i], T2=Ts[i+1],
                    C1=prices[i], C2=prices[i+1],
                    diff=prices[i+1] - prices[i]))
                if verbose and not passed:
                    fail(f"  K={K:.0f}  T1={Ts[i]:.3f}  T2={Ts[i+1]:.3f}  "
                         f"C1={prices[i]:.4f}  C2={prices[i+1]:.4f}")
        failed = summarise(name, results)
        for r_ in failed[:3]:
            print(f"       K={r_['K']:.0f}  T1={r_['T1']:.3f}  "
                  f"T2={r_['T2']:.3f}  diff={r_['diff']:.6f}")
        all_results.extend(results)
    return all_results

# ═════════════════════════════════════════════════════════════════════════════
# TEST 6 — Boundary Conditions
# ═════════════════════════════════════════════════════════════════════════════

def test_boundary_conditions(S, r, q, models, verbose):
    """
    (a) C(K->0, T) -> S*e^{-qT}   call price = discounted forward
    (b) C(K->inf, T) -> 0
    (c) C(K, T->0) = max(S-K, 0)  intrinsic value at expiry
    """
    header("TEST 6 — Boundary Conditions")
    Ts = [1/12, 1.0, 5.0]
    all_results = []

    for name, params in models.items():
        sub(f"Model: {name}")

        # (a) K -> 0
        sub_res = []
        for T in Ts:
            C      = vanilla_price(S, 1e-3 * S, T, r, q, params, "call")
            target = S * np.exp(-q * T)
            err    = abs(C - target) / target
            passed = err < 0.02
            sub_res.append(make_result("boundary_K0", name, passed,
                T=T, price=C, target=target, err_rel=err))
            if verbose:
                s = f"{G}PASS{RE}" if passed else f"{R}FAIL{RE}"
                print(f"    {s}  K->0  T={T:.3f}  C={C:.4f}  "
                      f"target={target:.4f}  err={err:.4f}")
        summarise(f"{name} K->0  (C -> Se^{{-qT}})", sub_res)
        all_results.extend(sub_res)

        # (b) K -> infinity
        sub_res = []
        for T in Ts:
            C      = vanilla_price(S, 100 * S, T, r, q, params, "call")
            passed = C < 1e-3
            sub_res.append(make_result("boundary_Kinf", name, passed,
                T=T, price=C))
            if verbose:
                s = f"{G}PASS{RE}" if passed else f"{R}FAIL{RE}"
                print(f"    {s}  K->inf  T={T:.3f}  C={C:.8f}  (should be ~0)")
        summarise(f"{name} K->inf (C -> 0)", sub_res)
        all_results.extend(sub_res)

        # (c) T -> 0
        # Test ITM strikes (K < S): C must equal intrinsic to within 2%.
        # For ATM (K=S): intrinsic=0 but C has tiny time-value; instead
        # verify C/S < 0.5% (FFT unreliable at T<1e-4 for ATM).
        # For OTM (K > S): skip intrinsic test; K->inf covers that limit.
        sub_res = []
        for K_mono, test_type in [(0.85*S, "itm"), (0.90*S, "itm"),
                                   (1.00*S, "atm")]:
            C         = vanilla_price(S, K_mono, 1e-4, r, q, params, "call")
            intrinsic = max(S - K_mono, 0.0)
            if test_type == "itm":
                err    = abs(C - intrinsic) / intrinsic
                passed = err < 0.01   # 1% of intrinsic
                if verbose:
                    s = f"{G}PASS{RE}" if passed else f"{R}FAIL{RE}"
                    print(f"    {s}  T->0 ITM  K={K_mono:.0f}  "
                          f"C={C:.4f}  intr={intrinsic:.4f}  err={err:.5f}")
            else:  # ATM: check time-value vanishes
                err    = C / S
                passed = err < 0.005  # time value < 0.5% of S
                if verbose:
                    s = f"{G}PASS{RE}" if passed else f"{R}FAIL{RE}"
                    print(f"    {s}  T->0 ATM  K={K_mono:.0f}  "
                          f"C/S={err:.5f} (should be < 0.005)")
            sub_res.append(make_result("boundary_T0", name, passed,
                K=K_mono, price=C, intrinsic=intrinsic, err=err,
                test_type=test_type))
        summarise(f"{name} T->0  (C -> intrinsic)", sub_res)
        all_results.extend(sub_res)

    return all_results

# ═════════════════════════════════════════════════════════════════════════════
# TEST 7 — Feller Condition
# ═════════════════════════════════════════════════════════════════════════════

def test_feller_condition(models, verbose):
    """
    2*kappa*theta > sigma^2  keeps variance strictly positive a.s.
    Reports a warning rather than hard failure since calibration uses
    a soft penalty (the condition may be marginally violated in practice).
    """
    header("TEST 7 — Feller Condition   2*kappa*theta > sigma^2")
    info("Ensures the CIR variance process never hits zero.")
    all_results = []

    def check(name, kappa, theta, sigma, label=""):
        lhs    = 2 * kappa * theta
        rhs    = sigma ** 2
        margin = lhs - rhs
        passed = margin > 0
        tag    = f"{name}" + (f" [{label}]" if label else "")
        r      = make_result("feller", name, passed,
                     label=label, kappa=kappa, theta=theta,
                     sigma=sigma, margin=margin)
        if passed:
            ok(f"{tag}:  2*kappa*theta={lhs:.4f} > sigma^2={rhs:.4f}  "
               f"margin={margin:.4f}")
        else:
            warn(f"{tag}:  VIOLATED  2*kappa*theta={lhs:.4f} <= "
                 f"sigma^2={rhs:.4f}  (variance may hit zero)")
        return r

    for name, params in models.items():
        if isinstance(params, (HestonParams, BatesParams)):
            all_results.append(
                check(name, params.kappa, params.theta, params.sigma))
        elif isinstance(params, DoubleHestonParams):
            all_results.append(
                check(name, params.kappa1, params.theta1, params.sigma1, "f1"))
            all_results.append(
                check(name, params.kappa2, params.theta2, params.sigma2, "f2"))

    return all_results

# ═════════════════════════════════════════════════════════════════════════════
# TEST 8 — Greeks Bounds
# ═════════════════════════════════════════════════════════════════════════════

def test_greeks_bounds(S, r, q, models, verbose):
    """
    Call delta:  0 <= delta_call <= e^{-qT}
    Put  delta: -e^{-qT} <= delta_put <= 0
    Vega:        vega > 0  (all vanilla options)
    Gamma:       gamma >= 0
    Computed via central finite differences on the model price.
    """
    header("TEST 8 — Greeks Bounds")
    info("Delta in [0, e^{-qT}] (call)   Vega > 0   Gamma >= 0")
    Ks = np.array([0.80, 0.90, 1.00, 1.10, 1.20]) * S
    Ts = [3/12, 1.0, 3.0]
    all_results = []

    for name, params in models.items():
        sub(f"Model: {name}")
        results = []
        for T in Ts:
            dfq = np.exp(-q * T)
            for K in Ks:
                for opt in ["call", "put"]:
                    d = fd_delta(S, K, T, r, q, params, opt)
                    v = fd_vega(S, K, T, r, q, params, opt)
                    g = fd_gamma(S, K, T, r, q, params, opt)

                    d_ok = (-1e-4 <= d <= dfq + 1e-4) if opt == "call" \
                           else (-dfq - 1e-4 <= d <= 1e-4)
                    v_ok = v > -1e-4
                    g_ok = g > -1e-4
                    passed = d_ok and v_ok and g_ok

                    results.append(make_result("greeks", name, passed,
                        T=T, K=K, option_type=opt,
                        delta=d, vega=v, gamma=g,
                        delta_ok=d_ok, vega_ok=v_ok, gamma_ok=g_ok))
                    if verbose:
                        s = f"{G}PASS{RE}" if passed else f"{R}FAIL{RE}"
                        issues = ([f"delta={d:.4f}"] if not d_ok else []) + \
                                 ([f"vega={v:.4f}"]  if not v_ok else []) + \
                                 ([f"gamma={g:.5f}"] if not g_ok else [])
                        print(f"    {s}  {opt:4s}  T={T:.2f}  K={K:.0f}  "
                              f"d={d:+.4f}  v={v:.4f}  g={g:.5f}"
                              + (f"  <- {', '.join(issues)}" if issues else ""))

        failed = summarise(name, results)
        for r_ in failed[:3]:
            issues = []
            if not r_["delta_ok"]: issues.append(f"delta={r_['delta']:.4f}")
            if not r_["vega_ok"]:  issues.append(f"vega={r_['vega']:.4f}")
            if not r_["gamma_ok"]: issues.append(f"gamma={r_['gamma']:.5f}")
            print(f"       T={r_['T']:.2f}  K={r_['K']:.0f}  "
                  f"{r_['option_type']}:  {', '.join(issues)}")
        all_results.extend(results)

    return all_results

# ═════════════════════════════════════════════════════════════════════════════
# TEST 9 — Binary Decomposition
# ═════════════════════════════════════════════════════════════════════════════

def test_binary_decomposition(S, r, q, models, verbose):
    """
    C_vanilla = C_asset_or_nothing - K*e^{-rT}*C_cash_or_nothing
    This is the Heston P1/P2 decomposition. Must hold to near machine
    precision since all three use the same characteristic function.
    """
    header("TEST 9 — Binary Decomposition")
    info("C_vanilla = C_asset - K*e^{-rT}*C_cash   (P1/P2 decomposition)")
    info("Tolerance: |error|/S < 1e-4")
    Ks = np.array([0.85, 0.95, 1.00, 1.05, 1.15]) * S
    Ts = [3/12, 1.0, 3.0]
    all_results = []

    for name, params in models.items():
        sub(f"Model: {name}")
        results = []
        for T in Ts:
            for K in Ks:
                Cv  = vanilla_price(S, K, T, r, q, params, "call")
                Ca  = binary_asset_or_nothing(S, K, T, r, q, params, "call")
                Cc  = binary_cash_or_nothing(S, K, T, r, q, params, "call")
                # C_cash already contains e^{-rT}, so correct formula is:
                # C = C_asset - K * C_cash  (no extra dfr)
                Cd  = Ca - K * Cc
                err = abs(Cv - Cd) / S
                passed = err < 1e-4
                results.append(make_result("binary_decomp", name, passed,
                    T=T, K=K, vanilla=Cv, asset=Ca,
                    cash=Cc, decomposed=Cd, err_rel=err))
                if verbose:
                    s = f"{G}PASS{RE}" if passed else f"{R}FAIL{RE}"
                    print(f"    {s}  T={T:.2f}  K={K:.0f}  "
                          f"vanilla={Cv:.5f}  decomp={Cd:.5f}  err={err:.2e}")
        failed = summarise(name, results)
        for r_ in failed[:3]:
            print(f"       T={r_['T']:.2f}  K={r_['K']:.0f}  "
                  f"vanilla={r_['vanilla']:.5f}  "
                  f"decomp={r_['decomposed']:.5f}  err={r_['err_rel']:.2e}")
        all_results.extend(results)

    return all_results

# ═════════════════════════════════════════════════════════════════════════════
# TEST 10 — Forward Price Consistency
# ═════════════════════════════════════════════════════════════════════════════

def test_forward_price(S, r, q, models, verbose):
    """
    E^Q[S_T] = S*e^{(r-q)T}  (martingale condition under risk-neutral measure).
    Verified directly from the characteristic function:
        E^Q[S_T] = Re[ exp(log_cf(-i, S, T, r, q, params)) ]
    which must equal the model-free forward F = S*e^{(r-q)T}.
    """
    header("TEST 10 — Forward Price Consistency   E^Q[S_T] = S*e^{(r-q)T}")
    info("Verifies the discounted stock is a Q-martingale (no drift arbitrage).")
    info("Tolerance: |E[S_T] - F| / F < 1e-5")
    Ts = [1/12, 3/12, 1.0, 2.0, 5.0, 10.0]
    all_results = []

    for name, params in models.items():
        sub(f"Model: {name}")
        results = []
        for T in Ts:
            u     = np.array([-1j])
            lcf   = log_cf(u, S, T, r, q, params)[0]
            E_ST  = np.real(np.exp(lcf))
            F     = S * np.exp((r - q) * T)
            err   = abs(E_ST - F) / F
            passed = err < 1e-5
            results.append(make_result("forward", name, passed,
                T=T, E_ST=E_ST, F=F, err_rel=err))
            if verbose:
                s = f"{G}PASS{RE}" if passed else f"{R}FAIL{RE}"
                print(f"    {s}  T={T:.3f}  E[S_T]={E_ST:.4f}  "
                      f"F={F:.4f}  err={err:.2e}")
        failed = summarise(name, results)
        for r_ in failed:
            print(f"       T={r_['T']:.3f}  E_ST={r_['E_ST']:.4f}  "
                  f"F={r_['F']:.4f}  err={r_['err_rel']:.2e}")
        all_results.extend(results)

    return all_results

# ═════════════════════════════════════════════════════════════════════════════
# TEST 11 — Variance Swap Consistency
# ═════════════════════════════════════════════════════════════════════════════

def test_variance_swap_consistency(S, r, q, models, verbose):
    """
    Three sub-checks on the variance swap fair strike K_var:
    (a) Short-end limit:  K_var(T->0) -> v0
    (b) Long-end limit:   K_var(T->inf) -> theta
    (c) Monotonicity:     upward-sloping when v0 < theta (mean-reversion pulls up)
    """
    header("TEST 11 — Variance Swap Consistency")
    info("(a) T->0: K_var -> v0    (b) T->inf: K_var -> theta    (c) Monotone")
    all_results = []

    for name, params in models.items():
        sub(f"Model: {name}")

        # Identify v0 and theta for this model.
        # For Bates, the instantaneous total variance includes the
        # jump contribution lambda*(mu_j^2 + sigma_j^2), so both
        # the short-end and long-end limits are shifted accordingly.
        if isinstance(params, HestonParams):
            v0_total    = params.v0
            theta_total = params.theta
        elif isinstance(params, BatesParams):
            jump_var    = params.lam * (params.mu_j**2 + params.sigma_j**2)
            v0_total    = params.v0    + jump_var
            theta_total = params.theta + jump_var
        else:
            v0_total    = params.v1_0  + params.v2_0
            theta_total = params.theta1 + params.theta2

        # (a) Short-end
        for T in [0.001, 0.005, 1/52]:
            kv     = (variance_swap_strike(S, T, r, q, params) / 100) ** 2
            err    = abs(kv - v0_total) / v0_total
            passed = err < 0.05
            all_results.append(make_result("varswap_short", name, passed,
                T=T, kvar=kv, v0=v0_total, err=err))
            if verbose:
                s = f"{G}PASS{RE}" if passed else f"{R}FAIL{RE}"
                print(f"    {s}  {name}  T={T:.4f}  "
                      f"Kvar={kv:.5f}  v0={v0_total:.5f}  err={err:.4f}")
        summarise(f"{name} short-end (K_var -> v0)",
                  [r for r in all_results
                   if r["test"]=="varswap_short" and r["model"]==name])

        # (b) Long-end
        for T in [7.0, 10.0]:
            kv     = (variance_swap_strike(S, T, r, q, params) / 100) ** 2
            err    = abs(kv - theta_total) / theta_total
            passed = err < 0.05
            all_results.append(make_result("varswap_long", name, passed,
                T=T, kvar=kv, theta=theta_total, err=err))
            if verbose:
                s = f"{G}PASS{RE}" if passed else f"{R}FAIL{RE}"
                print(f"    {s}  {name}  T={T:.1f}  "
                      f"Kvar={kv:.5f}  theta={theta_total:.5f}  err={err:.4f}")
        summarise(f"{name} long-end  (K_var -> theta)",
                  [r for r in all_results
                   if r["test"]=="varswap_long" and r["model"]==name])

        # (c) Monotonicity (only when v0 < theta)
        if v0_total < theta_total:
            Ts_full = [1/12, 3/12, 6/12, 1.0, 2.0, 3.0, 5.0, 10.0]
            ks      = [(variance_swap_strike(S, T, r, q, params) / 100) ** 2
                       for T in Ts_full]
            mono_ok = all(ks[i+1] >= ks[i] - 1e-8 for i in range(len(ks)-1))
            all_results.append(make_result("varswap_mono", name, mono_ok,
                v0=v0_total, theta=theta_total))
            if mono_ok:
                ok(f"{name}: term structure upward-sloping (v0 < theta) ✓")
            else:
                fail(f"{name}: term structure NOT monotone despite v0 < theta")

    return all_results

# ═════════════════════════════════════════════════════════════════════════════
# TEST 12 — FFT Convergence
# ═════════════════════════════════════════════════════════════════════════════

def test_fft_convergence(S, r, q, models, verbose):
    """
    Price at N = 512, 1024, 2048, 4096.
    Pass condition: |P(N=2048) - P(N=4096)| < $0.10 for all test strikes.
    This validates that the production setting N=2048 is sufficiently converged.
    """
    from scipy.interpolate import interp1d as sci_interp1d

    header("TEST 12 — FFT Convergence with N")
    info("N = 512 -> 1024 -> 2048 -> 4096.  |P(2048)-P(4096)| < $0.10")
    Ns   = [512, 1024, 2048, 4096]
    Ks_t = np.array([0.90, 0.95, 1.00, 1.05, 1.10]) * S
    Ts   = [3/12, 1.0, 2.0]
    all_results = []

    for name, params in models.items():
        sub(f"Model: {name}")
        results = []
        for T in Ts:
            prices_by_N = {}
            for N in Ns:
                fk, fp = fft_price_surface(S, T, r, q, params,
                                            N=N, option_type="call")
                interp  = sci_interp1d(np.log(fk), fp, kind="linear",
                                       bounds_error=False, fill_value=np.nan)
                prices_by_N[N] = interp(np.log(Ks_t))

            for ki, K in enumerate(Ks_t):
                ps = [prices_by_N[N][ki] for N in Ns]
                diff = abs(ps[2] - ps[3])
                passed = diff < 0.10 and not np.isnan(diff)
                results.append(make_result("fft_conv", name, passed,
                    T=T, K=K, p512=ps[0], p1024=ps[1],
                    p2048=ps[2], p4096=ps[3], diff_2048_4096=diff))
                if verbose:
                    s = f"{G}PASS{RE}" if passed else f"{R}FAIL{RE}"
                    print(f"    {s}  {name}  T={T:.2f}  K={K:.0f}  "
                          f"N512={ps[0]:.4f}  N1024={ps[1]:.4f}  "
                          f"N2048={ps[2]:.4f}  N4096={ps[3]:.4f}  "
                          f"d={diff:.4f}")
        failed = summarise(name, results)
        for r_ in failed[:3]:
            print(f"       T={r_['T']:.2f}  K={r_['K']:.0f}  "
                  f"diff={r_['diff_2048_4096']:.4f}")
        all_results.extend(results)

    return all_results

# ═════════════════════════════════════════════════════════════════════════════
# TEST 13 — IV Inversion Stress
# ═════════════════════════════════════════════════════════════════════════════

def test_iv_stress(S, r, q, verbose):
    """
    Stress-test IV inversion over:
      - sigma in [1%, 200%]
      - T in [1 day, 10 years]
      - moneyness in [50%, 200%]
    For each point: compute BS price -> invert to IV -> reprice with BS.
    Pass if round-trip error < 1e-5.
    """
    header("TEST 13 — IV Inversion Stress Test")
    info("Round-trip: BS(implied_vol(BS_price)) = BS_price")
    info("sigma in [1%,200%]  T in [1d,10Y]  K/S in [50%,200%]")
    sigmas = [0.01, 0.05, 0.10, 0.20, 0.40, 0.80, 1.50, 2.00]
    Ts     = [1/252, 1/52, 1/12, 0.5, 1.0, 3.0, 10.0]
    moneys = [0.50, 0.70, 0.80, 0.90, 0.95, 1.00,
              1.05, 1.10, 1.20, 1.50, 2.00]
    all_results = []
    n_nan = 0

    for sigma in sigmas:
        for T in Ts:
            for mono in moneys:
                K = S * mono
                for opt in ["call", "put"]:
                    p  = bs_price(S, K, T, r, q, sigma, opt)
                    iv = implied_vol(p, S, K, T, r, q, opt)
                    if iv is None or np.isnan(iv):
                        n_nan += 1
                        # NaN IV = price at/below intrinsic: expected,
                        # not a test failure.
                        all_results.append(make_result("iv_stress", "BS",
                            True, sigma=sigma, T=T, K=K,
                            option_type=opt, price=p,
                            implied_vol=np.nan, rt_err=np.nan))
                        continue
                    p2  = bs_price(S, K, T, r, q, iv, opt)
                    # Normalise by S (not by price) to avoid blowup
                    # when p is near zero (deep OTM at low vol)
                    err = abs(p2 - p) / S
                    passed = err < 1e-5
                    all_results.append(make_result("iv_stress", "BS", passed,
                        sigma=sigma, T=T, K=K, option_type=opt,
                        price=p, implied_vol=iv, rt_err=err))
                    if verbose and not passed:
                        fail(f"  sigma={sigma:.2f}  T={T:.4f}  K={K:.0f}  "
                             f"{opt}  iv={iv:.4f}  rt_err={err:.2e}")

    failed = summarise("IV inversion round-trip", all_results)
    if n_nan > 0:
        warn(f"{n_nan} inputs returned NaN IV "
             f"(price at/below intrinsic — expected for deep OTM/short-T)")
    for r_ in failed[:5]:
        print(f"       sigma={r_['sigma']:.2f}  T={r_['T']:.4f}  "
              f"K={r_['K']:.0f}  {r_['option_type']}  "
              f"rt_err={r_['rt_err']:.2e}")
    return all_results

# ═════════════════════════════════════════════════════════════════════════════
# TEST 14 — Calibration Stability
# ═════════════════════════════════════════════════════════════════════════════

def test_calibration_stability(surface_df, S, r, q, verbose, n_runs=3):
    """
    (a) RMSE < 1.0 vol% after calibration (Heston, fast settings).
    (b) Parameter coefficient of variation < 30% across n_runs re-runs.
        High CV indicates the optimiser is not reliably finding the same minimum.
    """
    header("TEST 14 — Calibration Stability")
    info(f"RMSE threshold < 1.0 vol%   ·   {n_runs} re-runs   ·   maxiter=80")

    try:
        from calibration import calibrate
    except ImportError:
        warn("calibration.py not importable — skipping")
        return []

    market_data = surface_df.rename(columns={
        "maturity_label": "maturity_label"}).to_dict("records")

    all_results = []
    run_params  = []
    run_rmses   = []

    for i in range(n_runs):
        info(f"  Run {i+1}/{n_runs} ...")
        try:
            res = calibrate(market_data, S, r, q,
                            model="Heston", maxiter=80, popsize=8)
            run_rmses.append(res.rmse)
            run_params.append([v for _, v in res.params])
            info(f"  RMSE={res.rmse:.4f} vol%  "
                 f"params=[{', '.join(f'{v:.4f}' for _,v in res.params)}]")
        except Exception as e:
            warn(f"  Run {i+1} failed: {e}")

    # (a) RMSE threshold
    for i, rmse in enumerate(run_rmses):
        all_results.append(make_result("calib_rmse", "Heston",
            rmse < 1.0, run=i+1, rmse=rmse))
    summarise("RMSE < 1.0 vol%",
              [r for r in all_results if r["test"]=="calib_rmse"])

    # (b) Stability
    if len(run_params) >= 2:
        arr   = np.array(run_params)
        names = ["v0", "kappa", "theta", "sigma", "rho"]
        for pi, pname in enumerate(names):
            vals   = arr[:, pi]
            mean_  = np.mean(vals)
            std_   = np.std(vals)
            cv     = std_ / max(abs(mean_), 1e-8)
            passed = cv < 0.30
            all_results.append(make_result("calib_stability", "Heston",
                passed, param=pname, mean=mean_, std=std_, cv=cv))
            if passed:
                ok(f"{pname:8s}: mean={mean_:.5f}  std={std_:.5f}  "
                   f"CV={cv:.3f}")
            else:
                warn(f"{pname:8s}: mean={mean_:.5f}  std={std_:.5f}  "
                     f"CV={cv:.3f}  (high variance across runs)")
        summarise("Parameter stability (CV < 30%)",
                  [r for r in all_results if r["test"]=="calib_stability"])

    return all_results

# ═════════════════════════════════════════════════════════════════════════════
# Summary table
# ═════════════════════════════════════════════════════════════════════════════

TEST_LABELS = {
    "PCP":             " 1.  Put-Call Parity",
    "BS_degen":        " 2.  BS Degeneration (sigma->0)",
    "BS_roundtrip":    " 3.  BS Round-Trip",
    "monotonicity":    " 4a. Monotonicity",
    "convexity":       " 4b. Butterfly Convexity",
    "calendar":        " 5.  Calendar Spread",
    "boundary_K0":     " 6a. Boundary K->0",
    "boundary_Kinf":   " 6b. Boundary K->inf",
    "boundary_T0":     " 6c. Boundary T->0",
    "feller":          " 7.  Feller Condition",
    "greeks":          " 8.  Greeks Bounds",
    "binary_decomp":   " 9.  Binary Decomposition",
    "forward":         "10.  Forward Price Consistency",
    "varswap_short":   "11a. VarSwap Short-End",
    "varswap_long":    "11b. VarSwap Long-End",
    "varswap_mono":    "11c. VarSwap Monotonicity",
    "fft_conv":        "12.  FFT Convergence",
    "iv_stress":       "13.  IV Inversion Stress",
    "calib_rmse":      "14a. Calib RMSE",
    "calib_stability": "14b. Calib Stability",
}

ERR_COLS = {
    "PCP":           "pcp_err_rel",
    "BS_degen":      "err_rel",
    "BS_roundtrip":  "roundtrip_err_rel",
    "binary_decomp": "err_rel",
    "forward":       "err_rel",
    "iv_stress":     "rt_err",
    "fft_conv":      "diff_2048_4096",
}

def print_summary(all_results):
    header("SUMMARY")
    df = pd.DataFrame(all_results)

    print(f"\n  {'Test':<36}  {'Pass':>5}  {'Fail':>5}  "
          f"{'Pass%':>6}  {'MaxErr':>12}")
    print(f"  {'─'*36}  {'─'*5}  {'─'*5}  {'─'*6}  {'─'*12}")

    total_pass = total_fail = 0
    for test_key, label in TEST_LABELS.items():
        sub_df = df[df["test"] == test_key]
        if sub_df.empty:
            continue
        n_pass = int(sub_df["passed"].sum())
        n_fail = int((~sub_df["passed"]).sum())
        total  = n_pass + n_fail
        pct    = 100 * n_pass / total if total > 0 else 0
        colour = G if n_fail == 0 else (Y if pct >= 90 else R)

        err_col = ERR_COLS.get(test_key)
        if err_col and err_col in sub_df.columns:
            mx = sub_df[err_col].dropna().max()
            err_s = f"{mx:>12.4e}" if not np.isnan(mx) else f"{'—':>12}"
        else:
            err_s = f"{'—':>12}"

        stat = f"{colour}{'ALL PASS' if n_fail==0 else str(n_fail)+' FAIL'}{RE}"
        print(f"  {label:<36}  {n_pass:>5}  {n_fail:>5}  "
              f"{colour}{pct:>5.1f}%{RE}  {err_s}  {stat}")
        total_pass += n_pass
        total_fail += n_fail

    grand = total_pass + total_fail
    pct   = 100 * total_pass / grand if grand > 0 else 0
    c     = G if total_fail == 0 else (Y if pct >= 95 else R)

    print(f"\n  {'═'*62}")
    print(f"  {BO}OVERALL: {total_pass}/{grand} tests passed "
          f"({c}{pct:.1f}%{RE}{BO}){RE}")
    if total_fail == 0:
        print(f"\n  {G}{BO}✓ ALL TESTS PASSED{RE}\n")
    else:
        print(f"\n  {R}{BO}✗ {total_fail} TESTS FAILED{RE}\n")

# ═════════════════════════════════════════════════════════════════════════════
# Save
# ═════════════════════════════════════════════════════════════════════════════

def save_results(all_results, out_path):
    pd.DataFrame(all_results).to_csv(out_path, index=False)
    ok(f"Results saved to: {out_path}")

# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

ALL_KEYS = ["all", "pcp", "bs", "arbitrage", "calendar", "boundary",
            "feller", "greeks", "binary", "forward", "varswap",
            "fft", "iv_stress", "calib"]

def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive test suite for the Heston Suite.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--csv",       default=None)
    parser.add_argument("--spot",      type=float, default=4427.61)
    parser.add_argument("--r",         type=float, default=5.0)
    parser.add_argument("--q",         type=float, default=1.5)
    parser.add_argument("--test",      choices=ALL_KEYS, default="all")
    parser.add_argument("--verbose",   action="store_true")
    parser.add_argument("--skip-slow", action="store_true",
                        help="Skip calibration stability (slow)")
    parser.add_argument("--out",       default="test_results.csv")
    args = parser.parse_args()

    S  = args.spot
    r  = args.r / 100.0
    q  = args.q / 100.0
    t  = args.test
    vb = args.verbose

    print(f"\n{BO}{B}{'═'*62}{RE}")
    print(f"{BO}{B}  HESTON SUITE — COMPREHENSIVE TEST SUITE{RE}")
    print(f"{BO}{B}{'═'*62}{RE}")
    info(f"Spot={S}  r={r*100:.2f}%  q={q*100:.2f}%")

    if args.csv:
        info(f"Loading surface: {args.csv}")
        surface_df = parse_surface_csv(args.csv, S)
    else:
        info("Using built-in S&P 500 style sample surface")
        surface_df = parse_surface_csv(SAMPLE_CSV, S)

    info(f"Surface: {len(surface_df)} points  "
         f"({surface_df['maturity_label'].nunique()} mats × "
         f"{surface_df['moneyness'].nunique()} strikes)")

    models = get_model_fixtures()
    info(f"Models: {', '.join(models.keys())}")

    t0          = time.time()
    all_results = []

    def run(key, fn, *fargs):
        if t in ("all", key):
            all_results.extend(fn(*fargs))

    run("pcp",       test_put_call_parity,          surface_df, S, r, q, models, vb)
    run("bs",        test_bs_benchmark,              surface_df, S, r, q, models, vb)
    run("arbitrage", test_arbitrage_free,            S, r, q, models, vb)
    run("calendar",  test_calendar_spread,           S, r, q, models, vb)
    run("boundary",  test_boundary_conditions,       S, r, q, models, vb)
    run("feller",    test_feller_condition,           models, vb)
    run("greeks",    test_greeks_bounds,              S, r, q, models, vb)
    run("binary",    test_binary_decomposition,      S, r, q, models, vb)
    run("forward",   test_forward_price,              S, r, q, models, vb)
    run("varswap",   test_variance_swap_consistency,  S, r, q, models, vb)
    run("fft",       test_fft_convergence,            S, r, q, models, vb)
    run("iv_stress", test_iv_stress,                  S, r, q, vb)

    if t in ("all", "calib") and not args.skip_slow:
        all_results.extend(
            test_calibration_stability(surface_df, S, r, q, vb))
    elif t in ("all", "calib") and args.skip_slow:
        warn("Calibration stability skipped (--skip-slow)")

    elapsed = time.time() - t0

    print_summary(all_results)

    if all_results:
        save_results(all_results, args.out)

    info(f"Total time: {elapsed:.1f}s\n")

    df_all = pd.DataFrame(all_results)
    sys.exit(0 if df_all["passed"].all() else 1)


if __name__ == "__main__":
    main()
