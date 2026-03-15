"""
Data Utilities
==============
Parse the vol surface CSV (strike-percentage columns × maturity rows)
and prepare market data for calibration.

Expected CSV format (matches the image):
  - Row 1  : header with "K" or empty in col A, then strike % values (80%, 90%, ...)
  - Row 2  : "T" label row with spot values at each moneyness (optional, skipped)
  - Row 3+ : maturity label (1M, 2M, ...) then implied vol (%) values

Example:
    ,K,80%,90%,95%,97.50%,100%,...
    T,,3542.09,...
    1M,,30.77,22.29,...
    2M,,28.05,...
"""

import pandas as pd
import numpy as np
import io
from typing import List, Dict, Tuple


def parse_vol_surface_csv(file_or_text, spot: float, r: float, q: float,
                           option_type: str = "call") -> Tuple[pd.DataFrame, List[Dict]]:
    """
    Parse a vol-surface CSV and return:
      - df_surface: DataFrame indexed by maturity (rows) × strike % (cols)
      - market_data: list of dicts for calibration

    Parameters
    ----------
    file_or_text : file-like object or str (CSV content)
    spot         : current spot price S
    r            : risk-free rate (decimal, e.g. 0.05)
    q            : dividend yield (decimal)
    option_type  : 'call' or 'put' (assumed uniform across surface)

    Returns
    -------
    df_surface   : pd.DataFrame  (maturity x strike-moneyness, values = implied vol %)
    market_data  : list of calibration-ready dicts
    """
    if isinstance(file_or_text, str):
        file_or_text = io.StringIO(file_or_text)

    # Read raw, no header assumption
    raw = pd.read_csv(file_or_text, header=None, dtype=str)

    # ----------------------------------------------------------------
    # Locate the header row containing strike moneyness values
    # ----------------------------------------------------------------
    header_row_idx = None
    for i, row in raw.iterrows():
        vals = [str(v).strip() for v in row.values]
        # Look for a row with multiple "%" values → that's the strike header
        pct_count = sum(1 for v in vals if "%" in v)
        if pct_count >= 3:
            header_row_idx = i
            break

    if header_row_idx is None:
        raise ValueError(
            "Could not find a header row with strike moneyness percentages. "
            "Make sure your CSV has a row like '80%,90%,95%,...'"
        )

    header_row = raw.iloc[header_row_idx]

    # Extract moneyness columns (those containing %)
    moneyness_cols = {}  # col_index -> moneyness float (e.g. 0.80)
    for col_idx, val in enumerate(header_row):
        val_s = str(val).strip().replace("%", "")
        try:
            m = float(val_s) / 100.0
            if 0.3 <= m <= 3.0:  # sanity: moneyness between 30% and 300%
                moneyness_cols[col_idx] = m
        except ValueError:
            pass

    if not moneyness_cols:
        raise ValueError("No valid moneyness columns found in the CSV.")

    # ----------------------------------------------------------------
    # Identify maturity rows (rows after header with a maturity label)
    # ----------------------------------------------------------------
    from models import MATURITY_MAP, maturity_to_years

    records = []
    df_rows = {}

    for i in range(header_row_idx + 1, len(raw)):
        row = raw.iloc[i]
        # First non-empty cell should be the maturity label
        mat_label = None
        for cell in row.values:
            cell_s = str(cell).strip().upper()
            if cell_s and cell_s != "NAN":
                mat_label = cell_s
                break

        if mat_label is None:
            continue

        # Try converting to years
        try:
            T = maturity_to_years(mat_label)
        except ValueError:
            # Might be the "T" row with spot prices — skip
            continue

        row_ivs = {}
        for col_idx, moneyness in moneyness_cols.items():
            cell_val = str(row.iloc[col_idx]).strip().replace(",", ".")
            try:
                iv_pct = float(cell_val)
                if 0.5 <= iv_pct <= 300.0:  # sanity filter on IV %
                    K = spot * moneyness
                    row_ivs[f"{moneyness*100:.2f}%"] = iv_pct
                    records.append({
                        "maturity": mat_label,
                        "T": T,
                        "K": round(K, 4),
                        "moneyness": moneyness,
                        "iv": iv_pct,
                        "type": option_type,
                    })
            except (ValueError, TypeError):
                pass

        if row_ivs:
            df_rows[mat_label] = row_ivs

    if not records:
        raise ValueError(
            "No valid implied volatility data found. "
            "Check that your CSV has numeric vol values (e.g. 22.5 for 22.5%)."
        )

    # Build display DataFrame
    df_surface = pd.DataFrame.from_dict(df_rows, orient="index")
    # Sort columns by moneyness
    try:
        df_surface = df_surface[[c for c in sorted(df_surface.columns,
                                                    key=lambda x: float(x.replace("%","")))]
                                 ]
    except Exception:
        pass

    return df_surface, records


def surface_to_dataframe(market_data: List[Dict]) -> pd.DataFrame:
    """Convert market_data list to a clean DataFrame for display."""
    return pd.DataFrame([{
        "Maturity":   d["maturity"],
        "T (years)":  round(d["T"], 4),
        "Strike K":   round(d["K"], 2),
        "Moneyness":  f"{d['moneyness']*100:.1f}%",
        "Market IV%": round(d["iv"], 2),
        "Type":       d["type"],
    } for d in market_data])


def generate_sample_csv() -> str:
    """Generate a sample vol-surface CSV matching the image format."""
    header1 = ",K,80%,90%,95%,97.50%,100%,102.50%,105%,110%,120%"
    header2 = "T,,3542.09,3984.85,4206.23,4316.92,4427.61,4538.30,4648.99,4870.37,5313.13"
    rows = [
        "1M,,30.77,22.29,18.68,16.86,14.72,12.84,11.54,10.59,12.37",
        "2M,,28.05,21.56,18.72,17.11,15.47,13.97,12.66,11.13,11.51",
        "3M,,26.43,21.16,18.63,17.25,15.87,14.56,13.37,11.59,11.06",
        "6M,,24.55,20.83,18.86,17.84,16.84,15.90,15.01,13.43,11.51",
        "9M,,24.26,21.10,19.37,18.50,17.65,16.83,16.05,14.61,12.42",
        "1Y,,24.10,21.36,19.91,19.17,18.44,17.72,17.04,15.81,13.74",
        "18M,,24.22,21.91,20.72,20.12,19.54,18.96,18.41,17.39,15.62",
        "2Y,,24.25,22.25,21.24,20.73,20.24,19.75,19.28,18.39,16.85",
        "3Y,,24.51,22.86,22.04,21.64,21.25,20.87,20.49,19.78,18.51",
        "4Y,,24.77,23.31,22.60,22.26,21.93,21.60,21.28,20.68,19.59",
        "5Y,,25.14,23.82,23.19,22.89,22.60,22.31,22.04,21.51,20.55",
        "7Y,,26.01,24.90,24.39,24.14,23.90,23.67,23.44,23.01,22.22",
        "10Y,,27.43,26.52,26.11,25.91,25.72,25.54,25.36,25.02,24.39",
    ]
    return "\n".join([header1, header2] + rows)
