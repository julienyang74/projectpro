# Heston Family · Pricing & Calibration Suite

An interactive Streamlit app for pricing and calibrating vanilla and exotic options
using the **Heston (1993)**, **Bates (1996)**, and **Double Heston (2009)** stochastic
volatility models.

---

## Project Structure

```
heston_app/
├── app.py              ← Streamlit UI (run this)
├── models.py           ← Characteristic functions, pricing, Greeks
├── calibration.py      ← Calibration engine (DE + L-BFGS-B)
├── data_utils.py       ← CSV parsing and vol surface utilities
├── requirements.txt    ← Python dependencies
└── README.md
```

---

## Setup

### 1 · Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
```

### 2 · Install dependencies

```bash
pip install -r requirements.txt
```

### 3 · Launch the app

```bash
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`.

---

## CSV Format

The app expects a vol-surface CSV with:
- **Rows** = maturities (1M, 2M, 3M, 6M, 9M, 1Y, 18M, 2Y, 3Y, 4Y, 5Y, 7Y, 10Y)
- **Columns** = moneyness percentages (80%, 90%, 95%, 100%, 105%, ...)
- **Values** = implied volatility in **percent** (e.g. `22.5` for 22.5%)

An optional second header row with absolute strike prices is automatically detected
and skipped.

Download a ready-to-use sample via the **⬇ Download Sample CSV** button in the app.

### Minimal example

```
,80%,90%,100%,110%,120%
1M,30.77,22.29,14.72,10.59,12.37
6M,24.55,20.83,16.84,13.43,11.51
1Y,24.10,21.36,18.44,15.81,13.74
2Y,24.25,22.25,20.24,18.39,16.85
5Y,25.14,23.82,22.60,21.51,20.55
```

---

## App Tabs

| Tab | Description |
|-----|-------------|
| **📂 Data Input** | Upload CSV or use built-in sample · 3D surface visualisation |
| **🎯 Calibration** | Run DE + local polish · residual heatmap · smile overlay |
| **💰 Vanilla Pricing** | Single quote · smile plot · ATM term structure |
| **🔮 Exotic Instruments** | Binary options (C-o-N, A-o-N) · Variance swap fair strikes |

---

## Sidebar Parameters

| Parameter | Description |
|-----------|-------------|
| Valuation Date | Reference date for the pricing |
| Spot Price S₀ | Current underlying price |
| Risk-Free Rate r | Continuously compounded rate (%) |
| Dividend Yield q | Continuous dividend yield (%) |
| Model | Heston / Bates / Double Heston |
| Option Type | call / put (applied to the whole surface) |
| DE Max Iterations | Global optimiser budget (higher = slower but more accurate) |

---

## Models

### Heston (1993)
5 parameters: `v0, κ, θ, σ, ρ`

$$dS_t = (r-q)S_t\,dt + \sqrt{v_t}\,S_t\,dW_t^S$$
$$dv_t = \kappa(\theta - v_t)\,dt + \sigma\sqrt{v_t}\,dW_t^v, \quad \langle dW^S, dW^v\rangle = \rho\,dt$$

### Bates (1996)
8 parameters: Heston + `λ, μ_J, σ_J`  (Merton jump component)

### Double Heston (Christoffersen et al., 2009)
10 parameters: two independent Heston variance factors

---

## Calibration Method

1. **Global search**: Differential Evolution (scipy) with population size 12×
2. **Local polish**: L-BFGS-B from the DE optimum
3. **Objective**: RMSE of implied vol (%) or price error (user choice)
4. **Feller penalty**: Soft constraint `2κθ > σ²` added to the objective

---

## Exotic Pricing

### Binary Options
- **Cash-or-Nothing**: price = e^{-rT} · P₂  (bond-measure risk-neutral probability)
- **Asset-or-Nothing**: price = S e^{-qT} · P₁  (stock-measure probability)

### Variance Swaps
Fair variance strike via closed-form moment:

**Heston / Bates:**
$$K_{var} = \frac{1}{T}\left[\theta T + \frac{v_0 - \theta}{\kappa}(1 - e^{-\kappa T})\right] + \lambda(\mu_J^2 + \sigma_J^2)$$

**Double Heston:** sum of two such terms.

---

## References

- Heston, S.L. (1993). *A Closed-Form Solution for Options with Stochastic Volatility*.
  https://www.jstor.org/stable/2962057

- Bates, D.S. (1996). *Jumps and Stochastic Volatility*.
  https://doi.org/10.1093/rfs/9.1.69

- Christoffersen, P. et al. (2009). *The Shape and Term Structure of the Index Option Smirk*.
  https://doi.org/10.1287/mnsc.1090.1065

- Albrecher, H. et al. (2007). *The little Heston trap*.
  Wilmott Magazine.
