# Bayesian Marketing Mix Modeling (MMM) with PyMC-Marketing

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/<your-repo>/blob/main/notebooks/bayesian_mmm_analysis.ipynb)

This analysis uses the weekly Marketing Mix Modeling dataset (`CC0: Public Domain`), originally sourced from [Kaggle (`nafees2006/mmm-dataset`)](https://www.kaggle.com/datasets/nafees2006/mmm-dataset) and [Kaggle (`nafees2006/mmm-eda`)](https://www.kaggle.com/code/nafees2006/mmm-eda/notebook).


An end-to-end **Bayesian Marketing Mix Model (MMM)** built with `PyMC-Marketing` to quantify incremental sales attribution, channel-level **Return on Ad Spend (ROAS)**, **adstock carryover**, **diminishing returns (saturation)**, and **optimal budget allocation** across 7 paid media channels (`Google Ads`, `Instagram`, `OTT`, `TV`, `YouTube`, `Influencer`, and `Newspaper`), while controlling for holidays, competitor spend, and promotional campaigns (`BOGO`, `Coupons`, `Flash Sale`).

---

## Executive Summary

* **Total Actual Sales Analyzed:** $477,902,161
* **Total Paid Media Spend:** $52,280,680 across 7 channels
* **Total Media-Attributed Sales:** $460,817,921 (**8.81x** blended relative ROAS; ~96.4% of cumulative sales under uncalibrated priors)
* **Primary Volume Drivers:** **Google Ads** ($127.78M) and **Instagram** ($107.48M) generate the largest share of incremental revenue.
* **Best Headroom-to-Scale Opportunity:** **Influencer** combines a **10.28x** relative ROAS with only **44.7% saturation** at current average weekly spend ($22.5K/week).

---

## Channel Performance, Saturation & ROAS Summary

*(Note: Because uncalibrated default priors attribute ~96.4% of cumulative sales to paid media, treat ROAS values below as **relative efficiency rankings** for budget reallocation rather than exact incremental profit multiples.)*

| Channel | Total Spend | Attributed Sales | Mean ROAS | 94% CI (`saturation_beta`) | Adstock (`alpha`) | Saturation at Avg Spend | Strategic Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Newspaper** | $1,069,650 | $25,540,139 | **23.88** | `0.016 – 0.340` | `0.25` | 60.2% | **High apparent efficiency at small scale (~2% of spend).** Wide 94% CI (~20x spread) warrants a controlled holdout test before scaling. |
| **Google Ads** | $12,024,860 | $127,779,885 | **10.63** | `0.170 – 0.310` | `0.55` | 83.4% | **Primary revenue workhorse.** Highest volume and tightly bounded lift, operating near its saturation bend at avg spend ($57.5K/wk). |
| **OTT** | $9,180,190 | $97,233,287 | **10.59** | `0.092 – 0.380` | `0.70` | 89.7% | **Top upper/mid-funnel scaler.** Outperforms linear TV by >2x with the longest multi-week halo (`alpha = 0.70`), sitting near peak saturation (89.7%). |
| **Influencer** | $4,706,220 | $48,379,517 | **10.28** | `0.066 – 0.800` | `0.26` | **44.7%** | **Clear headroom to scale.** Combines >10x ROAS with <50% saturation at current average weekly spend ($22.5K/wk). |
| **Instagram** | $11,440,220 | $107,482,506 | **9.40** | `0.130 – 0.380` | `0.36` | 81.6% | **Core always-on volume driver.** Delivers reliable, tightly bounded incremental sales across continuous weekly spend. |
| **TV** | $7,870,450 | $38,546,178 | **4.90** | `0.026 – 0.580` | `0.34` | 49.2% | **Lower efficiency & wide uncertainty.** Returns less than half of OTT's ROAS at comparable spend levels. |
| **YouTube** | $5,989,090 | $15,856,409 | **2.65** | `0.006 – 0.260` | `0.29` | 40.9% | **Weakest isolated lift.** Lower 94% credible bound approaches zero (`0.006`), making it a primary candidate for budget trimming. |

---

## Model Architecture & Validation

### 1. Modeling Pipeline (`PyMC-Marketing`)
* **Preprocessing:** Parsed weekly `DD/MM/YYYY` timestamps, imputed sparse off-week media spends (`NaN`) with `0`, and one-hot encoded `sales_promotion` against the `Normal` baseline.
* **Carryover & Saturation:** Modeled geometric decay carryover (`GeometricAdstock(l_max=8)`) and non-linear diminishing returns (`LogisticSaturation`) alongside yearly Fourier seasonality (`yearly_seasonality=2`) and exogenous control variables (`holiday`, `competitor_spend`, `BOGO`, `Coupons`, `Flash Sale`).
* **Budget Optimization:** Formulated a constrained non-linear optimization (`SciPy SLSQP`) over posterior mean saturation curves to maximize predicted sales at historical average weekly budget.

### 2. Diagnostic Highlights (`ArviZ` 94% Credible Intervals)
* **MCMC Convergence ($\hat{R} = 1.00$):** All parameters across all 7 channels converged cleanly with strong effective sample sizes (`ess_bulk` ranging from `394` to `1,996`).
* **Low Multicollinearity ($\vert{}r\vert{} \le 0.30$):** Pairwise correlations across all 7 media channels and promotion indicators remain low, confirming clean separation between paid media and promotional spikes.
* **Carryover Dynamics:** `OTT` (`alpha = 0.70`, 94% CI: `0.28–0.91`) and `Google Ads` (`alpha = 0.55`, 94% CI: `0.41–0.66`) exhibit strong multi-week lagged effects, whereas `Newspaper` (`0.25`) and `Influencer` (`0.26`) drive shorter-term immediate responses.

---

## Strategic Recommendations

1. **Scale Influencer Spend Incrementally:** Sitting at **44.7% saturation** with **10.28x ROAS**, Influencer offers the steepest remaining marginal return on its response curve.
2. **Smooth Spend on Saturated Core Channels (`OTT` & `Google Ads`):** Because `OTT` (89.7% saturated) and `Google Ads` (83.4% saturated) already operate near their curve plateaus at average weekly spend, reallocate excess peak-week budgets into under-funded off-weeks rather than raising peak weekly caps.
3. **Reallocate 15–25% from `YouTube` & `TV`:** Shift budget out of lower-efficiency channels (`YouTube` at 2.65x, `TV` at 4.90x) into `Influencer` and under-funded
