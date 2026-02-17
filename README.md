# DenguePrediction
# 🦟 Dengue Fever Case Prediction: MAE-Optimized Pipeline

This repository contains a specialized machine learning pipeline built to predict weekly dengue fever cases for **San Juan, Puerto Rico** and **Iquitos, Peru**. The model is architected to minimize **Mean Absolute Error (MAE)** by leveraging the delayed relationship between environmental climate shifts and disease transmission.

---

## 🏗️ System Architecture

### 1. Feature Engineering (Biological Lag Modeling)
The pipeline converts raw meteorological data into predictive indicators using a "locked" preparation function:
* **Missing Data Imputation:** Utilizes linear interpolation and bidirectional fills (bfill/ffill) to maintain time-series continuity.
* **Temporal Seasonality:** Transforms `weekofyear` into **Sin/Cos components** to represent the cyclical nature of the 52-week tropical calendar.
* **The Lag Effect:** Implements **4, 8, and 12-week lags** for core variables like humidity and temperature to account for the time required for mosquito breeding and virus incubation.
* **Environmental Trend Tracking:** Computes **3, 6, and 12-week rolling averages** to capture sustained climate trends rather than daily fluctuations.
* **Interaction Variables:** Introduces `humid_temp` (Specific Humidity $\times$ Avg Temperature) to model the combined physiological impact of heat and moisture on vector survival.



### 2. Model Configuration & Ensemble
The model uses a boosted tree approach optimized for robust, low-variance predictions:
* **Algorithm:** LightGBM Regressor.
* **Loss Function:** `objective='regression_l1'`, which directly targets the Mean Absolute Error metric.
* **Ensemble Strategy:** **3-Fold Seed Averaging** (Seeds: 7, 42, 101) to neutralize stochastic variance in tree construction.
* **Hyperparameters:** * `learning_rate`: 0.0028 (Ultra-low for granular learning).
    * `n_estimators`: 2300.
    * `max_depth`: 6 (To prevent over-fitting on small datasets).

### 3. Precision Post-Processing
To move from a baseline to an elite competition score, the model applies city-specific heuristic adjustments:
* **Logarithmic Scaling:** Models are trained on $\log(1+y)$ to normalize the target distribution and back-transformed via `expm1`.
* **Bias Correction:** Applies a coefficient shift (0.99 for SJ, 0.97 for IQ) and flat subtractions to correct for consistent over-prediction.
* **Temporal Smoothing:** A 3-week (SJ) and 2-week (IQ) rolling mean is applied to the final output to remove non-biological noise.
* **Asymmetric Rounding:** Uses a custom **0.6 threshold** (if decimal $< 0.6$, floor the value) specifically tuned for the discrete nature of MAE scoring.

---

## 🚀 Execution Guide

1.  **Environment:** Requires Python 3 with `lightgbm`, `pandas`, and `numpy`.
2.  **Data Structure:** Input files should be placed in `/kaggle/input/ioit-acm-bbml-v1/`:
    * `dengue_features_train.csv`
    * `dengue_labels_train.csv`
    * `dengue_features_test.csv`
3.  **Output:** The script generates a `submission.csv` containing the `id` (city_year_week) and the integer `total_cases`.

---
