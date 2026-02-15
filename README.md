# Detecting Account Takeover (ATO) Fraud Using AI/ML

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
  <img src="https://img.shields.io/badge/Dataset-ATO%20Transactions-orange" />
  <img src="https://img.shields.io/badge/Events-30%2C066-blueviolet" />
  <img src="https://img.shields.io/badge/Fraud%20Recall-97%25-brightgreen" />
  <img src="https://img.shields.io/badge/ROC--AUC-0.834-blue" />
</p>

> **Author:** Faheem Ahmad
> **Affiliation:** Clarkson University, Potsdam, New York, USA
> **Course:** Fraud Analytics

---

## Table of Contents

1. [Objective](#objective)
2. [Dataset](#dataset)
   - [Column Descriptions](#column-descriptions)
   - [ATO Behavioral Patterns](#ato-behavioral-patterns)
   - [Class Distribution](#class-distribution)
3. [Data Exploration & Cleaning](#data-exploration--cleaning)
   - [Event Type Distribution](#event-type-distribution)
   - [Location Distribution](#location-distribution)
   - [Key Statistics](#key-statistics)
4. [Feature Engineering](#feature-engineering)
   - [Engineered Features](#engineered-features)
   - [Feature Rationale](#feature-rationale)
5. [Model Training](#model-training)
   - [Downsampling Strategy](#downsampling-strategy)
   - [Final Model Selection](#final-model-selection)
   - [Feature Importance](#feature-importance)
6. [Model Evaluation](#model-evaluation)
   - [Confusion Matrix](#confusion-matrix)
   - [Classification Metrics](#classification-metrics)
   - [Downsampling Ratio Analysis](#downsampling-ratio-analysis)
7. [Behavioral Risk Rules (Extra Credit)](#behavioral-risk-rules)
   - [Risk Score Design](#risk-score-design)
   - [Risk Score Distribution](#risk-score-distribution)
   - [ML vs Rule-Based Comparison](#ml-vs-rule-based-comparison)
8. [Key Findings](#key-findings)
9. [Visualizations](#visualizations)
10. [Tools & Libraries](#tools--libraries)
11. [Project Structure](#project-structure)
12. [How to Run](#how-to-run)
13. [License](#license)

---

## Objective

This project applies supervised machine learning and behavioral analysis to detect **Account Takeover (ATO) fraud** from user event logs. ATO fraud occurs when an attacker gains unauthorized access to a user's account and performs malicious actions such as transferring funds, resetting passwords, or changing account details.

The project covers the **full fraud detection workflow**:
- Exploring and preparing transaction data (30,066 events across 5,000 users)
- Engineering **16 behavioral features** that capture suspicious activity patterns
- Training a Random Forest classifier with **systematic downsampling analysis** (15 ratios tested)
- Achieving **97% fraud recall** with the final balanced model
- Building a **rule-based risk scoring system** and comparing it against the ML approach

---

## Dataset

The dataset (`ato_transactions.csv`) is a synthetic dataset that simulates user activity across online banking sessions. Each row represents a **single user event** — such as a login, password reset, or funds transfer. Some events are labeled as fraudulent, indicating they are part of a known ATO sequence.

| Property | Value |
|---|---|
| **Total events** | 30,066 |
| **Unique users** | 5,000 |
| **Unique IP addresses** | 24,028 |
| **Unique devices** | 100 |
| **Countries** | 8 (BR, UK, NG, DE, IN, RU, CN, US) |
| **Event types** | 5 (login, transfer_funds, reset_password, view_balance, change_email) |
| **Fraud events** | 359 (1.19%) |
| **Time span** | Feb 2023 – Feb 2024 |

### Column Descriptions

| Column | Description |
|---|---|
| `user_id` | Unique identifier for the user account |
| `timestamp` | Date and time of the event |
| `event_type` | Type of action: `login`, `reset_password`, `transfer_funds`, `view_balance`, `change_email` |
| `ip_address` | IP address from which the event occurred |
| `location` | Geographic location (country code) of the event |
| `device_id` | Device fingerprint used during the event |
| `amount` | Dollar value of the transaction (0 for non-monetary events) |
| `is_fraud` | Target variable — `1` if the event is part of an ATO, `0` otherwise |

### ATO Behavioral Patterns

ATO events typically follow suspicious patterns such as:
- Logging in from a **new location or device** that the user has never used before
- Quickly performing **sensitive actions** (password resets or fund transfers) immediately after login
- Activity occurring during **off-hours** (midnight to 5 AM) when genuine users are typically inactive
- **Rapid transaction bursts** — multiple transfers within a short time window
- **Device hopping** — using multiple different devices within days

### Class Distribution

<p align="center">
  <img src="plots/class_distribution.png" width="85%" />
</p>
<p align="center"><i>Left: Event count by class | Right: Proportion of fraud vs. legitimate events</i></p>

| Class | Count | Percentage |
|---|---|---|
| Legitimate (0) | 29,707 | 98.81% |
| Fraud (1) | 359 | 1.19% |

The dataset is **highly imbalanced** — only 1.19% of events are fraudulent. This reflects real-world ATO scenarios where attacks are rare but high-impact, making standard classifiers prone to ignoring the minority class entirely.

---

## Data Exploration & Cleaning

### Event Type Distribution

<p align="center">
  <img src="plots/event_type_distribution.png" width="70%" />
</p>
<p align="center"><i>Distribution of event types — login events dominate at ~50% of all events</i></p>

| Event Type | Count | Percentage |
|---|---|---|
| login | 14,956 | 49.7% |
| transfer_funds | 6,097 | 20.3% |
| reset_password | 3,031 | 10.1% |
| view_balance | 3,014 | 10.0% |
| change_email | 2,968 | 9.9% |

**Key insight:** Login events are the most frequent, which makes sense as every session begins with authentication. The ratio of sensitive actions (transfer_funds + reset_password = 30.4%) to total events provides the foundation for behavioral feature engineering.

### Location Distribution

<p align="center">
  <img src="plots/location_distribution.png" width="70%" />
</p>
<p align="center"><i>Events are roughly evenly distributed across 8 countries</i></p>

All 8 countries have between 3,663 and 3,946 events, indicating a relatively uniform geographic distribution. This means location alone is not a fraud indicator — rather, **changes in location per user** signal potential ATO activity.

### Key Statistics

| Metric | Value |
|---|---|
| **Missing values** | 0 (no missing data in any column) |
| **Mean transaction amount** | $10.12 |
| **Max transaction amount** | $437.42 |
| **Zero-amount events** | 23,970 (79.7%) — non-monetary events like logins |
| **Unique timestamps** | 29,309 (97.5% unique) |

**Data cleaning steps:**
1. Converted `timestamp` to datetime format
2. Extracted `hour_of_day` and `day_of_week` features
3. Frequency-encoded `ip_address` and `device_id` (replacing string values with their global occurrence counts)
4. No missing values to handle

---

## Feature Engineering

### Engineered Features

A total of **16 behavioral features** were engineered to capture ATO activity patterns:

| Feature | Type | Description |
|---|---|---|
| `hour_of_day` | Temporal | Hour (0–23) of the event |
| `day_of_week` | Temporal | Day name (Monday–Sunday) |
| `is_off_hours` | Binary | 1 if event occurred between 00:00–05:59 |
| `is_new_location` | Binary | First occurrence of this location for the user |
| `is_new_device` | Binary | First occurrence of this device for the user |
| `login_new_location` | Binary | New location specifically at login time |
| `login_new_device` | Binary | New device specifically at login time |
| `login_followed_sensitive` | Binary | Login immediately followed by password reset or fund transfer |
| `time_since_last_login` | Continuous | Seconds since the user's previous login event |
| `unique_devices_last_7d` | Count | Distinct devices used by the user in trailing 7 days |
| `unique_locations_last_7d` | Count | Distinct locations used by the user in trailing 7 days |
| `failed_login_count` | Count | Cumulative failed logins before current event (per user) |
| `transactions_last_1h` | Count | Number of fund transfers in the past 60 minutes |
| `ip_address` | Frequency | Global frequency encoding of IP address |
| `device_id` | Frequency | Global frequency encoding of device ID |

### Feature Rationale

| Feature | ATO Signal | Why It Matters |
|---|---|---|
| **login_new_location** | Geographic anomaly | Attackers access accounts from unfamiliar countries/regions |
| **login_new_device** | Device anomaly | Compromised accounts are accessed from new hardware |
| **login_followed_sensitive** | Suspicious workflow | Attackers log in and immediately perform high-risk actions |
| **is_off_hours** | Temporal anomaly | Attacks often occur when legitimate users are asleep |
| **time_since_last_login** | Cadence anomaly | Both rapid-fire logins (bots) and dormant-then-burst access are risky |
| **unique_devices_last_7d** | Device hopping | Legitimate users have stable device sets; attackers hop across devices |
| **unique_locations_last_7d** | Geo-hopping | Rapid location changes via VPNs/proxies indicate compromise |
| **transactions_last_1h** | Velocity anomaly | Fraudsters move quickly to extract value before detection |
| **failed_login_count** | Brute-force signal | Credential stuffing attempts precede successful takeovers |

---

## Model Training

### Downsampling Strategy

Due to the extreme class imbalance (1.19% fraud), we systematically tested **15 different downsampling ratios** — from 1:1 (balanced) to 1:100 (near-original distribution). Each configuration used the same Random Forest parameters:

```python
RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)
```

<p align="center">
  <img src="plots/downsampling_roc_auc.png" width="80%" />
</p>
<p align="center"><i>ROC-AUC across 15 downsampling ratios — the 1:1 balanced dataset achieves the highest AUC (0.834)</i></p>

<p align="center">
  <img src="plots/downsampling_precision_recall.png" width="80%" />
</p>
<p align="center"><i>Precision-recall trade-off across ratios — as majority class grows, precision drops sharply while recall degrades gradually</i></p>

**Key observations:**
- **1:1 ratio** achieves the best ROC-AUC (0.834) and highest fraud recall (97%)
- As the ratio increases, **precision collapses** (from 0.77 at 1:1 to 0.03 at 100:1) due to growing false positives
- **Recall remains relatively stable** (0.66–0.97) across all ratios, indicating the model learns genuine fraud patterns
- The 1:1 ratio provides the best balance for fraud detection deployment

### Final Model Selection

Based on the systematic comparison, the **1:1 balanced Random Forest** was selected as the final model:

| Parameter | Value |
|---|---|
| **Downsampling** | 1:1 (359 fraud + 359 legitimate) |
| **Train/test split** | 70/30 with stratified sampling |
| **n_estimators** | 100 |
| **max_depth** | 8 |
| **Test set size** | 216 events (108 per class) |

### Feature Importance

<p align="center">
  <img src="plots/feature_importance_top10.png" width="80%" />
</p>
<p align="center"><i>Top 10 most important features — event_type_login dominates, followed by amount and device_id</i></p>

**Top 10 feature importances:**

| Rank | Feature | Importance | Interpretation |
|---|---|---|---|
| 1 | `event_type_login` | 0.280 | Login events are the primary entry point for ATO attacks |
| 2 | `amount` | 0.082 | Transaction amounts differ between legitimate and fraudulent transfers |
| 3 | `device_id` | 0.065 | Device frequency reveals reused/shared fraud devices |
| 4 | `hour_of_day` | 0.056 | Temporal patterns distinguish normal vs. suspicious activity |
| 5 | `event_type_view_balance` | 0.054 | Balance checks often precede fraudulent transfers |
| 6 | `time_since_last_login` | 0.050 | Login cadence anomalies signal automated/bot attacks |
| 7 | `event_type_reset_password` | 0.047 | Password resets are a hallmark of account takeover |
| 8 | `login_followed_sensitive` | 0.041 | Login → sensitive action sequences are highly indicative of ATO |
| 9 | `event_type_transfer_funds` | 0.040 | Fund transfers are the ultimate goal of most ATO attacks |
| 10 | `transactions_last_1h` | 0.036 | Transaction velocity spikes indicate rapid extraction attempts |

---

## Model Evaluation

### Confusion Matrix

<p align="center">
  <img src="plots/confusion_matrix_final.png" width="60%" />
</p>
<p align="center"><i>Confusion matrix for the final 1:1 balanced Random Forest model</i></p>

| | Predicted No Fraud | Predicted Fraud |
|---|---|---|
| **Actual No Fraud** | **76** (TN) | **32** (FP) |
| **Actual Fraud** | **3** (FN) | **105** (TP) |

- **105 of 108 fraud events** correctly identified (97% recall)
- Only **3 fraud events** missed by the model
- **32 false positives** — legitimate events flagged as fraud (acceptable trade-off)

### Classification Metrics

<p align="center">
  <img src="plots/performance_metrics_final.png" width="75%" />
</p>
<p align="center"><i>Precision, recall, and F1-score for both classes in the final model</i></p>

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| No Fraud (0) | 0.96 | 0.70 | 0.81 | 108 |
| **Fraud (1)** | **0.77** | **0.97** | **0.86** | **108** |
| **Accuracy** | | | **0.84** | 216 |
| **ROC-AUC** | | | **0.834** | |

**Interpretation:**

| Metric | Value | What It Means |
|---|---|---|
| **Fraud Precision = 0.77** | When the model flags fraud, it's correct 77% of the time | Investigators receive reliable alerts |
| **Fraud Recall = 0.97** | The model catches 97% of all actual fraud cases | Only 3 out of 108 frauds slip through |
| **Fraud F1 = 0.86** | Strong balance between precision and recall | Excellent for production deployment |
| **ROC-AUC = 0.834** | Good discrimination ability between fraud and legitimate | Model ranks fraud events higher than legitimate ones |

### Downsampling Ratio Analysis

| Ratio | Total Data | Fraud Precision | Fraud Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **1:1** | **718** | **0.77** | **0.97** | **0.86** | **0.834** |
| 2:1 | 1,077 | 0.54 | 0.80 | 0.65 | 0.798 |
| 4:1 | 1,795 | 0.39 | 0.75 | 0.51 | 0.794 |
| 10:1 | 3,949 | 0.19 | 0.71 | 0.29 | 0.791 |
| 40:1 | 14,719 | 0.06 | 0.75 | 0.12 | 0.792 |
| 100:1 | 30,066 | 0.03 | 0.72 | 0.06 | 0.810 |

**Key takeaway:** The 1:1 ratio is optimal for ATO detection — it maximizes both recall (97%) and precision (77%), producing the highest F1-score (0.86) and ROC-AUC (0.834).

---

## Behavioral Risk Rules

Beyond machine learning, a **rule-based risk scoring system** was designed using behavioral logic to simulate how fraud analysts create business rules.

### Risk Score Design

| Rule | Weight | Trigger |
|---|---|---|
| Login from new location | +30 | User logs in from a location never seen before |
| Sensitive action within 15 min of login | +50 | Password reset or fund transfer shortly after login |
| Off-hours activity (00:00–05:59) | +20 | Event occurs during the early morning hours |
| **Fraud threshold** | **50** | Events with risk_score >= 50 are flagged as fraud |

```python
risk_score = 30 × (login from new location)
           + 50 × (sensitive action within 15 min)
           + 20 × (off-hours activity)
```

### Risk Score Distribution

<p align="center">
  <img src="plots/risk_score_distribution.png" width="80%" />
</p>
<p align="center"><i>Risk score distributions for fraud vs. legitimate events — fraud events cluster at higher scores while legitimate events concentrate near zero</i></p>

**Observations:**
- **Fraud events:** Cluster at scores 50–70, meaning most frauds trigger at least one high-weight rule (sensitive action + location change)
- **Legitimate events:** Heavily concentrated at 0 (most genuine users don't trip any rules), but a meaningful spread into 20–70 creates false positives
- **Not all frauds are caught:** Some fraud events score 0, meaning they don't exhibit the specific behavioral patterns targeted by these rules

### ML vs Rule-Based Comparison

<p align="center">
  <img src="plots/ml_vs_rules_comparison.png" width="75%" />
</p>
<p align="center"><i>ML model significantly outperforms rule-based approach across all metrics</i></p>

| Metric | ML Model (RF 1:1) | Rule-Based | Advantage |
|---|---|---|---|
| **Precision** | 0.77 | 0.45 | ML +71% better |
| **Recall** | 0.97 | 0.65 | ML +49% better |
| **F1-Score** | 0.86 | 0.53 | ML +62% better |

**Why ML outperforms rules:**
1. Rules are **rigid** — they only detect specific predefined patterns
2. ML captures **subtle combinations** of features that rules cannot express
3. Rules miss fraud that doesn't follow the expected behavioral sequence
4. Rules generate more **false positives** because many legitimate users also trigger individual rules

**Recommended production approach:**
- **Hard-block** on very high risk scores (>= 70) — immediate intervention
- **Send medium-risk** cases (30–60) to ML model for further evaluation
- **Let low-risk** (0–10) pass through — genuine user activity
- This **layered defense** combines the explainability of rules with the power of ML

---

## Key Findings

| # | Finding | Evidence |
|---|---|---|
| 1 | **1:1 balanced Random Forest is optimal** for ATO detection | Highest F1 (0.86) and recall (0.97) across 15 ratios tested |
| 2 | **97% of fraud is caught** by the final model | Only 3 of 108 fraud events missed in test set |
| 3 | **`event_type_login` is the #1 predictor** | Importance = 0.28 — logins are the entry point for all ATO attacks |
| 4 | **Behavioral features are critical** | `login_followed_sensitive`, `time_since_last_login`, `transactions_last_1h` all rank in top 10 |
| 5 | **Precision degrades rapidly with imbalance** | Drops from 0.77 (1:1) to 0.03 (100:1) while recall remains relatively stable |
| 6 | **ML outperforms rule-based approach by 49–71%** | Rules alone achieve only 0.65 recall vs. ML's 0.97 |
| 7 | **Rules + ML layered defense is recommended** | Rules provide explainability; ML provides coverage and accuracy |
| 8 | **16 engineered features** capture diverse ATO signals | Temporal, geographic, device, velocity, and behavioral sequence features |
| 9 | **Off-hours activity is a meaningful fraud signal** | Events during 00:00–05:59 correlate with ATO patterns |
| 10 | **Device and location novelty** are strong ATO indicators | New device/location at login is a classic takeover hallmark |

---

## Visualizations

All visualizations are available in the [`plots/`](plots/) directory.

| Plot | Description |
|---|---|
| `plots/class_distribution.png` | Event class distribution (bar + pie chart) |
| `plots/event_type_distribution.png` | Distribution of 5 event types |
| `plots/location_distribution.png` | Events by geographic location (8 countries) |
| `plots/confusion_matrix_final.png` | Confusion matrix for final 1:1 model |
| `plots/feature_importance_top10.png` | Top 10 feature importances (horizontal bar) |
| `plots/downsampling_roc_auc.png` | ROC-AUC across 15 downsampling ratios |
| `plots/downsampling_precision_recall.png` | Precision-recall trade-off across ratios |
| `plots/performance_metrics_final.png` | Final model classification metrics |
| `plots/risk_score_distribution.png` | Risk score distributions (fraud vs legitimate) |
| `plots/ml_vs_rules_comparison.png` | ML model vs rule-based performance comparison |

---

## Tools & Libraries

| Library | Purpose |
|---|---|
| **pandas** | Data loading, manipulation, feature engineering |
| **numpy** | Numerical operations, array processing |
| **scikit-learn** | RandomForestClassifier, train_test_split, classification_report, roc_auc_score, confusion_matrix |
| **matplotlib** | Core visualization engine |
| **seaborn** | Statistical visualizations (whitegrid style) |
| **collections** | deque and defaultdict for sliding window computations |

---

## Project Structure

```
FraudAnalytics-ATOFraud/
|
|-- FraudAnalytics_ATO_Fraud.ipynb              # Main Jupyter notebook (with outputs)
|-- README.md                                    # This file
|-- plots/
|   |-- class_distribution.png                   # Class distribution (bar + pie)
|   |-- event_type_distribution.png              # Event type distribution
|   |-- location_distribution.png                # Geographic location distribution
|   |-- confusion_matrix_final.png               # Confusion matrix (final model)
|   |-- feature_importance_top10.png             # Top 10 feature importances
|   |-- downsampling_roc_auc.png                 # ROC-AUC across downsampling ratios
|   |-- downsampling_precision_recall.png        # Precision-recall across ratios
|   |-- performance_metrics_final.png            # Final model metrics comparison
|   |-- risk_score_distribution.png              # Risk score distributions
|   |-- ml_vs_rules_comparison.png               # ML vs rule-based comparison
|-- LICENSE                                      # MIT License
|-- .gitignore                                   # Git ignore rules
```

---

## How to Run

### Prerequisites

```bash
pip install pandas numpy scikit-learn matplotlib seaborn imbalanced-learn
```

### Dataset Setup

1. Place `ato_transactions.csv` in the project root directory
2. The CSV contains 30,066 rows and 8 columns (~2 MB)

### Running the Notebook

```bash
jupyter notebook FraudAnalytics_ATO_Fraud.ipynb
```

> **Note:** The sliding window feature engineering (unique devices/locations in 7 days) involves per-user group operations and may take a few minutes on the full dataset. Ensure you have at least **2 GB of free RAM**.

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <i>Built at Clarkson University | Fraud Analytics Course</i>
</p>
