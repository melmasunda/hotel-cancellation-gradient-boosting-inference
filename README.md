# 📊 Hotel Booking Cancellation Prediction: Statistical Inference & Gradient Boosting
### End-to-End CRISP-DM Modeling, Hypothesis Testing, and Probability Calibration (ISOM 631)

### 📈 Key Model Results (Gradient Boosting vs. Logistic Regression)

| Metric | Logistic Regression (Baseline) | Gradient Boosting (Final) |
| :--- | :---: | :---: |
| **Accuracy** | 77.4% | **83.7%** |
| **Precision** | 64.8% | **75.4%** |
| **Recall** | 36.5% | **59.3%** |
| **F1 Score** | 0.467 | **0.664** |
| **ROC-AUC** | — | **0.8974** |
| **Brier Score (Calibration)** | — | **0.1139** |

---

## 📄 Project Overview
Following the structured **CRISP-DM** methodology on 119,390 hotel booking records (87,396 unique records post-cleaning), this project evaluates two complementary modeling paradigms to predict reservation cancellations and reduce revenue loss:
1. **Statistical Inference (`statsmodels` Logit):** Built a parsimonious 14-predictor Logistic Regression model validated via Variance Inflation Factor (VIF) multicollinearity diagnostics, p-value hypothesis testing, 95% confidence intervals, and AIC/BIC reduction.
2. **Predictive Performance & Calibration (`scikit-learn` Gradient Boosting):** Trained a Gradient Boosting classifier streamlined to the **top 10 most impactful predictors**, boosting cancellation recall from 36.5% to 59.3% while achieving well-calibrated probability estimates (Brier Score = 0.1139) suitable for real-time risk thresholds.

## 🔍 Key Cancellation Drivers & Business Recommendations
- **Top Risk Drivers:** Longer booking lead times, guest country of origin, Online Travel Agency (OTA) market segments, and prior cancellation history significantly increase cancellation risk.
- **Retention Signals:** Total special requests, booking modifications, and repeat guest status strongly reduce cancellation likelihood.
- **Operational Deployment:** Designed a real-time scoring workflow that flags reservations exceeding a **>70% cancellation probability threshold** for targeted confirmation outreach, non-refundable deposit incentives, and dynamic overbooking buffers.

## 🧰 Tools & Libraries Used
- **Language:** Python
- **Statistical & ML Libraries:** `statsmodels` (Logit, VIF), `scikit-learn` (GradientBoostingClassifier, LogisticRegression)
- **Data Manipulation & Visualization:** `pandas`, `numpy`, `matplotlib`, `seaborn`

