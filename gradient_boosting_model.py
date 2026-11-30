import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, brier_score_loss, confusion_matrix, classification_report
)

# Load cleaned dataset
file_path = 'Data_Files/HotelBookings_Cleaned_NoDuplicates.xlsx'
df = pd.read_excel(file_path)

# Drop post-booking leakage columns
df = df.drop(columns=['reservation_status', 'reservation_status_date'])

# Top 10 predictors identified via feature importance & principle of parsimony
top10_features = [
    'country', 'lead_time', 'market_segment', 'total_of_special_requests',
    'required_car_parking_spaces', 'agent', 'deposit_type',
    'previous_cancellations', 'booking_changes', 'arrival_date_year'
]

X = df[top10_features].copy()
y = df['is_canceled']

# Encode categorical variables
le = LabelEncoder()
for col in X.select_dtypes(include='object').columns:
    X[col] = le.fit_transform(X[col])

# 75/25 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train Gradient Boosting Classifier
gb_model = GradientBoostingClassifier(
    n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42
)
gb_model.fit(X_train, y_train)

# Generate predictions and calibrated probabilities
y_pred = gb_model.predict(X_test)
y_prob = gb_model.predict_proba(X_test)[:, 1]

# Evaluate model performance and calibration
print(f"Accuracy:    {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision:   {precision_score(y_test, y_pred):.4f}")
print(f"Recall:      {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score:    {f1_score(y_test, y_pred):.4f}")
print(f"ROC AUC:     {roc_auc_score(y_test, y_prob):.4f}")
print(f"Brier Score: {brier_score_loss(y_test, y_prob):.4f}")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

