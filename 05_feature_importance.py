import pandas as pd
import numpy as np
import xgboost as xgb

print("Loading data...")
train_df = pd.read_csv('engineered_train_data_v4.csv')

X_train_full = train_df.drop(columns=['cust_id', 'revenue_2018_2019'])
y_spend_full = train_df['revenue_2018_2019']
y_class_full = (y_spend_full > 0).astype(int)

feature_names = X_train_full.columns

print("\nTraining Tuned Classifier (Stage 1: Will they return?)...")
classifier = xgb.XGBClassifier(
    n_estimators=100, learning_rate=0.05, max_depth=5, 
    subsample=0.9, colsample_bytree=0.9, random_state=42, eval_metric='logloss'
)
classifier.fit(X_train_full, y_class_full)

# Extract and sort Stage 1 importance
clf_importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance (Return Prob)': classifier.feature_importances_
}).sort_values(by='Importance (Return Prob)', ascending=False)


print("Training Tuned Regressor (Stage 2: How much will they spend?)...")
X_train_spenders = X_train_full[y_spend_full > 0]
y_spend_spenders_log = np.log1p(y_spend_full[y_spend_full > 0])

regressor = xgb.XGBRegressor(
    n_estimators=200, learning_rate=0.05, max_depth=3, 
    subsample=0.7, colsample_bytree=1.0, random_state=42, objective='reg:absoluteerror'
)
regressor.fit(X_train_spenders, y_spend_spenders_log)

# Extract and sort Stage 2 importance
reg_importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance (Spend Amount)': regressor.feature_importances_
}).sort_values(by='Importance (Spend Amount)', ascending=False)


print("\n" + "="*50)
print("🏆 STAGE 1 TOP 10 FEATURES: DRIVERS OF LOYALTY")
print("What makes a customer likely to return?")
print("="*50)
print(clf_importance.head(10).to_string(index=False))

print("\n" + "="*50)
print("💰 STAGE 2 TOP 10 FEATURES: DRIVERS OF SPEND")
print("What makes a returning customer spend more?")
print("="*50)
print(reg_importance.head(10).to_string(index=False))