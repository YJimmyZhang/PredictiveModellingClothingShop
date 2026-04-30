import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
import optuna
import warnings

# Suppress LightGBM info messages to keep the terminal clean
warnings.filterwarnings("ignore")

print("1. Loading engineered data (v6)...")
df = pd.read_csv('engineered_train_data_v6.csv')

X_full = df.drop(columns=['cust_id', 'revenue_2018_2019']).values
y_spend_full = df['revenue_2018_2019'].values
y_class_full = (y_spend_full > 0).astype(int)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

print("2. Pre-calculating Classifier Probabilities (to save time)...")
# We only need to do this once!
oof_probabilities = np.zeros(len(X_full))

for train_idx, val_idx in kf.split(X_full):
    X_tr, y_class_tr = X_full[train_idx], y_class_full[train_idx]
    X_val = X_full[val_idx]
    
    classifier = lgb.LGBMClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=5, 
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
    )
    classifier.fit(X_tr, y_class_tr)
    oof_probabilities[val_idx] = classifier.predict_proba(X_val)[:, 1]

print("Classifier OOF pre-calculated! Starting Optuna Regressor Tuning...\n")

# --- OPTUNA OBJECTIVE FUNCTION ---
def objective(trial):
    # 1. Let Optuna suggest hyperparameters for the Regressor
    params = {
        'n_estimators': 200, # Keep this fixed for consistency
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 8),
        'num_leaves': trial.suggest_int('num_leaves', 10, 100),
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'random_state': 42,
        'objective': 'mae',
        'verbose': -1
    }
    
    # We must ensure num_leaves is never greater than 2^max_depth to avoid errors
    max_leaves_allowed = 2 ** params['max_depth']
    if params['num_leaves'] > max_leaves_allowed:
        params['num_leaves'] = max_leaves_allowed

    oof_spend_preds = np.zeros(len(X_full))
    
    # 2. Train the Regressor using K-Fold
    for train_idx, val_idx in kf.split(X_full):
        X_tr, y_spend_tr = X_full[train_idx], y_spend_full[train_idx]
        X_val = X_full[val_idx]
        
        # Isolate spenders
        mask_spenders = y_spend_tr > 0
        X_tr_spenders = X_tr[mask_spenders]
        y_spend_spenders = y_spend_tr[mask_spenders]
        
        # Defensive Cap
        cap_value = np.percentile(y_spend_spenders, 99)
        y_spend_capped = np.clip(y_spend_spenders, a_min=None, a_max=cap_value)
        y_spend_log = np.log1p(y_spend_capped)
        
        # Train and Predict
        regressor = lgb.LGBMRegressor(**params)
        regressor.fit(X_tr_spenders, y_spend_log)
        
        oof_spend_preds[val_idx] = np.expm1(regressor.predict(X_val))

    # 3. Blend, Apply Threshold, and Score
    final_oof_preds = oof_probabilities * oof_spend_preds
    final_oof_preds[oof_probabilities < 0.49] = 0
    
    # Optuna will try to MINIMIZE this score
    mae = mean_absolute_error(y_spend_full, final_oof_preds)
    return mae

# --- RUN THE STUDY ---
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=50)

print("\n" + "="*50)
print("🏆 OPTUNA TUNING COMPLETE")
print("="*50)
print(f"BEST LOCAL MAE: €{study.best_value:.4f}")
print("BEST HYPERPARAMETERS:")
for key, value in study.best_params.items():
    print(f"    '{key}': {value},")
print("="*50)