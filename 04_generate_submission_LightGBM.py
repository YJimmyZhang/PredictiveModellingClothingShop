import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import KFold

print("1. Loading raw data to extract Test Features...")
transactions = pd.read_csv('transactions_2016_2017.csv', dtype={'prod_size': str})
test_targets = pd.read_csv('customer_clv_test.csv')

# --- REPLICATE FEATURE ENGINEERING FOR ALL CUSTOMERS ---
transactions['order_date'] = pd.to_datetime(transactions['order_date'])
transactions['pack_date'] = pd.to_datetime(transactions['pack_date'])
transactions.sort_values(by=['cust_id', 'order_date'], inplace=True)
transactions['prev_order_date'] = transactions.groupby('cust_id')['order_date'].shift(1)
transactions['days_since_prev'] = (transactions['order_date'] - transactions['prev_order_date']).dt.days

transactions['order_month'] = transactions['order_date'].dt.month
transactions['order_year'] = transactions['order_date'].dt.year
transactions['order_year_month'] = transactions['order_date'].dt.to_period('M')

upper_limit = transactions['sale_revenue'].quantile(0.99)
lower_limit = transactions['sale_revenue'].quantile(0.01)
transactions['sale_revenue_clipped'] = transactions['sale_revenue'].clip(lower=lower_limit, upper=upper_limit)

snapshot_date = transactions['order_date'].max() + pd.Timedelta(days=1)
transactions['days_ago'] = (snapshot_date - transactions['order_date']).dt.days

transactions['spend_90d'] = np.where(transactions['days_ago'] <= 90, transactions['sale_revenue_clipped'], 0)
transactions['spend_180d'] = np.where(transactions['days_ago'] <= 180, transactions['sale_revenue_clipped'], 0)
transactions['spend_365d'] = np.where(transactions['days_ago'] <= 365, transactions['sale_revenue_clipped'], 0)
transactions['spend_2016'] = np.where(transactions['order_year'] == 2016, transactions['sale_revenue_clipped'], 0)
transactions['spend_2017'] = np.where(transactions['order_year'] == 2017, transactions['sale_revenue_clipped'], 0)

transactions['is_returned'] = transactions['returned_to_shop_id'].notnull().astype(int)
transactions['has_discount'] = (transactions['sale_discount_applied'] > 0).astype(int)
transactions['days_to_pack'] = (transactions['pack_date'] - transactions['order_date']).dt.days

transactions['prod_type_1'] = transactions['prod_type_1'].fillna('Unknown')
type_dummies = pd.get_dummies(transactions['prod_type_1'], prefix='pct_type')
transactions = pd.concat([transactions, type_dummies], axis=1)

agg_dict = {
    'tenure_days': pd.NamedAgg(column='order_date', aggfunc=lambda x: (snapshot_date - x.min()).days),
    'recency': pd.NamedAgg(column='order_date', aggfunc=lambda x: (snapshot_date - x.max()).days),
    'frequency': pd.NamedAgg(column='sale_id', aggfunc='nunique'),
    'monetary': pd.NamedAgg(column='sale_revenue_clipped', aggfunc='sum'),
    'avg_days_between_orders': pd.NamedAgg(column='days_since_prev', aggfunc='mean'),
    'spend_90d': pd.NamedAgg(column='spend_90d', aggfunc='sum'),
    'spend_180d': pd.NamedAgg(column='spend_180d', aggfunc='sum'),
    'spend_365d': pd.NamedAgg(column='spend_365d', aggfunc='sum'),
    'spend_2016': pd.NamedAgg(column='spend_2016', aggfunc='sum'),
    'spend_2017': pd.NamedAgg(column='spend_2017', aggfunc='sum'),
    'total_items': pd.NamedAgg(column='prod_id', aggfunc='count'),
    'total_returns': pd.NamedAgg(column='is_returned', aggfunc='sum'),
    'total_discount': pd.NamedAgg(column='sale_discount_applied', aggfunc='sum'),
    'discount_frequency': pd.NamedAgg(column='has_discount', aggfunc='mean'),
    'avg_days_to_pack': pd.NamedAgg(column='days_to_pack', aggfunc='mean'),
    'active_months': pd.NamedAgg(column='order_year_month', aggfunc='nunique'),
    'pct_holiday_purchases': pd.NamedAgg(column='order_month', aggfunc=lambda x: x.isin([10, 11, 12]).mean()),
    'pct_summer_purchases': pd.NamedAgg(column='order_month', aggfunc=lambda x: x.isin([4, 5, 6, 7, 8]).mean()),
    'unique_sizes': pd.NamedAgg(column='prod_size', aggfunc='nunique')
}

for col in type_dummies.columns:
    agg_dict[col] = pd.NamedAgg(column=col, aggfunc='mean')

all_customer_features = transactions.groupby('cust_id').agg(**agg_dict).reset_index()

all_customer_features['return_rate'] = all_customer_features['total_returns'] / all_customer_features['total_items']
all_customer_features['avg_item_price'] = all_customer_features['monetary'] / all_customer_features['total_items']
all_customer_features['yoy_diff'] = all_customer_features['spend_2017'] - all_customer_features['spend_2016']
all_customer_features['yoy_ratio'] = all_customer_features['spend_2017'] / (all_customer_features['spend_2016'] + 1)
all_customer_features['acceleration_90d'] = all_customer_features['spend_90d'] / (all_customer_features['spend_365d'] + 1)

all_customer_features['is_discount_hunter'] = (all_customer_features['discount_frequency'] >= 0.90).astype(int)
all_customer_features['is_serial_returner'] = (all_customer_features['return_rate'] >= 0.50).astype(int)
all_customer_features['is_size_consistent'] = (all_customer_features['unique_sizes'] <= 1).astype(int)

all_customer_features.fillna(0, inplace=True)

final_test_df = pd.merge(all_customer_features, test_targets, on='cust_id', how='inner')
X_test_final = final_test_df.drop(columns=['cust_id'])


print("2. Setting up 5-Fold Cross Validation with PURE LightGBM...")
train_df = pd.read_csv('engineered_train_data_v6.csv')
X_train_full = train_df.drop(columns=['cust_id', 'revenue_2018_2019']).values
y_spend_full = train_df['revenue_2018_2019'].values
y_class_full = (y_spend_full > 0).astype(int)
X_test_array = X_test_final.values

test_preds_prob = np.zeros(len(X_test_final))
test_preds_spend = np.zeros(len(X_test_final))

kf = KFold(n_splits=5, shuffle=True, random_state=42)

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_full)):
    print(f"\n--- Training Fold {fold + 1} / 5 ---")
    
    X_tr, y_class_tr = X_train_full[train_idx], y_class_full[train_idx]
    y_spend_tr = y_spend_full[train_idx]
    
    # 1. Train LightGBM Classifier (Using the original stable params)
    classifier = lgb.LGBMClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=5, 
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
    )
    classifier.fit(X_tr, y_class_tr)
    test_preds_prob += classifier.predict_proba(X_test_array)[:, 1] / 5.0
    
    # 2. Train LightGBM Regressor (Using OPTUNA Params)
    mask_spenders = y_spend_tr > 0
    X_tr_spenders = X_tr[mask_spenders]
    y_spend_spenders = y_spend_tr[mask_spenders]
    
    cap_value = np.percentile(y_spend_spenders, 99)
    y_spend_spenders_capped = np.clip(y_spend_spenders, a_min=None, a_max=cap_value)
    y_spend_log = np.log1p(y_spend_spenders_capped)
    
    regressor = lgb.LGBMRegressor(
        n_estimators=200, 
        learning_rate=0.017877039457480447, 
        max_depth=6, 
        num_leaves=19,
        min_child_samples=64,
        subsample=0.9579540899424266, 
        colsample_bytree=0.6500680714790052,
        random_state=42, 
        objective='mae', 
        verbose=-1
    )
    regressor.fit(X_tr_spenders, y_spend_log)
    test_preds_spend += np.expm1(regressor.predict(X_test_array)) / 5.0


print("\n3. Generating Final K-Fold Predictions...")
final_test_predictions = test_preds_prob * test_preds_spend

# APPLY THE WINNING 49% THRESHOLD
final_test_predictions[test_preds_prob < 0.49] = 0

submission = pd.DataFrame({
    'cust_id': final_test_df['cust_id'],
    'revenue_2018_2019': final_test_predictions
})

submission.to_csv('optuna_tuned_lightgbm_submission.csv', index=False)
print("SUCCESS! File 'optuna_tuned_lightgbm_submission.csv' is ready.")