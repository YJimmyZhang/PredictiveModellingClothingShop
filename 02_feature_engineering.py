import pandas as pd
import numpy as np

print("Loading data...")
transactions = pd.read_csv('transactions_2016_2017.csv', dtype={'prod_size': str})
targets = pd.read_csv('customer_clv_train.csv')

print("Preprocessing Dates and Sorting for Velocity...")
transactions['order_date'] = pd.to_datetime(transactions['order_date'])
transactions['pack_date'] = pd.to_datetime(transactions['pack_date'])
transactions.sort_values(by=['cust_id', 'order_date'], inplace=True)
transactions['prev_order_date'] = transactions.groupby('cust_id')['order_date'].shift(1)
transactions['days_since_prev'] = (transactions['order_date'] - transactions['prev_order_date']).dt.days

transactions['order_month'] = transactions['order_date'].dt.month
transactions['order_year'] = transactions['order_date'].dt.year
transactions['order_year_month'] = transactions['order_date'].dt.to_period('M')

print("Applying Outlier Constraints...")
upper_limit = transactions['sale_revenue'].quantile(0.99)
lower_limit = transactions['sale_revenue'].quantile(0.01)
transactions['sale_revenue_clipped'] = transactions['sale_revenue'].clip(lower=lower_limit, upper=upper_limit)

print("Calculating Velocity and Time-Window Features...")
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

print("Aggregating Massive Customer Profiles...")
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
    
    # ---> ADDED: Count of Unique Shoe Sizes <---
    'unique_sizes': pd.NamedAgg(column='prod_size', aggfunc='nunique')
}

for col in type_dummies.columns:
    agg_dict[col] = pd.NamedAgg(column=col, aggfunc='mean')

customer_features = transactions.groupby('cust_id').agg(**agg_dict).reset_index()

print("Calculating Final Derived Features...")
customer_features['return_rate'] = customer_features['total_returns'] / customer_features['total_items']
customer_features['avg_item_price'] = customer_features['monetary'] / customer_features['total_items']
customer_features['yoy_diff'] = customer_features['spend_2017'] - customer_features['spend_2016']
customer_features['yoy_ratio'] = customer_features['spend_2017'] / (customer_features['spend_2016'] + 1)
customer_features['acceleration_90d'] = customer_features['spend_90d'] / (customer_features['spend_365d'] + 1)

# ---> ADDED: Psychological Persona Flags <---
customer_features['is_discount_hunter'] = (customer_features['discount_frequency'] >= 0.90).astype(int)
customer_features['is_serial_returner'] = (customer_features['return_rate'] >= 0.50).astype(int)
customer_features['is_size_consistent'] = (customer_features['unique_sizes'] <= 1).astype(int)

customer_features.fillna(0, inplace=True)

print("Merging with Targets...")
final_train_df = pd.merge(customer_features, targets, on='cust_id', how='inner')

final_train_df.to_csv('engineered_train_data_v6.csv', index=False)
print(f"Saved successfully! Your dataset now has {final_train_df.shape[1]} highly advanced columns.")