import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set visualization style
sns.set_theme(style="whitegrid")

# 1. Load the datasets
# Assuming the files are in the same directory as your notebook
transactions = pd.read_csv('transactions_2016_2017.csv')
targets = pd.read_csv('customer_clv_train.csv')

print("Transactions shape:", transactions.shape)
print("Targets shape:", targets.shape)

# --- MISSING VALUES ---
print("\n--- Missing Values in Transactions ---")
missing_vals = transactions.isnull().sum()
print(missing_vals[missing_vals > 0])

# Example strategy: Fill missing categorical product info with 'Unknown'
cols_to_fill = ['prod_material', 'prod_color', 'prod_brand'] 
for col in cols_to_fill:
    if col in transactions.columns:
        transactions[col] = transactions[col].fillna('Unknown')

# --- OUTLIERS ---
# Visualize outliers in sale_revenue before handling
plt.figure(figsize=(10, 2))
sns.boxplot(x=transactions['sale_revenue'])
plt.title('Distribution of Sale Revenue (Before Clipping)')
plt.show()

# Example strategy: Cap extreme outliers at the 99th percentile 
# (This prevents a single massive purchase from skewing your model)
upper_limit = transactions['sale_revenue'].quantile(0.99)
lower_limit = transactions['sale_revenue'].quantile(0.01)

transactions['sale_revenue_clipped'] = transactions['sale_revenue'].clip(lower=lower_limit, upper=upper_limit)

# Check the cleaned distribution
plt.figure(figsize=(10, 2))
sns.boxplot(x=transactions['sale_revenue_clipped'])
plt.title('Distribution of Sale Revenue (After Clipping)')
plt.show()

# --- AGGREGATE HISTORICAL DATA ---
# Create a basic customer profile from 2016-2017 data
customer_history = transactions.groupby('cust_id').agg(
    total_spend_16_17=('sale_revenue', 'sum'),
    total_orders_16_17=('sale_id', 'nunique'),
    total_items_bought=('prod_id', 'count')
).reset_index()

# --- MERGE WITH TARGETS ---
# Merge history with the 2018-2019 targets
# Ensure the target column name matches your dataset (e.g., 'target_revenue' or 'clv')
target_col = 'revenue_2018_2019' # Adjust this to match customer_clv_train.csv actual column name
merged_data = pd.merge(customer_history, targets, on='cust_id', how='inner')

# Create a Churn Flag (1 if they generated zero revenue in 18-19, 0 if they returned)
merged_data['churned'] = (merged_data[target_col] == 0).astype(int)

print(f"\n--- Churn Breakdown ---")
print(merged_data['churned'].value_counts(normalize=True) * 100)

# --- VISUALIZE DIFFERENCES ---
# Let's see if churned customers spent less historically than retained customers
plt.figure(figsize=(8, 5))
sns.boxplot(
    data=merged_data, 
    x='churned', 
    y='total_spend_16_17', 
    showfliers=False # Hiding outliers here just to see the median box clearly
)
plt.title('Historical Spend (2016-17): Churned vs Retained Customers')
plt.xlabel('Did they Churn in 2018-19? (1 = Yes, 0 = No)')
plt.ylabel('Total Spend in 2016-17')
plt.show()