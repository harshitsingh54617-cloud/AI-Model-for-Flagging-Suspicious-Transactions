import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings('ignore')

# Load dataset
df = pd.read_csv("D:/project/PS_20174392719_1491204439457_log.csv")


# Feature engineering function
def create_features(df):
    # Convert step to datetime (assuming each step is 1 hour)
    df['timestamp'] = pd.to_datetime('2017-01-01') + pd.to_timedelta(df['step'], 'h')
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # Calculate transaction velocity features
    df = df.sort_values(['nameOrig', 'timestamp'])
    df['time_since_last_txn'] = df.groupby('nameOrig')['timestamp'].diff().dt.total_seconds() / 60
    df['time_since_last_txn'].fillna(24*60, inplace=True)
    
    # Calculate amount statistics per customer
    customer_stats = df.groupby('nameOrig').agg({
        'amount': ['mean', 'std', 'count'],
        'timestamp': ['min', 'max']
    }).reset_index()
    
    customer_stats.columns = ['nameOrig', 'cust_mean_amount', 'cust_std_amount', 
                             'cust_transaction_count', 'first_transaction', 'last_transaction']
    
    customer_stats['days_as_customer'] = (customer_stats['last_transaction'] - 
                                         customer_stats['first_transaction']).dt.days
    customer_stats.drop(['first_transaction', 'last_transaction'], axis=1, inplace=True)
    
    # Merge customer stats
    df = pd.merge(df, customer_stats, on='nameOrig', how='left')
    
    # Calculate Z-score for amount
    df['amount_zscore'] = (df['amount'] - df['cust_mean_amount']) / df['cust_std_amount']
    df['amount_zscore'].fillna(0, inplace=True)
    df['amount_zscore'].replace([np.inf, -np.inf], 0, inplace=True)
    
    # Encoding categorical variables
    le = LabelEncoder()
    df['type_encoded'] = le.fit_transform(df['type'])
    
    return df

# Apply feature engineering
df_engineered = create_features(df)
df_engineered.to_csv("engineered_data.csv", index=False)