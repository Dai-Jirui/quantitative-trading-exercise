# Feature Engineering Module for Quantitative Trading Project

# import libraries
import pandas as pd
import numpy as np

# 1. Microstructure Features (These features capture the state of the order book and trade flow.)


def add_order_book_imbalance(df: pd.DataFrame) -> pd.DataFrame:
    
    # Calculate the sum of bid and ask quantities
    sum_qty = df['bid_qty'] + df['ask_qty']
    
    # Calculate OBI, handle division by zero by filling resulting NaNs with 0
    df['obi'] = (df['bid_qty'] - df['ask_qty']) / sum_qty
    df['obi'] = df['obi'].fillna(0)
    
    return df


def add_trade_flow_imbalance(df: pd.DataFrame) -> pd.DataFrame:
  
    # Calculate the sum of buy and sell trade quantities
    sum_trade_qty = df['buy_qty'] + df['sell_qty']
    
    # Calculate TFI, handle division by zero by filling resulting NaNs with 0
    df['tfi'] = (df['buy_qty'] - df['sell_qty']) / sum_trade_qty
    df['tfi'] = df['tfi'].fillna(0)
    
    return df


def add_ask_absorption_rate(df: pd.DataFrame) -> pd.DataFrame:
   
    # Get the ask quantity from the previous timestamp using .shift(1)
    prev_ask_qty = df['ask_qty'].shift(1)
    
    # Calculate the absorption rate
    df['ask_absorption_rate'] = df['buy_qty'].div(prev_ask_qty)
    
    # Replace infinite values (from division by zero) with a high number or 0
    df['ask_absorption_rate'] = df['ask_absorption_rate'].replace([np.inf, -np.inf], 0).fillna(0)
    
    return df

def add_bid_absorption_rate(df: pd.DataFrame) -> pd.DataFrame:
   
    # Get the bid quantity from the previous timestamp using .shift(1)
    prev_bid_qty = df['bid_qty'].shift(1)
    
    # Calculate the absorption rate
    df['bid_absorption_rate'] = df['sell_qty'].div(prev_bid_qty)
    
    # Clean up potential inf and NaN values
    df['bid_absorption_rate'] = df['bid_absorption_rate'].replace([np.inf, -np.inf], 0).fillna(0)
    
    return df


# 2. Time-Series Derived Features (These features capture trends and momentum over time.)

def add_moving_averages(df: pd.DataFrame, features: list, windows: list) -> pd.DataFrame:
   
    for feature in features:
        if feature in df.columns:
            for window in windows:
                new_col_name = f'{feature}_ma_{window}'
                df[new_col_name] = df[feature].rolling(window=window).mean()
    return df


def add_rate_of_change(df: pd.DataFrame, features: list, periods: list) -> pd.DataFrame:
   
    for feature in features:
        if feature in df.columns:
            for period in periods:
                new_col_name = f'{feature}_roc_{period}'
                df[new_col_name] = df[feature].diff(periods=period)
    return df


# 3. Time-Based Features (These features extract cyclical information from the timestamp index.)

def add_time_based_features(df: pd.DataFrame) -> pd.DataFrame:

    if isinstance(df.index, pd.DatetimeIndex):
        df['hour'] = df.index.hour
        df['minute'] = df.index.minute
        df['dayofweek'] = df.index.dayofweek
    else:
        print("Warning: DataFrame index is not a DatetimeIndex. Cannot add time-based features.")
        
    return df


# Main Orchestration Function (A convenient wrapper to run all feature engineering steps.)

def create_all_features(df: pd.DataFrame) -> pd.DataFrame:

    print("Starting feature engineering pipeline...")
    
    # Ensure index is sorted for time-series features
    df.sort_index(inplace=True)
    
    # Add microstructure features
    df = add_order_book_imbalance(df)
    df = add_trade_flow_imbalance(df)
    df = add_ask_absorption_rate(df)
    df = add_bid_absorption_rate(df)
    print("Step 1/4: Microstructure features added.")
    
    # Add time-based features
    df = add_time_based_features(df)
    print("Step 2/4: Time-based features added.")
    
    # Define parameters for time-series derived features
    features_for_ts = ['obi', 'tfi', 'volume', 'ask_absorption_rate', 'bid_absorption_rate']
    windows_for_ma = [5, 10, 30]
    periods_for_roc = [1, 5, 10]
    
    # Add moving averages and rate of change
    df = add_moving_averages(df, features=features_for_ts, windows=windows_for_ma)
    print("Step 3/4: Moving averages added.")
    df = add_rate_of_change(df, features=features_for_ts, periods=periods_for_roc)
    print("Step 4/4: Rate of change features added.")
    
    print("Feature engineering pipeline finished.")
    return df