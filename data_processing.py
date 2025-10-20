# Data Processing Module

# This script contains functions for loading, cleaning, and splitting the time-series data for the quantitative trading project.

#import libraries
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional
from typing import Union

# Data Loading and Initial Cleaning

def load_and_clean_data(file_path: Union[str, Path]) -> pd.DataFrame:
    
    print(f"--- loading data from {file_path} ---")
    try:
        df = pd.read_parquet(file_path)
    except FileNotFoundError:
        print(f"fault: file '{file_path}' not found.")
        raise

    print("Data loading successful.")

    # 1. Intelligent processing of timestamp index (core modification part)
    if isinstance(df.index, pd.DatetimeIndex):
        print("Detected 'timestamp' is already a DatetimeIndex.")
    elif 'timestamp' in df.columns:
        print("Detected 'timestamp' is a regular column, setting it as index...")
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
        print(" 'timestamp' has been set as index.")
    else:
        raise ValueError("fault: 'timestamp' not found, index is not datetime format.")

    # Ensure the index is sorted
    df.sort_index(inplace=True)


    # 2. Identify and remove columns with infinite values 
    numeric_cols = df.select_dtypes(include=np.number).columns
    inf_counts_per_col = np.isinf(df[numeric_cols]).sum()
    cols_to_drop = inf_counts_per_col[inf_counts_per_col > 0].index.tolist()

    if cols_to_drop:
        print(f"find {len(cols_to_drop)} columns with infinite values, deleting...")
        df.drop(columns=cols_to_drop, inplace=True)
        print("Infinite value columns have been deleted.")
    else:
        print("No infinite value columns found.")

    print(f"--- Data loading and initial cleaning completed. Final shape: {df.shape} ---")
    return df


# Time-Series Data Splitting

def time_series_train_val_split(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
   
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame index must be a DatetimeIndex for time series splitting.")

    if not df.index.is_monotonic_increasing:
        print("Warning: DataFrame index is not sorted by time, sorting...")
        df.sort_index(inplace=True)
        
    n_samples = len(df)
    
    train_end_idx = int(n_samples * train_ratio)
    
    df_train = df.iloc[:train_end_idx]
    df_val = df.iloc[train_end_idx:]
    
    print("--- data split ---")
    print(f"Training set: {df_train.shape[0]} rows | Time from {df_train.index.min()} to {df_train.index.max()}")
    print(f"Validation set: {df_val.shape[0]} rows | Time from {df_val.index.min()} to {df_val.index.max()}")

    return df_train, df_val


def separate_features_target(
    df: pd.DataFrame,
    target_column: str = 'label'
) -> Tuple[pd.DataFrame, pd.Series]:
    
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in DataFrame.")
    
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    return X, y