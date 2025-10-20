# Prediction Script

# --- 1. Import libraries and modules ---
print("--- [step 1/7] importing libraries and modules ---")
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import RobustScaler
import torch
import joblib
import lightgbm as lgb  # Import lightgbm for feature name alignment

# Import self-defined modules
import feature_engineering as fe
from dae_model import load_dae_config, load_encoder
from lightgbm_model import load_lgbm_config, LightGBMModel

# Define global constants and paths

# --- input ---
TEST_DATA_PATH = 'test.parquet'
LGBM_CONFIG_PATH = 'config.yaml'
DAE_CONFIG_PATH = 'dae_config.yaml'
MODELS_DIR = Path('models')

# --- Load pre-trained model/transformer paths ---
SCALER_PATH = MODELS_DIR / 'robust_scaler.joblib'
ENCODER_PATH = MODELS_DIR / 'dae_encoder.pth'
LGBM_MODEL_PATH = MODELS_DIR / 'lgbm_model.txt'
DROPPED_COLUMNS_PATH = Path('columns_to_drop_test.csv')

# --- output paths ---
PREDICTIONS_OUTPUT_PATH = 'predictions.csv'

def predict():
    """Main function to run the complete prediction pipeline."""
    
    # --- 2. Load config files ---
    print("\n--- [step 2/7] loading config files... ---")
    lgbm_config = load_lgbm_config(LGBM_CONFIG_PATH)
    dae_config = load_dae_config(DAE_CONFIG_PATH)
    print("Config files loaded successfully.")

    # --- 3. Load test data and apply initial cleaning ---
    print(f"\n--- [step 3/7] loading test data: {TEST_DATA_PATH} ---")
    try:
        df_test_raw = pd.read_parquet(TEST_DATA_PATH)
    except FileNotFoundError:
        print(f"❌ Error: File '{TEST_DATA_PATH}' not found.")
        raise

    # Drop columns that were removed during training due to infinity values
    if DROPPED_COLUMNS_PATH.exists():
        dropped_cols_df = pd.read_csv(DROPPED_COLUMNS_PATH)
        # Assuming the column name in the saved file is the first one
        col_name = dropped_cols_df.columns[0]
        cols_to_drop = dropped_cols_df[col_name].tolist()

        cols_to_drop_in_test = [col for col in cols_to_drop if col in df_test_raw.columns]
        df_test_raw.drop(columns=cols_to_drop_in_test, inplace=True)
        print(f"Deleted {len(cols_to_drop_in_test)} columns based on training info.")

    print("\n--- [step 4/7] engineering features for test data... ---")
    
    # Manually call feature engineering functions, skipping time-based ones
    # 1. Add microstructure features
    df_test_features = df_test_raw.copy()
    df_test_features = fe.add_order_book_imbalance(df_test_features)
    df_test_features = fe.add_trade_flow_imbalance(df_test_features)
    df_test_features = fe.add_ask_absorption_rate(df_test_features)
    df_test_features = fe.add_bid_absorption_rate(df_test_features)
    
    # 2. Add rolling and difference features (based on row order)
    features_for_ts = ['obi', 'tfi', 'volume', 'ask_absorption_rate', 'bid_absorption_rate']
    windows_for_ma = [5, 10, 30]
    periods_for_roc = [1, 5, 10]
    df_test_features = fe.add_moving_averages(df_test_features, features=features_for_ts, windows=windows_for_ma)
    df_test_features = fe.add_rate_of_change(df_test_features, features=features_for_ts, periods=periods_for_roc)

    # 3. Explicitly skip time-based features
    print("Warning: Skipping time-based features due to lack of timestamp.")
    
    # 4. Fill NaN values generated during feature engineering
    df_test_features.fillna(0, inplace=True)
    print("Test data feature engineering completed.")

    # --- 5. Load pre-trained transformers and apply to test data ---
    print("\n--- [step 5/7] loading transformers and applying to test data... ---")
    
    scaler = joblib.load(SCALER_PATH)
    anonymous_features = [col for col in df_test_features.columns if col.startswith('X')]
    dae_config['architecture']['input_dim'] = len(anonymous_features)
    # Crucially, only use .transform() on test data
    X_test_anon_scaled = scaler.transform(df_test_features[anonymous_features])
    print("Anonymized features scaling completed.")

    device = torch.device(dae_config.get('device', 'cpu'))
    encoder = load_encoder(config=dae_config, filepath=ENCODER_PATH)
    encoder.to(device)
    encoder.eval()

    def transform_features(data, encoder_model, device):
        with torch.no_grad():
            tensor_data = torch.from_numpy(data).float().to(device)
            reduced_data = encoder_model(tensor_data)
            return reduced_data.cpu().numpy()
            
    X_test_reduced = transform_features(X_test_anon_scaled, encoder, device)
    print("Anonymized features dimensionality reduction completed.")

    # --- 6. Integrate final feature set ---
    print("\n--- [step 6/7] integrating final feature set ---")
    
    base_features = [col for col in df_test_features.columns if not col.startswith('X_')]
    reduced_cols = [f'DAE_{i}' for i in range(X_test_reduced.shape[1])]

    X_test_reduced_df = pd.DataFrame(X_test_reduced, index=df_test_features.index, columns=reduced_cols)
    X_test_final = pd.concat([df_test_features[base_features], X_test_reduced_df], axis=1)

    # Align feature columns to match the training set
    print("Aligning feature columns with the trained model...")
    lgbm_booster = lgb.Booster(model_file=LGBM_MODEL_PATH)
    train_feature_names = lgbm_booster.feature_name()

    # For any feature the model was trained on but is missing in the test set (e.g., time features), create it and fill with a neutral value like 0.
    for col in train_feature_names:
        if col not in X_test_final.columns:
            X_test_final[col] = 0
            
    # Enforce the exact same column order as during training.
    X_test_final = X_test_final[train_feature_names]
    print(f"Final test data shape after alignment: {X_test_final.shape}")

    # --- 7. Load pre-trained model and make predictions ---
    print("\n--- [step 7/7] loading LightGBM model and making predictions... ---")
    lgbm = LightGBMModel.load(LGBM_MODEL_PATH, params=lgbm_config['model_params'])
    predictions = lgbm.predict(X_test_final)

    predictions_df = pd.DataFrame({'predicted_label': predictions})
    predictions_df.to_csv(PREDICTIONS_OUTPUT_PATH)

    print("\n--- Prediction completed ---")
    print(f"Predictions saved successfully to '{PREDICTIONS_OUTPUT_PATH}'.")
    print("Prediction preview:")
    print(predictions_df.head())

if __name__ == '__main__':
    predict()