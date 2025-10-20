# main experiment script for training and evaluating a LightGBM model

# --- 1. import libraries and self-defined modules ---
print("--- [step 1/8] importing libraries and modules ---")
#libraries
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import torch
import joblib  
import matplotlib.pyplot as plt
import seaborn as sns

# self-defined modules
import data_processing as dp
import feature_engineering as fe
from dae_model import DenoisingAutoencoder, DAETrainer, load_dae_config, load_encoder
from lightgbm_model import LightGBMModel, load_lgbm_config

# define global paths
RAW_DATA_PATH = 'train.parquet'
SCALER_PATH = Path('models') / 'robust_scaler.joblib'
LGBM_CONFIG_PATH = 'config.yaml'
DAE_CONFIG_PATH = 'dae_config.yaml'
MODELS_DIR = Path('models')
MODELS_DIR.mkdir(exist_ok=True) 
ENCODER_PATH = MODELS_DIR / 'dae_encoder.pth'
LGBM_MODEL_PATH = MODELS_DIR / 'lgbm_model.txt'

def main():
    """main function to run the full experiment pipeline."""

    # --- 2. Load configuration files ---
    print("\n--- [step 2/8] loading configuration files ---")
    lgbm_config = load_lgbm_config(LGBM_CONFIG_PATH)
    dae_config = load_dae_config(DAE_CONFIG_PATH)
    print("Configuration files loaded successfully.")

    # --- 3. Load and initially clean data ---
    print("\n--- [step 3/8] loading and initial cleaning data ---")
    df_raw = dp.load_and_clean_data(RAW_DATA_PATH)

    # --- 4. Feature Engineering ---
    print("\n--- [step 4/8] performing feature engineering ---")
    df_features = fe.create_all_features(df_raw)
    df_features.dropna(inplace=True) 
    print(f"Feature engineering completed. Final data shape: {df_features.shape}")

    # --- 5. data splitting ---
    print("\n--- [step 5/8] splitting data into train and validation sets ---")
    df_train, df_val = dp.time_series_train_val_split(
        df=df_features,
        train_ratio=0.8  
    )

    # separate features and target
    X_train, y_train = dp.separate_features_target(df_train)
    X_val, y_val = dp.separate_features_target(df_val)
    
    # --- 6. DAE dimensionality reduction ---
    print("\n--- [step 6/8] processing anonymized features (using DAE for dimensionality reduction) ---")

    anonymized_features = [col for col in X_train.columns if col.startswith('X')]
    dae_config['architecture']['input_dim'] = len(anonymized_features)

    # standardize anonymized features
    scaler = RobustScaler()
    X_train_anon_scaled = scaler.fit_transform(X_train[anonymized_features])
    X_val_anon_scaled = scaler.transform(X_val[anonymized_features])

    joblib.dump(scaler, SCALER_PATH)
    print(f"standardize scaler saved to {SCALER_PATH}")

    # --- DAE training ---
    dae = DenoisingAutoencoder(config=dae_config)
    trainer = DAETrainer(model=dae, config=dae_config)
    trainer.fit(X_train_anon_scaled, X_val_anon_scaled)
    trainer.save_encoder(ENCODER_PATH)

    # Load encoder and perform dimensionality reduction
    device = torch.device(dae_config.get('device', 'cpu'))
    encoder = load_encoder(config=dae_config, filepath=ENCODER_PATH)
    encoder.to(device)
    encoder.eval()
    
    def transform_features(data, encoder_model, device):
        with torch.no_grad():
            tensor_data = torch.from_numpy(data).float().to(device)
            reduced_data = encoder_model(tensor_data)
            return reduced_data.cpu().numpy()

    X_train_reduced = transform_features(X_train_anon_scaled, encoder, device)
    X_val_reduced = transform_features(X_val_anon_scaled, encoder, device)

    # --- 7. Feature integration ---
    print("\n--- [step 7/8] integrating features ---")

    base_features = [col for col in X_train.columns if not col.startswith('X')]
    reduced_cols = [f'DAE_{i}' for i in range(X_train_reduced.shape[1])]
    
    X_train_reduced_df = pd.DataFrame(X_train_reduced, index=X_train.index, columns=reduced_cols)
    X_val_reduced_df = pd.DataFrame(X_val_reduced, index=X_val.index, columns=reduced_cols)
    
    X_train_final = pd.concat([X_train[base_features], X_train_reduced_df], axis=1)
    X_val_final = pd.concat([X_val[base_features], X_val_reduced_df], axis=1)

    print(f"final data shape: {X_train_final.shape}")

    # --- 8. Training LightGBM model ---
    print("\n--- [step 8/8] training LightGBM model ---")

    lgbm = LightGBMModel(params=lgbm_config['model_params'])
    lgbm.fit(X_train_final, y_train, X_val_final, y_val, training_params=lgbm_config['training_params'])
    
    print("lightGBM has been trained.")
    
    # save the trained model
    lgbm.save(LGBM_MODEL_PATH)


    print("\n--- visualizing feature importances ---")
    # get feature importances
    importances_df = lgbm.get_feature_importances()
    # set the number of top N features to display
    N = 10
    top_n_features = importances_df.head(N)

    plt.figure(figsize=(12, N * 0.3)) 
    sns.barplot(x='importance', y='feature', data=top_n_features, palette='viridis')
    plt.title(f'Top {N} Feature Importances (LightGBM)', fontsize=16)
    plt.xlabel('Importance (Gain)', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.tight_layout() 

    # save the figure
    plt.savefig('feature_importance.png', dpi=300)
    print(f"feature importance chart saved to 'feature_importance.png'")

    # print top N features to console
    print(f"\n--- Top {N} Important Features ---")
    print(top_n_features)

if __name__ == '__main__':
    main()