# LightGBM model module

import lightgbm as lgb
import pandas as pd
import yaml
from pathlib import Path
import numpy as np
from typing import Union

class LightGBMModel:

    def __init__(self, params: dict):
       
        self.params = params
        self.model = None 
        self.feature_importances_ = None 

    def fit(self, 
            X_train: pd.DataFrame, 
            y_train: pd.Series, 
            X_val: pd.DataFrame, 
            y_val: pd.Series,
            training_params: dict):

        print("start lightGBM model training...")

        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

        # Define early stopping callback
        callbacks = [
            lgb.early_stopping(
                stopping_rounds=training_params['stopping_rounds'],
                verbose=True
            ),
            lgb.log_evaluation(period=training_params['verbose_eval'])
        ]

        # Train the model
        self.model = lgb.train(
            params=self.params,
            train_set=train_data,
            num_boost_round=training_params['num_boost_round'],
            valid_sets=[val_data],
            valid_names=['validation'],
            callbacks=callbacks
        )
        print("Model training completed.")

        print("calculating feature importances...")
        self.feature_importances_ = pd.DataFrame({
            'feature': self.model.feature_name(),
            'importance': self.model.feature_importance(importance_type='gain'),
        }).sort_values('importance', ascending=False)
        print("feature importances calculated.")


    def get_feature_importances(self) -> pd.DataFrame:
       
        if self.feature_importances_ is None:
            raise RuntimeError("feature importances not available. Please train the model first.")
        return self.feature_importances_


    def predict(self, X: pd.DataFrame) -> pd.Series:
        
        if self.model is None:
            raise RuntimeError("Model is not trained yet. Please train the model before prediction.")

        print("Making predictions...")
        predictions = self.model.predict(X)
        return pd.Series(predictions, index=X.index)

    def save(self, filepath: Union[str, Path]):
        
        if self.model is None:
            raise RuntimeError("no model to save. Please train the model before saving.")

        # Ensure the directory for the save path exists
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        print(f"Saving model to {filepath}...")
        self.model.save_model(str(filepath))
        print("Model saved successfully.")

    @classmethod
    def load(cls, filepath: Union[str, Path], params: dict):
       
        print(f"loading model from {filepath}")
        booster = lgb.Booster(model_file=str(filepath))
        model_instance = cls(params)
        model_instance.model = booster
        print("Model loaded successfully.")
        return model_instance


def load_lgbm_config(config_path: Union[str, Path]) -> dict:
    """Helper function to load YAML configuration files."""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config



