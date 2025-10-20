#PyTorch Denoising Autoencoder Module

#This script defines the DAE model architecture and a trainer class to handle the training loop, noise injection, and model saving/loading.

#import libraries
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml
from pathlib import Path
import numpy as np
from typing import Union


# Model Architecture
class DenoisingAutoencoder(nn.Module):
    
    def __init__(self, config: dict):
        super(DenoisingAutoencoder, self).__init__()
        
        arch = config['architecture']
        input_dim = arch['input_dim']
        encoder_layers = arch['encoder_layers']
        decoder_layers = arch['decoder_layers']
        activation_func_name = arch.get('activation_function', 'relu')

        if activation_func_name == 'relu':
            activation = nn.ReLU()
        elif activation_func_name == 'leaky_relu':
            activation = nn.LeakyReLU()
        else:
            raise ValueError("Unsupported activation function")

        # --- Encoder ---
        encoder_modules = []
        last_dim = input_dim
        for dim in encoder_layers:
            encoder_modules.append(nn.Linear(last_dim, dim))
            encoder_modules.append(activation)
            last_dim = dim
        self.encoder = nn.Sequential(*encoder_modules)

        # --- Decoder ---
        decoder_modules = []
        # last_dim is now the bottleneck dimension
        for dim in decoder_layers:
            decoder_modules.append(nn.Linear(last_dim, dim))
            decoder_modules.append(activation)
            last_dim = dim
        decoder_modules.append(nn.Linear(last_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_modules)

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# Model Trainer
class DAETrainer:
    
    def __init__(self, model: DenoisingAutoencoder, config: dict):
        self.config = config
        self.device = self._get_device()
        self.model = model.to(self.device)
        
        train_cfg = config['training']
        if train_cfg['optimizer'].lower() == 'adam':
            self.optimizer = torch.optim.Adam(
                self.model.parameters(), 
                lr=train_cfg['learning_rate'],
                weight_decay=train_cfg['weight_decay']
            )
        else: 
            self.optimizer = torch.optim.SGD(
                self.model.parameters(), 
                lr=train_cfg['learning_rate']
            )
        
        self.criterion = nn.MSELoss() 

    def _get_device(self):
        """Selects the device (GPU or CPU) for training."""
        device_cfg = self.config.get('device', 'cpu')
        if device_cfg == 'cuda' and torch.cuda.is_available():
            print("CUDA is available. Using GPU for training.")
            return torch.device('cuda')
        print("CUDA not available or not configured. Using CPU for training.")
        return torch.device('cpu')

    def _add_noise(self, inputs: torch.Tensor):
        """Adds noise to the input tensor based on the config."""
        noise_cfg = self.config['denoising']
        noise_type = noise_cfg.get('noise_type', 'masking')

        if noise_type == 'masking':
            masking_ratio = noise_cfg.get('masking_ratio', 0.2)
            noise = torch.rand(inputs.shape) > masking_ratio
            return inputs * noise.to(self.device)
        
        elif noise_type == 'gaussian':
            std = noise_cfg.get('gaussian_noise_std', 0.1)
            noise = torch.randn(inputs.shape) * std
            return inputs + noise.to(self.device)
        
        else:
            return inputs 

    def fit(self, X_train: np.ndarray, X_val: np.ndarray):
        
        batch_size = self.config['training']['batch_size']
        num_epochs = self.config['training']['num_epochs']
        
        # Create DataLoaders
        train_dataset = TensorDataset(torch.from_numpy(X_train).float())
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        val_dataset = TensorDataset(torch.from_numpy(X_val).float())
        val_loader = DataLoader(val_dataset, batch_size=batch_size)

        print("Starting DAE training...")
        for epoch in range(num_epochs):
            self.model.train()
            train_loss = 0.0
            for (clean_inputs,) in train_loader:
                clean_inputs = clean_inputs.to(self.device)
                
                # 1. Add noise
                noisy_inputs = self._add_noise(clean_inputs)
                
                # 2. Forward pass
                outputs = self.model(noisy_inputs)
                
                # 3. Calculate loss against clean inputs
                loss = self.criterion(outputs, clean_inputs)
                
                # 4. Backward pass and optimize
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item()

            # --- Validation ---
            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for (clean_inputs,) in val_loader:
                    clean_inputs = clean_inputs.to(self.device)
                    noisy_inputs = self._add_noise(clean_inputs) # Also add noise for validation
                    outputs = self.model(noisy_inputs)
                    loss = self.criterion(outputs, clean_inputs)
                    val_loss += loss.item()

            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            
            print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}')
        
        print("DAE training finished.")

    def save_encoder(self, filepath: Union[str, Path]):
        """Saves only the encoder part of the model."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.encoder.state_dict(), str(filepath))
        print(f"Encoder saved to {filepath}")


# Helper functions

def load_dae_config(config_path: Union[str, Path]) -> dict:
    """Helper function to load a YAML configuration file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

def load_encoder(config: dict, filepath: Union[str, Path]):
    """Loads a pre-trained encoder."""
    model = DenoisingAutoencoder(config)
    model.encoder.load_state_dict(torch.load(filepath, weights_only=True)) 
    print(f"Encoder loaded from {filepath}")
    return model.encoder