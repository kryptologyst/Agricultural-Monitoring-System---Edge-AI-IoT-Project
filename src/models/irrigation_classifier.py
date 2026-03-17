"""
Agricultural Monitoring System - Smart Irrigation Classifier

This module implements a binary classifier for predicting irrigation needs based on
IoT sensor data (soil moisture, temperature, humidity, sunlight).

NOT FOR SAFETY-CRITICAL USE - Research and educational purposes only.
"""

import logging
from typing import Tuple, Optional, Dict, Any
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IrrigationClassifier(nn.Module):
    """
    Binary classifier for irrigation prediction based on sensor data.
    
    Features: soil_moisture, temperature, humidity, sunlight
    Output: binary prediction (0: no water needed, 1: water needed)
    """
    
    def __init__(self, input_dim: int = 4, hidden_dims: Tuple[int, ...] = (32, 16)):
        """
        Initialize the irrigation classifier model.
        
        Args:
            input_dim: Number of input features (default: 4 for sensor data)
            hidden_dims: Tuple of hidden layer dimensions
        """
        super().__init__()
        
        layers_list = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers_list.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim
        
        # Output layer for binary classification
        layers_list.append(nn.Linear(prev_dim, 1))
        layers_list.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers_list)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        return self.network(x)


class IrrigationDataGenerator:
    """
    Generates synthetic agricultural sensor data for training and testing.
    
    Simulates realistic sensor readings for soil moisture, temperature, humidity, and sunlight.
    """
    
    def __init__(self, seed: int = 42):
        """
        Initialize data generator with deterministic seeding.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        np.random.seed(seed)
        torch.manual_seed(seed)
        
    def generate_sensor_data(self, n_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic sensor data and irrigation labels.
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            Tuple of (features, labels) where features shape is (n_samples, 4)
            and labels shape is (n_samples,)
        """
        # Generate sensor readings with realistic distributions
        soil_moisture = np.random.normal(30, 10, n_samples)  # percentage (0-100)
        temperature = np.random.normal(28, 5, n_samples)     # Celsius
        humidity = np.random.normal(60, 10, n_samples)       # percentage (0-100)
        sunlight = np.random.normal(700, 150, n_samples)     # lux
        
        # Clip values to realistic ranges
        soil_moisture = np.clip(soil_moisture, 0, 100)
        temperature = np.clip(temperature, 0, 50)
        humidity = np.clip(humidity, 0, 100)
        sunlight = np.clip(sunlight, 0, 2000)
        
        # Create feature matrix
        features = np.stack([soil_moisture, temperature, humidity, sunlight], axis=1)
        
        # Generate labels based on irrigation logic:
        # Water needed if soil is dry (< 25%) AND (temperature is high (> 30°C) OR sunlight is strong (> 800 lux))
        labels = ((soil_moisture < 25) & ((temperature > 30) | (sunlight > 800))).astype(int)
        
        logger.info(f"Generated {n_samples} samples with {labels.sum()} irrigation events ({labels.mean():.2%})")
        
        return features, labels


class IrrigationTrainer:
    """
    Trainer class for the irrigation classifier with PyTorch.
    """
    
    def __init__(self, model: IrrigationClassifier, device: str = "auto"):
        """
        Initialize trainer.
        
        Args:
            model: IrrigationClassifier model instance
            device: Device to use for training ("auto", "cuda", "cpu")
        """
        self.model = model
        
        # Auto-detect device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        self.model.to(self.device)
        logger.info(f"Training on device: {self.device}")
        
        # Initialize optimizer and loss
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.BCELoss()
        
        # Data scaler for normalization
        self.scaler = StandardScaler()
        
    def prepare_data(self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2) -> Tuple[DataLoader, DataLoader]:
        """
        Prepare data for training with proper normalization and batching.
        
        Args:
            X: Feature matrix
            y: Labels
            test_size: Fraction of data to use for testing
            
        Returns:
            Tuple of (train_loader, test_loader)
        """
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Normalize features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train_scaled)
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
        X_test_tensor = torch.FloatTensor(X_test_scaled)
        y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1)
        
        # Create data loaders
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        return train_loader, test_loader
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            
        Returns:
            Average training loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(batch_X)
            loss = self.criterion(outputs, batch_y)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
        return total_loss / len(train_loader)
    
    def evaluate(self, test_loader: DataLoader) -> Tuple[float, Dict[str, Any]]:
        """
        Evaluate model on test data.
        
        Args:
            test_loader: Test data loader
            
        Returns:
            Tuple of (accuracy, metrics_dict)
        """
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                outputs = self.model(batch_X)
                predictions = (outputs > 0.5).float()
                
                all_predictions.extend(predictions.cpu().numpy().flatten())
                all_labels.extend(batch_y.cpu().numpy().flatten())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        
        metrics = {
            'accuracy': accuracy,
            'classification_report': classification_report(all_labels, all_predictions),
            'confusion_matrix': confusion_matrix(all_labels, all_predictions)
        }
        
        return accuracy, metrics
    
    def train(self, train_loader: DataLoader, test_loader: DataLoader, epochs: int = 50) -> Dict[str, Any]:
        """
        Train the model for specified number of epochs.
        
        Args:
            train_loader: Training data loader
            test_loader: Test data loader
            epochs: Number of training epochs
            
        Returns:
            Training history dictionary
        """
        history = {'train_loss': [], 'test_accuracy': []}
        
        logger.info(f"Starting training for {epochs} epochs...")
        
        for epoch in range(epochs):
            # Train
            train_loss = self.train_epoch(train_loader)
            
            # Evaluate
            test_accuracy, _ = self.evaluate(test_loader)
            
            history['train_loss'].append(train_loss)
            history['test_accuracy'].append(test_accuracy)
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs} - Loss: {train_loss:.4f}, Accuracy: {test_accuracy:.4f}")
        
        logger.info("Training completed!")
        return history
    
    def save_model(self, filepath: str) -> None:
        """
        Save the trained model and scaler.
        
        Args:
            filepath: Path to save the model
        """
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'scaler': self.scaler
        }, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Load a trained model and scaler.
        
        Args:
            filepath: Path to load the model from
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.scaler = checkpoint['scaler']
        logger.info(f"Model loaded from {filepath}")


def main():
    """Main function to demonstrate the irrigation classifier."""
    # Set deterministic behavior
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Generate data
    data_generator = IrrigationDataGenerator(seed=42)
    X, y = data_generator.generate_sensor_data(n_samples=1000)
    
    # Initialize model and trainer
    model = IrrigationClassifier()
    trainer = IrrigationTrainer(model)
    
    # Prepare data
    train_loader, test_loader = trainer.prepare_data(X, y)
    
    # Train model
    history = trainer.train(train_loader, test_loader, epochs=50)
    
    # Final evaluation
    accuracy, metrics = trainer.evaluate(test_loader)
    logger.info(f"Final Test Accuracy: {accuracy:.4f}")
    
    # Save model
    trainer.save_model("assets/irrigation_classifier.pth")
    
    # Demonstrate predictions
    logger.info("Sample predictions:")
    sample_data = X[:5]
    sample_labels = y[:5]
    
    # Normalize sample data
    sample_scaled = trainer.scaler.transform(sample_data)
    sample_tensor = torch.FloatTensor(sample_scaled).to(trainer.device)
    
    with torch.no_grad():
        predictions = trainer.model(sample_tensor)
        pred_labels = (predictions > 0.5).cpu().numpy().flatten()
    
    for i in range(5):
        logger.info(f"Sample {i+1}: Water Needed? {'Yes' if pred_labels[i] else 'No'} "
                   f"(Actual: {'Yes' if sample_labels[i] else 'No'})")


if __name__ == "__main__":
    main()
