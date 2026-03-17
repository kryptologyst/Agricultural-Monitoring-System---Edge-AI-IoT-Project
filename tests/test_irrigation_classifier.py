"""
Unit tests for irrigation classifier module.
"""

import pytest
import torch
import numpy as np
from src.models.irrigation_classifier import IrrigationClassifier, IrrigationDataGenerator, IrrigationTrainer


class TestIrrigationClassifier:
    """Test cases for IrrigationClassifier."""
    
    def test_model_initialization(self):
        """Test model initialization with different configurations."""
        # Default configuration
        model = IrrigationClassifier()
        assert model is not None
        
        # Custom configuration
        model = IrrigationClassifier(input_dim=4, hidden_dims=(16, 8))
        assert model is not None
        
        # Test forward pass
        x = torch.randn(1, 4)
        output = model(x)
        assert output.shape == (1, 1)
        assert 0 <= output.item() <= 1  # Sigmoid output
    
    def test_model_forward_pass(self):
        """Test model forward pass with different input sizes."""
        model = IrrigationClassifier()
        
        # Single sample
        x = torch.randn(1, 4)
        output = model(x)
        assert output.shape == (1, 1)
        
        # Batch of samples
        x = torch.randn(10, 4)
        output = model(x)
        assert output.shape == (10, 1)
        
        # Check output range (sigmoid)
        assert torch.all(output >= 0) and torch.all(output <= 1)


class TestIrrigationDataGenerator:
    """Test cases for IrrigationDataGenerator."""
    
    def test_data_generation(self):
        """Test synthetic data generation."""
        generator = IrrigationDataGenerator(seed=42)
        X, y = generator.generate_sensor_data(n_samples=100)
        
        # Check data shapes
        assert X.shape == (100, 4)
        assert y.shape == (100,)
        
        # Check data ranges
        assert np.all(X[:, 0] >= 0) and np.all(X[:, 0] <= 100)  # soil moisture
        assert np.all(X[:, 1] >= 0) and np.all(X[:, 1] <= 50)    # temperature
        assert np.all(X[:, 2] >= 0) and np.all(X[:, 2] <= 100)   # humidity
        assert np.all(X[:, 3] >= 0) and np.all(X[:, 3] <= 2000)  # sunlight
        
        # Check labels are binary
        assert np.all(np.isin(y, [0, 1]))
    
    def test_deterministic_generation(self):
        """Test that data generation is deterministic with same seed."""
        generator1 = IrrigationDataGenerator(seed=42)
        generator2 = IrrigationDataGenerator(seed=42)
        
        X1, y1 = generator1.generate_sensor_data(n_samples=50)
        X2, y2 = generator2.generate_sensor_data(n_samples=50)
        
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)


class TestIrrigationTrainer:
    """Test cases for IrrigationTrainer."""
    
    def test_trainer_initialization(self):
        """Test trainer initialization."""
        model = IrrigationClassifier()
        trainer = IrrigationTrainer(model)
        
        assert trainer.model == model
        assert trainer.device is not None
    
    def test_data_preparation(self):
        """Test data preparation and normalization."""
        # Generate test data
        generator = IrrigationDataGenerator(seed=42)
        X, y = generator.generate_sensor_data(n_samples=100)
        
        model = IrrigationClassifier()
        trainer = IrrigationTrainer(model)
        
        train_loader, test_loader = trainer.prepare_data(X, y, test_size=0.2)
        
        # Check data loaders
        assert train_loader is not None
        assert test_loader is not None
        
        # Check batch sizes
        for batch_X, batch_y in train_loader:
            assert batch_X.shape[1] == 4  # 4 features
            assert batch_y.shape[1] == 1  # 1 output
            break
    
    def test_model_evaluation(self):
        """Test model evaluation."""
        # Generate test data
        generator = IrrigationDataGenerator(seed=42)
        X, y = generator.generate_sensor_data(n_samples=100)
        
        model = IrrigationClassifier()
        trainer = IrrigationTrainer(model)
        train_loader, test_loader = trainer.prepare_data(X, y, test_size=0.2)
        
        # Evaluate untrained model
        accuracy, metrics = trainer.evaluate(test_loader)
        
        assert 0 <= accuracy <= 1
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics


if __name__ == "__main__":
    pytest.main([__file__])
