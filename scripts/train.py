#!/usr/bin/env python3
"""
Training script for Agricultural Monitoring System

This script trains the irrigation classifier and runs the complete pipeline
including data generation, training, compression, and evaluation.
"""

import logging
import argparse
import yaml
from pathlib import Path
import torch
import numpy as np

from src.models.irrigation_classifier import IrrigationClassifier, IrrigationTrainer, IrrigationDataGenerator
from src.models.compression import compress_model_pipeline
from src.utils.evaluation import run_comprehensive_evaluation

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description='Train Agricultural Monitoring System')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--output-dir', type=str, default='assets',
                       help='Output directory for models and results')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device for training (auto, cpu, cuda)')
    parser.add_argument('--skip-compression', action='store_true',
                       help='Skip model compression step')
    parser.add_argument('--skip-evaluation', action='store_true',
                       help='Skip evaluation step')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    logger.info(f"Loaded configuration from {args.config}")
    
    # Set random seeds for reproducibility
    torch.manual_seed(config['data']['random_seed'])
    np.random.seed(config['data']['random_seed'])
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    logger.info("Starting Agricultural Monitoring System training pipeline")
    
    # Step 1: Generate synthetic data
    logger.info("Step 1: Generating synthetic sensor data")
    data_generator = IrrigationDataGenerator(seed=config['data']['random_seed'])
    X, y = data_generator.generate_sensor_data(n_samples=config['data']['n_samples'])
    
    logger.info(f"Generated {len(X)} samples with {y.sum()} irrigation events ({y.mean():.2%})")
    
    # Step 2: Train model
    logger.info("Step 2: Training irrigation classifier")
    model = IrrigationClassifier(
        input_dim=config['model']['input_dim'],
        hidden_dims=tuple(config['model']['hidden_dims'])
    )
    
    trainer = IrrigationTrainer(model, device=args.device)
    train_loader, test_loader = trainer.prepare_data(X, y, test_size=config['data']['test_size'])
    
    # Train the model
    history = trainer.train(
        train_loader, 
        test_loader, 
        epochs=config['model']['epochs']
    )
    
    # Final evaluation
    accuracy, metrics = trainer.evaluate(test_loader)
    logger.info(f"Final test accuracy: {accuracy:.4f}")
    
    # Save trained model
    model_path = output_dir / "irrigation_classifier.pth"
    trainer.save_model(str(model_path))
    logger.info(f"Model saved to {model_path}")
    
    # Step 3: Model compression (if not skipped)
    if not args.skip_compression:
        logger.info("Step 3: Running model compression pipeline")
        
        # Prepare calibration data
        X_calibration = torch.FloatTensor(X[:100])
        
        # Run compression pipeline
        compression_results = compress_model_pipeline(
            model, 
            X_calibration, 
            output_dir=str(output_dir)
        )
        
        logger.info("Model compression completed")
        
        # Print compression results
        for name, result in compression_results.items():
            if 'size_metrics' in result:
                logger.info(f"{name}: Size={result['size_metrics']['model_size_mb']:.2f}MB, "
                          f"Time={result['performance']['mean_inference_time_ms']:.2f}ms")
    
    # Step 4: Comprehensive evaluation (if not skipped)
    if not args.skip_evaluation:
        logger.info("Step 4: Running comprehensive evaluation")
        
        # Prepare test data
        X_test = X[int(len(X) * (1 - config['data']['test_size'])):]
        y_test = y[int(len(y) * (1 - config['data']['test_size'])):]
        
        # Create models for evaluation
        models_to_evaluate = {
            'original': model,
            'small': IrrigationClassifier(hidden_dims=(16, 8)),
            'large': IrrigationClassifier(hidden_dims=(64, 32, 16))
        }
        
        # Run evaluation
        evaluation_results = run_comprehensive_evaluation(
            models_to_evaluate,
            X_test,
            y_test,
            output_dir=str(output_dir)
        )
        
        logger.info("Comprehensive evaluation completed")
        logger.info(f"Best model: {evaluation_results['summary']['best_model']}")
        logger.info(f"Average accuracy: {evaluation_results['summary']['average_accuracy']:.3f}")
    
    logger.info("Training pipeline completed successfully!")
    
    # Print summary
    print("\n" + "="*60)
    print("TRAINING PIPELINE SUMMARY")
    print("="*60)
    print(f"Final Accuracy: {accuracy:.4f}")
    print(f"Model Size: {sum(p.numel() for p in model.parameters()) * 4 / (1024*1024):.2f} MB")
    print(f"Output Directory: {output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()
