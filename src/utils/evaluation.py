"""
Evaluation and Metrics Module for Agricultural Monitoring System

This module provides comprehensive evaluation metrics for both model accuracy
and edge performance characteristics.
"""

import logging
import time
import json
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from pathlib import Path
import psutil
import threading

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation for irrigation prediction.
    """
    
    def __init__(self, model: torch.nn.Module, device: str = "cpu"):
        """
        Initialize evaluator.
        
        Args:
            model: Trained model to evaluate
            device: Device for evaluation
        """
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
        
    def evaluate_accuracy(self, X_test: np.ndarray, y_test: np.ndarray,
                         scaler: Optional[Any] = None) -> Dict[str, Any]:
        """
        Evaluate model accuracy metrics.
        
        Args:
            X_test: Test features
            y_test: Test labels
            scaler: Feature scaler (if used during training)
            
        Returns:
            Dictionary with accuracy metrics
        """
        # Prepare data
        if scaler:
            X_test_scaled = scaler.transform(X_test)
        else:
            X_test_scaled = X_test
            
        X_test_tensor = torch.FloatTensor(X_test_scaled).to(self.device)
        
        # Get predictions
        with torch.no_grad():
            predictions_proba = self.model(X_test_tensor).cpu().numpy().flatten()
            predictions = (predictions_proba > 0.5).astype(int)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        f1 = f1_score(y_test, predictions, zero_division=0)
        
        # ROC AUC
        try:
            roc_auc = roc_auc_score(y_test, predictions_proba)
        except ValueError:
            roc_auc = 0.0
        
        # Confusion matrix
        cm = confusion_matrix(y_test, predictions)
        
        # Classification report
        class_report = classification_report(y_test, predictions, output_dict=True)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm.tolist(),
            'classification_report': class_report,
            'predictions': predictions.tolist(),
            'probabilities': predictions_proba.tolist(),
            'true_labels': y_test.tolist()
        }
        
        return metrics
    
    def plot_confusion_matrix(self, cm: np.ndarray, save_path: Optional[str] = None) -> None:
        """
        Plot confusion matrix.
        
        Args:
            cm: Confusion matrix
            save_path: Path to save plot
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['No Water', 'Water Needed'],
                   yticklabels=['No Water', 'Water Needed'])
        plt.title('Confusion Matrix - Irrigation Prediction')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curve(self, y_true: np.ndarray, y_proba: np.ndarray,
                      save_path: Optional[str] = None) -> None:
        """
        Plot ROC curve.
        
        Args:
            y_true: True labels
            y_proba: Prediction probabilities
            save_path: Path to save plot
        """
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = roc_auc_score(y_true, y_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


class EdgePerformanceProfiler:
    """
    Profiles edge performance characteristics of models.
    """
    
    def __init__(self, device: str = "cpu"):
        """
        Initialize profiler.
        
        Args:
            device: Target device for profiling
        """
        self.device = torch.device(device)
        self.results = {}
        
    def profile_model(self, model: torch.nn.Module, input_shape: Tuple[int, ...],
                     num_runs: int = 100, warmup_runs: int = 10) -> Dict[str, Any]:
        """
        Profile model performance on edge device.
        
        Args:
            model: Model to profile
            input_shape: Input tensor shape
            num_runs: Number of inference runs
            warmup_runs: Number of warmup runs
            
        Returns:
            Performance metrics dictionary
        """
        model.to(self.device)
        model.eval()
        
        # Create dummy input
        dummy_input = torch.randn(input_shape).to(self.device)
        
        # Warmup runs
        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = model(dummy_input)
        
        # Synchronize if using CUDA
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        
        # Timing runs
        times = []
        memory_usage = []
        
        for i in range(num_runs):
            # Memory before
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
                mem_before = torch.cuda.memory_allocated(self.device)
            else:
                mem_before = psutil.Process().memory_info().rss / 1024 / 1024  # MB
            
            # Time inference
            start_time = time.perf_counter()
            
            with torch.no_grad():
                output = model(dummy_input)
            
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            
            end_time = time.perf_counter()
            
            # Memory after
            if self.device.type == 'cuda':
                mem_after = torch.cuda.memory_allocated(self.device)
                memory_usage.append((mem_after - mem_before) / 1024 / 1024)  # MB
            else:
                mem_after = psutil.Process().memory_info().rss / 1024 / 1024  # MB
                memory_usage.append(mem_after - mem_before)
            
            times.append(end_time - start_time)
        
        # Calculate statistics
        times = np.array(times)
        memory_usage = np.array(memory_usage)
        
        metrics = {
            'inference_time': {
                'mean_ms': np.mean(times) * 1000,
                'std_ms': np.std(times) * 1000,
                'min_ms': np.min(times) * 1000,
                'max_ms': np.max(times) * 1000,
                'p50_ms': np.percentile(times, 50) * 1000,
                'p95_ms': np.percentile(times, 95) * 1000,
                'p99_ms': np.percentile(times, 99) * 1000
            },
            'throughput': {
                'fps': 1.0 / np.mean(times),
                'samples_per_second': 1.0 / np.mean(times)
            },
            'memory_usage': {
                'mean_mb': np.mean(memory_usage),
                'std_mb': np.std(memory_usage),
                'max_mb': np.max(memory_usage)
            },
            'device': str(self.device),
            'input_shape': input_shape,
            'num_runs': num_runs
        }
        
        return metrics
    
    def compare_models(self, models: Dict[str, torch.nn.Module], 
                      input_shape: Tuple[int, ...]) -> Dict[str, Any]:
        """
        Compare performance of multiple models.
        
        Args:
            models: Dictionary of model name -> model
            input_shape: Input tensor shape
            
        Returns:
            Comparison results
        """
        results = {}
        
        for name, model in models.items():
            logger.info(f"Profiling model: {name}")
            results[name] = self.profile_model(model, input_shape)
        
        return results


class EnergyProfiler:
    """
    Profiles energy consumption for edge devices.
    
    Note: This is a simplified implementation. Real energy profiling
    requires specialized hardware and tools.
    """
    
    def __init__(self):
        """Initialize energy profiler."""
        self.baseline_power = 0.0
        self.measurements = []
        
    def estimate_energy_consumption(self, inference_time_ms: float,
                                 model_size_mb: float,
                                 device_type: str = "raspberry_pi") -> Dict[str, float]:
        """
        Estimate energy consumption based on model characteristics.
        
        Args:
            inference_time_ms: Inference time in milliseconds
            model_size_mb: Model size in MB
            device_type: Target device type
            
        Returns:
            Energy consumption estimates
        """
        # Device-specific power consumption estimates (Watts)
        device_power = {
            "raspberry_pi": 2.5,
            "jetson_nano": 5.0,
            "jetson_xavier": 20.0,
            "mobile_cpu": 1.0,
            "mobile_gpu": 3.0
        }
        
        base_power = device_power.get(device_type, 2.5)
        
        # Estimate additional power for inference
        # This is a simplified model - real measurements would be more accurate
        inference_power_factor = 1.2  # 20% increase during inference
        memory_power_factor = 1 + (model_size_mb / 100) * 0.1  # Memory scaling
        
        total_power = base_power * inference_power_factor * memory_power_factor
        
        # Calculate energy consumption
        inference_time_s = inference_time_ms / 1000.0
        energy_joules = total_power * inference_time_s
        energy_mwh = energy_joules * 1000 / 3600  # Convert to mWh
        
        return {
            'base_power_w': base_power,
            'inference_power_w': total_power,
            'energy_joules': energy_joules,
            'energy_mwh': energy_mwh,
            'inference_time_ms': inference_time_ms,
            'model_size_mb': model_size_mb,
            'device_type': device_type
        }


class EvaluationReport:
    """
    Generates comprehensive evaluation reports.
    """
    
    def __init__(self, output_dir: str = "assets"):
        """
        Initialize report generator.
        
        Args:
            output_dir: Directory to save reports and plots
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def generate_model_report(self, model_name: str, accuracy_metrics: Dict[str, Any],
                           performance_metrics: Dict[str, Any],
                           energy_metrics: Dict[str, Any]) -> str:
        """
        Generate comprehensive model evaluation report.
        
        Args:
            model_name: Name of the model
            accuracy_metrics: Accuracy evaluation results
            performance_metrics: Performance profiling results
            energy_metrics: Energy consumption estimates
            
        Returns:
            Path to generated report
        """
        report_path = self.output_dir / f"{model_name}_evaluation_report.json"
        
        report = {
            'model_name': model_name,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'accuracy_metrics': accuracy_metrics,
            'performance_metrics': performance_metrics,
            'energy_metrics': energy_metrics,
            'summary': self._generate_summary(accuracy_metrics, performance_metrics, energy_metrics)
        }
        
        # Save report
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Evaluation report saved to {report_path}")
        return str(report_path)
    
    def _generate_summary(self, accuracy_metrics: Dict[str, Any],
                         performance_metrics: Dict[str, Any],
                         energy_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate summary statistics.
        
        Args:
            accuracy_metrics: Accuracy results
            performance_metrics: Performance results
            energy_metrics: Energy results
            
        Returns:
            Summary dictionary
        """
        return {
            'accuracy': accuracy_metrics.get('accuracy', 0.0),
            'f1_score': accuracy_metrics.get('f1_score', 0.0),
            'inference_time_ms': performance_metrics.get('inference_time', {}).get('mean_ms', 0.0),
            'throughput_fps': performance_metrics.get('throughput', {}).get('fps', 0.0),
            'memory_usage_mb': performance_metrics.get('memory_usage', {}).get('mean_mb', 0.0),
            'energy_mwh': energy_metrics.get('energy_mwh', 0.0),
            'edge_readiness_score': self._calculate_edge_readiness_score(
                accuracy_metrics, performance_metrics, energy_metrics
            )
        }
    
    def _calculate_edge_readiness_score(self, accuracy_metrics: Dict[str, Any],
                                      performance_metrics: Dict[str, Any],
                                      energy_metrics: Dict[str, Any]) -> float:
        """
        Calculate edge readiness score (0-100).
        
        Args:
            accuracy_metrics: Accuracy results
            performance_metrics: Performance results
            energy_metrics: Energy results
            
        Returns:
            Edge readiness score
        """
        # Weighted scoring based on edge requirements
        accuracy_score = accuracy_metrics.get('accuracy', 0.0) * 100
        speed_score = min(100, max(0, 100 - performance_metrics.get('inference_time', {}).get('mean_ms', 1000)))
        memory_score = min(100, max(0, 100 - performance_metrics.get('memory_usage', {}).get('mean_mb', 100)))
        energy_score = min(100, max(0, 100 - energy_metrics.get('energy_mwh', 10)))
        
        # Weighted average
        weights = {'accuracy': 0.4, 'speed': 0.3, 'memory': 0.2, 'energy': 0.1}
        total_score = (
            accuracy_score * weights['accuracy'] +
            speed_score * weights['speed'] +
            memory_score * weights['memory'] +
            energy_score * weights['energy']
        )
        
        return round(total_score, 1)
    
    def create_leaderboard(self, reports: List[Dict[str, Any]]) -> str:
        """
        Create model comparison leaderboard.
        
        Args:
            reports: List of model evaluation reports
            
        Returns:
            Path to leaderboard file
        """
        leaderboard_path = self.output_dir / "model_leaderboard.json"
        
        # Sort by edge readiness score
        sorted_reports = sorted(reports, key=lambda x: x['summary']['edge_readiness_score'], reverse=True)
        
        leaderboard = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'models': sorted_reports,
            'rankings': {
                'by_accuracy': sorted(reports, key=lambda x: x['summary']['accuracy'], reverse=True),
                'by_speed': sorted(reports, key=lambda x: x['summary']['inference_time_ms']),
                'by_efficiency': sorted(reports, key=lambda x: x['summary']['energy_mwh'])
            }
        }
        
        with open(leaderboard_path, 'w') as f:
            json.dump(leaderboard, f, indent=2)
        
        logger.info(f"Leaderboard saved to {leaderboard_path}")
        return str(leaderboard_path)


def run_comprehensive_evaluation(models: Dict[str, torch.nn.Module],
                                X_test: np.ndarray, y_test: np.ndarray,
                                scalers: Optional[Dict[str, Any]] = None,
                                output_dir: str = "assets") -> Dict[str, Any]:
    """
    Run comprehensive evaluation on multiple models.
    
    Args:
        models: Dictionary of model name -> model
        X_test: Test features
        y_test: Test labels
        scalers: Optional scalers for each model
        output_dir: Output directory for results
        
    Returns:
        Evaluation results
    """
    logger.info("Starting comprehensive model evaluation")
    
    # Initialize evaluators
    accuracy_evaluator = ModelEvaluator(list(models.values())[0])
    performance_profiler = EdgePerformanceProfiler()
    energy_profiler = EnergyProfiler()
    report_generator = EvaluationReport(output_dir)
    
    results = {}
    reports = []
    
    for model_name, model in models.items():
        logger.info(f"Evaluating model: {model_name}")
        
        # Accuracy evaluation
        scaler = scalers.get(model_name) if scalers else None
        accuracy_metrics = accuracy_evaluator.evaluate_accuracy(X_test, y_test, scaler)
        
        # Performance profiling
        input_shape = (1, X_test.shape[1])
        performance_metrics = performance_profiler.profile_model(model, input_shape)
        
        # Energy estimation
        inference_time = performance_metrics['inference_time']['mean_ms']
        model_size = sum(p.numel() for p in model.parameters()) * 4 / (1024 * 1024)  # MB
        energy_metrics = energy_profiler.estimate_energy_consumption(inference_time, model_size)
        
        # Generate report
        report_path = report_generator.generate_model_report(
            model_name, accuracy_metrics, performance_metrics, energy_metrics
        )
        
        # Store results
        results[model_name] = {
            'accuracy': accuracy_metrics,
            'performance': performance_metrics,
            'energy': energy_metrics,
            'report_path': report_path
        }
        
        reports.append({
            'model_name': model_name,
            'summary': report_generator._generate_summary(
                accuracy_metrics, performance_metrics, energy_metrics
            )
        })
    
    # Create leaderboard
    leaderboard_path = report_generator.create_leaderboard(reports)
    
    logger.info("Comprehensive evaluation completed")
    return {
        'results': results,
        'leaderboard_path': leaderboard_path,
        'summary': {
            'total_models': len(models),
            'best_model': max(reports, key=lambda x: x['summary']['edge_readiness_score'])['model_name'],
            'average_accuracy': np.mean([r['summary']['accuracy'] for r in reports]),
            'average_inference_time': np.mean([r['summary']['inference_time_ms'] for r in reports])
        }
    }


if __name__ == "__main__":
    # Example usage
    from irrigation_classifier import IrrigationClassifier, IrrigationDataGenerator
    
    # Generate test data
    data_gen = IrrigationDataGenerator()
    X, y = data_gen.generate_sensor_data(200)
    X_test, y_test = X[:100], y[:100]
    
    # Create test models
    models = {
        'original': IrrigationClassifier(),
        'small': IrrigationClassifier(hidden_dims=(16, 8)),
        'large': IrrigationClassifier(hidden_dims=(64, 32, 16))
    }
    
    # Run evaluation
    results = run_comprehensive_evaluation(models, X_test, y_test)
    
    print("Evaluation Results:")
    for model_name, result in results['results'].items():
        summary = result['accuracy']
        print(f"{model_name}: Accuracy={summary['accuracy']:.3f}, "
              f"F1={summary['f1_score']:.3f}")
