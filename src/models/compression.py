"""
Model Compression and Optimization for Edge Deployment

This module provides quantization, pruning, and other compression techniques
to optimize the irrigation classifier for edge devices.
"""

import logging
from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
import torch.quantization as quant
from torch.quantization import QuantStub, DeQuantStub
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)


class QuantizedIrrigationClassifier(nn.Module):
    """
    Quantized version of the irrigation classifier for edge deployment.
    
    Supports both dynamic and static quantization for different deployment scenarios.
    """
    
    def __init__(self, original_model: nn.Module):
        """
        Initialize quantized model from original model.
        
        Args:
            original_model: Trained IrrigationClassifier model
        """
        super().__init__()
        
        # Copy the original network structure
        self.quant = QuantStub()
        self.dequant = DeQuantStub()
        
        # Extract the network layers
        layers = []
        for module in original_model.network:
            if isinstance(module, nn.Linear):
                layers.append(module)
            elif isinstance(module, nn.ReLU):
                layers.append(module)
            elif isinstance(module, nn.Dropout):
                # Skip dropout in quantized model
                continue
            elif isinstance(module, nn.Sigmoid):
                layers.append(module)
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with quantization."""
        x = self.quant(x)
        x = self.network(x)
        x = self.dequant(x)
        return x


class ModelCompressor:
    """
    Handles various model compression techniques for edge deployment.
    """
    
    def __init__(self, model: nn.Module, device: str = "cpu"):
        """
        Initialize compressor.
        
        Args:
            model: Trained model to compress
            device: Target device for compression
        """
        self.original_model = model
        self.device = torch.device(device)
        self.model = model.to(self.device)
        
    def dynamic_quantization(self) -> nn.Module:
        """
        Apply dynamic quantization to the model.
        
        Returns:
            Dynamically quantized model
        """
        logger.info("Applying dynamic quantization...")
        
        # Create quantized model
        quantized_model = QuantizedIrrigationClassifier(self.original_model)
        quantized_model.load_state_dict(self.original_model.state_dict())
        
        # Apply dynamic quantization
        quantized_model = torch.quantization.quantize_dynamic(
            quantized_model, 
            {nn.Linear}, 
            dtype=torch.qint8
        )
        
        logger.info("Dynamic quantization completed")
        return quantized_model
    
    def static_quantization(self, calibration_data: torch.Tensor) -> nn.Module:
        """
        Apply static quantization with calibration data.
        
        Args:
            calibration_data: Sample data for calibration
            
        Returns:
            Statically quantized model
        """
        logger.info("Applying static quantization...")
        
        # Create quantized model
        quantized_model = QuantizedIrrigationClassifier(self.original_model)
        quantized_model.load_state_dict(self.original_model.state_dict())
        quantized_model.eval()
        
        # Prepare for quantization
        quantized_model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
        torch.quantization.prepare(quantized_model, inplace=True)
        
        # Calibrate with sample data
        with torch.no_grad():
            for sample in calibration_data:
                quantized_model(sample.unsqueeze(0))
        
        # Convert to quantized model
        quantized_model = torch.quantization.convert(quantized_model, inplace=False)
        
        logger.info("Static quantization completed")
        return quantized_model
    
    def magnitude_pruning(self, sparsity: float = 0.1) -> nn.Module:
        """
        Apply magnitude-based pruning to the model.
        
        Args:
            sparsity: Fraction of weights to prune (0.0 to 1.0)
            
        Returns:
            Pruned model
        """
        logger.info(f"Applying magnitude pruning with {sparsity:.1%} sparsity...")
        
        # Create a copy of the model
        pruned_model = QuantizedIrrigationClassifier(self.original_model)
        pruned_model.load_state_dict(self.original_model.state_dict())
        
        # Apply pruning to linear layers
        for name, module in pruned_model.named_modules():
            if isinstance(module, nn.Linear):
                torch.nn.utils.prune.l1_unstructured(module, name='weight', amount=sparsity)
        
        logger.info("Magnitude pruning completed")
        return pruned_model
    
    def get_model_size(self, model: nn.Module) -> Dict[str, float]:
        """
        Calculate model size metrics.
        
        Args:
            model: Model to analyze
            
        Returns:
            Dictionary with size metrics
        """
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Estimate model size in MB (assuming float32)
        model_size_mb = total_params * 4 / (1024 * 1024)
        
        # Count zero parameters (for pruned models)
        zero_params = sum((p == 0).sum().item() for p in model.parameters())
        
        metrics = {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'zero_parameters': zero_params,
            'model_size_mb': model_size_mb,
            'sparsity_ratio': zero_params / total_params if total_params > 0 else 0.0
        }
        
        return metrics
    
    def benchmark_inference(self, model: nn.Module, test_data: torch.Tensor, 
                          num_runs: int = 100) -> Dict[str, float]:
        """
        Benchmark inference performance.
        
        Args:
            model: Model to benchmark
            test_data: Test data for inference
            num_runs: Number of inference runs for timing
            
        Returns:
            Dictionary with performance metrics
        """
        model.eval()
        
        # Warmup runs
        with torch.no_grad():
            for _ in range(10):
                _ = model(test_data[:1])
        
        # Timing runs
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                end_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                
                if torch.cuda.is_available():
                    start_time.record()
                    _ = model(test_data[:1])
                    end_time.record()
                    torch.cuda.synchronize()
                    times.append(start_time.elapsed_time(end_time) / 1000.0)  # Convert to seconds
                else:
                    import time
                    start = time.time()
                    _ = model(test_data[:1])
                    end = time.time()
                    times.append(end - start)
        
        # Calculate statistics
        times = np.array(times)
        
        metrics = {
            'mean_inference_time_ms': np.mean(times) * 1000,
            'std_inference_time_ms': np.std(times) * 1000,
            'p50_inference_time_ms': np.percentile(times, 50) * 1000,
            'p95_inference_time_ms': np.percentile(times, 95) * 1000,
            'throughput_fps': 1.0 / np.mean(times)
        }
        
        return metrics
    
    def export_to_onnx(self, model: nn.Module, filepath: str, 
                      input_shape: Tuple[int, ...] = (1, 4)) -> None:
        """
        Export model to ONNX format for cross-platform deployment.
        
        Args:
            model: Model to export
            filepath: Output file path
            input_shape: Input tensor shape
        """
        logger.info(f"Exporting model to ONNX: {filepath}")
        
        model.eval()
        dummy_input = torch.randn(input_shape)
        
        torch.onnx.export(
            model,
            dummy_input,
            filepath,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=['sensor_data'],
            output_names=['irrigation_prediction'],
            dynamic_axes={
                'sensor_data': {0: 'batch_size'},
                'irrigation_prediction': {0: 'batch_size'}
            }
        )
        
        logger.info("ONNX export completed")
    
    def export_to_tflite(self, model: nn.Module, filepath: str) -> None:
        """
        Export model to TensorFlow Lite format for mobile/edge deployment.
        
        Note: This requires conversion through ONNX first.
        
        Args:
            model: Model to export
            filepath: Output file path
        """
        logger.info("TensorFlow Lite export requires ONNX intermediate format")
        logger.info("Please use ONNX export first, then convert using onnx-tf and tf-lite tools")
        
        # This would require additional dependencies and conversion pipeline
        # For now, we'll just log the requirement
        pass


def compress_model_pipeline(original_model: nn.Module, calibration_data: torch.Tensor,
                          output_dir: str = "assets") -> Dict[str, Any]:
    """
    Complete compression pipeline for edge deployment.
    
    Args:
        original_model: Trained model to compress
        calibration_data: Data for quantization calibration
        output_dir: Directory to save compressed models
        
    Returns:
        Dictionary with compression results and metrics
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    compressor = ModelCompressor(original_model)
    results = {}
    
    # Original model metrics
    original_metrics = compressor.get_model_size(original_model)
    original_perf = compressor.benchmark_inference(original_model, calibration_data[:10])
    
    results['original'] = {
        'model': original_model,
        'size_metrics': original_metrics,
        'performance': original_perf
    }
    
    # Dynamic quantization
    try:
        dyn_quant_model = compressor.dynamic_quantization()
        dyn_quant_metrics = compressor.get_model_size(dyn_quant_model)
        dyn_quant_perf = compressor.benchmark_inference(dyn_quant_model, calibration_data[:10])
        
        results['dynamic_quantized'] = {
            'model': dyn_quant_model,
            'size_metrics': dyn_quant_metrics,
            'performance': dyn_quant_perf
        }
        
        # Save dynamic quantized model
        torch.save(dyn_quant_model.state_dict(), output_path / "irrigation_dyn_quant.pth")
        
    except Exception as e:
        logger.error(f"Dynamic quantization failed: {e}")
    
    # Static quantization
    try:
        static_quant_model = compressor.static_quantization(calibration_data[:100])
        static_quant_metrics = compressor.get_model_size(static_quant_model)
        static_quant_perf = compressor.benchmark_inference(static_quant_model, calibration_data[:10])
        
        results['static_quantized'] = {
            'model': static_quant_model,
            'size_metrics': static_quant_metrics,
            'performance': static_quant_perf
        }
        
        # Save static quantized model
        torch.save(static_quant_model.state_dict(), output_path / "irrigation_static_quant.pth")
        
    except Exception as e:
        logger.error(f"Static quantization failed: {e}")
    
    # Magnitude pruning
    try:
        pruned_model = compressor.magnitude_pruning(sparsity=0.2)
        pruned_metrics = compressor.get_model_size(pruned_model)
        pruned_perf = compressor.benchmark_inference(pruned_model, calibration_data[:10])
        
        results['pruned'] = {
            'model': pruned_model,
            'size_metrics': pruned_metrics,
            'performance': pruned_perf
        }
        
        # Save pruned model
        torch.save(pruned_model.state_dict(), output_path / "irrigation_pruned.pth")
        
    except Exception as e:
        logger.error(f"Pruning failed: {e}")
    
    # Export to ONNX
    try:
        onnx_path = output_path / "irrigation_classifier.onnx"
        compressor.export_to_onnx(original_model, str(onnx_path))
        results['onnx_export'] = {'path': str(onnx_path), 'status': 'success'}
        
    except Exception as e:
        logger.error(f"ONNX export failed: {e}")
        results['onnx_export'] = {'status': 'failed', 'error': str(e)}
    
    return results


if __name__ == "__main__":
    # Example usage
    from irrigation_classifier import IrrigationClassifier, IrrigationDataGenerator
    
    # Generate sample data
    data_gen = IrrigationDataGenerator()
    X, y = data_gen.generate_sensor_data(1000)
    
    # Create and train a simple model
    model = IrrigationClassifier()
    # Note: In practice, you would train the model first
    
    # Convert to tensor for compression
    X_tensor = torch.FloatTensor(X[:100])
    
    # Run compression pipeline
    results = compress_model_pipeline(model, X_tensor)
    
    # Print results
    for name, result in results.items():
        if 'size_metrics' in result:
            print(f"\n{name.upper()}:")
            print(f"  Model Size: {result['size_metrics']['model_size_mb']:.2f} MB")
            print(f"  Parameters: {result['size_metrics']['total_parameters']:,}")
            print(f"  Inference Time: {result['performance']['mean_inference_time_ms']:.2f} ms")
            print(f"  Throughput: {result['performance']['throughput_fps']:.1f} FPS")
