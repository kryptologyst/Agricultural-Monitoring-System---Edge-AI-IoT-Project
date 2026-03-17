# Agricultural Monitoring System - Edge AI & IoT Project

## Overview

This project implements a smart agricultural monitoring system that uses IoT sensors and edge AI to predict irrigation needs. The system monitors soil moisture, temperature, humidity, and sunlight to make intelligent irrigation decisions.

**⚠️ IMPORTANT DISCLAIMER: This system is for research and educational purposes only. NOT FOR SAFETY-CRITICAL USE.**

## Features

- **Smart Irrigation Prediction**: Binary classifier for water needed vs. no water needed
- **IoT Sensor Simulation**: Realistic sensor data generation with environmental patterns
- **Edge AI Optimization**: Model compression, quantization, and pruning for edge deployment
- **Real-time Monitoring**: MQTT-based communication and live dashboard
- **Performance Evaluation**: Comprehensive metrics for accuracy and edge performance
- **Interactive Demo**: Streamlit application simulating edge constraints

## Project Structure

```
├── src/
│   ├── models/           # ML models and training
│   ├── export/           # Model export utilities
│   ├── runtimes/         # Edge runtime implementations
│   ├── pipelines/        # Data processing pipelines
│   ├── comms/           # IoT communication modules
│   └── utils/           # Evaluation and utility functions
├── data/                # Data storage
├── configs/             # Configuration files
├── scripts/             # Training and deployment scripts
├── tests/               # Unit tests
├── assets/              # Model artifacts and reports
└── demo/                # Streamlit demo application
```

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Agricultural-Monitoring-System---Edge-AI-IoT-Project.git
cd Agricultural-Monitoring-System---Edge-AI-IoT-Project

# Install dependencies
pip install -r requirements.txt

# Install pre-commit hooks (optional)
pre-commit install
```

### 2. Train the Model

```bash
# Train the irrigation classifier
python src/models/irrigation_classifier.py

# Run model compression pipeline
python src/models/compression.py
```

### 3. Run the Demo

```bash
# Start the Streamlit demo
streamlit run demo/app.py
```

### 4. IoT Simulation

```bash
# Run IoT monitoring simulation
python src/comms/iot_monitor.py
```

## Model Architecture

The system uses a simple but effective neural network for irrigation prediction:

- **Input**: 4 sensor readings (soil moisture, temperature, humidity, sunlight)
- **Architecture**: 2-layer fully connected network with ReLU activation
- **Output**: Binary prediction (water needed: 1, no water needed: 0)
- **Training**: Binary cross-entropy loss with Adam optimizer

## Edge Optimization

The system includes several optimization techniques for edge deployment:

### Model Compression
- **Quantization**: Dynamic and static quantization (FP32 → INT8)
- **Pruning**: Magnitude-based pruning for model size reduction
- **Export Formats**: ONNX, TensorFlow Lite, CoreML support

### Performance Targets
- **Inference Time**: < 10ms on Raspberry Pi 4
- **Model Size**: < 1MB compressed
- **Memory Usage**: < 50MB RAM
- **Power Consumption**: < 3W on edge devices

## IoT Integration

### Sensor Simulation
- **Soil Moisture**: 0-100% with evaporation patterns
- **Temperature**: Daily cycle with seasonal variation
- **Humidity**: Inverse relationship with temperature
- **Sunlight**: Solar radiation simulation with day/night cycle

### Communication Protocol
- **MQTT**: Real-time sensor data publishing
- **Topics**: `agriculture/{device_id}/sensors`
- **Commands**: `agriculture/{device_id}/commands`
- **Events**: `agriculture/{device_id}/events`

## Evaluation Metrics

### Model Quality
- **Accuracy**: Classification accuracy
- **Precision/Recall**: Irrigation prediction performance
- **F1-Score**: Balanced performance metric
- **ROC-AUC**: Area under ROC curve

### Edge Performance
- **Inference Time**: Latency measurements (p50, p95, p99)
- **Throughput**: Samples per second
- **Memory Usage**: Peak RAM consumption
- **Energy Consumption**: Estimated power usage

### Edge Readiness Score
Weighted combination of:
- Accuracy (40%)
- Speed (30%)
- Memory efficiency (20%)
- Power consumption (10%)

## Device Support

### Tested Platforms
- **Raspberry Pi 4**: Primary edge target
- **Jetson Nano**: GPU-accelerated inference
- **Mobile Devices**: Android/iOS deployment
- **Desktop**: Development and testing

### Deployment Options
- **ONNX Runtime**: Cross-platform inference
- **TensorFlow Lite**: Mobile and embedded devices
- **CoreML**: Apple devices
- **OpenVINO**: Intel hardware optimization

## Configuration

### Device Configuration
```yaml
device:
  type: "raspberry_pi"
  cpu_cores: 4
  ram_gb: 4
  power_w: 2.5

model:
  type: "quantized"
  size_mb: 0.15
  accuracy: 0.93
```

### IoT Configuration
```yaml
mqtt:
  broker: "localhost"
  port: 1883
  qos: 1

sensors:
  update_interval: 30
  device_id: "sensor_001"
  location: "field_north"
```

## API Reference

### IrrigationClassifier
```python
from src.models.irrigation_classifier import IrrigationClassifier

model = IrrigationClassifier(input_dim=4, hidden_dims=(32, 16))
```

### ModelCompressor
```python
from src.models.compression import ModelCompressor

compressor = ModelCompressor(model)
quantized_model = compressor.dynamic_quantization()
```

### AgriculturalMonitor
```python
from src.comms.iot_monitor import AgriculturalMonitor

monitor = AgriculturalMonitor(device_id="sensor_001")
await monitor.run_monitoring_loop()
```

## Testing

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest --cov=src tests/

# Run specific test
pytest tests/test_irrigation_classifier.py
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Run the test suite
6. Submit a pull request

## Limitations

- **Synthetic Data**: Uses simulated sensor data for demonstration
- **Simple Model**: Basic neural network architecture
- **Limited Sensors**: Only 4 sensor types implemented
- **No Real Hardware**: No actual sensor integration
- **Research Only**: Not validated for production use

## Future Enhancements

- **Real Sensor Integration**: Support for actual IoT sensors
- **Advanced Models**: CNN, LSTM, or transformer architectures
- **Multi-field Support**: Multiple agricultural zones
- **Weather Integration**: External weather data sources
- **Mobile App**: Native mobile application
- **Cloud Integration**: Cloud-based analytics and storage

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Edge AI and IoT research community
- Agricultural technology innovations
- Open source ML frameworks (PyTorch, TensorFlow)
- IoT communication protocols (MQTT)

## Support

For questions and support:
- Create an issue in the repository
- Check the documentation
- Review the demo application

---

**Remember: This system is for research and educational purposes only. NOT FOR SAFETY-CRITICAL USE.**
# Agricultural-Monitoring-System---Edge-AI-IoT-Project
