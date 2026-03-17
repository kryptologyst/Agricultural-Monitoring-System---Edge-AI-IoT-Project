"""
Streamlit Demo Application for Agricultural Monitoring System

This demo simulates edge constraints and provides real-time monitoring
capabilities for the agricultural irrigation system.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import json
from datetime import datetime, timedelta
from typing import Dict, Any, List
import torch
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Agricultural Monitoring System",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E8B57;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f8f0;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2E8B57;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="warning-box">
    <h4>⚠️ IMPORTANT DISCLAIMER</h4>
    <p><strong>This system is for research and educational purposes only.</strong></p>
    <p>NOT FOR SAFETY-CRITICAL USE - This agricultural monitoring system is designed for demonstration and learning purposes. 
    Do not use for actual irrigation control without proper validation and safety measures.</p>
</div>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">🌱 Agricultural Monitoring System</h1>', unsafe_allow_html=True)
st.markdown("### Smart Irrigation Prediction with Edge AI")

# Sidebar configuration
st.sidebar.title("Configuration")
st.sidebar.markdown("---")

# Device simulation settings
st.sidebar.subheader("Device Simulation")
device_type = st.sidebar.selectbox(
    "Target Device",
    ["Raspberry Pi 4", "Jetson Nano", "Mobile CPU", "Desktop CPU"],
    help="Simulate different edge device constraints"
)

# Model settings
st.sidebar.subheader("Model Settings")
model_type = st.sidebar.selectbox(
    "Model Type",
    ["Original (FP32)", "Quantized (INT8)", "Pruned", "Compressed"],
    help="Choose model compression level"
)

# Monitoring settings
st.sidebar.subheader("Monitoring Settings")
update_interval = st.sidebar.slider(
    "Update Interval (seconds)",
    min_value=1,
    max_value=60,
    value=5,
    help="How often to update sensor readings"
)

enable_predictions = st.sidebar.checkbox(
    "Enable AI Predictions",
    value=True,
    help="Show irrigation predictions"
)

# Initialize session state
if 'sensor_data' not in st.session_state:
    st.session_state.sensor_data = []
if 'predictions' not in st.session_state:
    st.session_state.predictions = []
if 'performance_metrics' not in st.session_state:
    st.session_state.performance_metrics = {
        'inference_time': [],
        'memory_usage': [],
        'throughput': []
    }

# Device performance characteristics
device_specs = {
    "Raspberry Pi 4": {
        "cpu_cores": 4,
        "ram_gb": 4,
        "power_w": 2.5,
        "inference_multiplier": 1.0
    },
    "Jetson Nano": {
        "cpu_cores": 4,
        "ram_gb": 4,
        "power_w": 5.0,
        "inference_multiplier": 0.8
    },
    "Mobile CPU": {
        "cpu_cores": 8,
        "ram_gb": 6,
        "power_w": 1.0,
        "inference_multiplier": 0.6
    },
    "Desktop CPU": {
        "cpu_cores": 16,
        "ram_gb": 32,
        "power_w": 10.0,
        "inference_multiplier": 0.3
    }
}

# Model performance characteristics
model_specs = {
    "Original (FP32)": {"size_mb": 0.5, "accuracy": 0.95, "speed_multiplier": 1.0},
    "Quantized (INT8)": {"size_mb": 0.15, "accuracy": 0.93, "speed_multiplier": 1.5},
    "Pruned": {"size_mb": 0.3, "accuracy": 0.94, "speed_multiplier": 1.2},
    "Compressed": {"size_mb": 0.1, "accuracy": 0.92, "speed_multiplier": 2.0}
}

def generate_sensor_reading():
    """Generate realistic sensor reading."""
    # Simulate environmental patterns
    current_hour = datetime.now().hour
    
    # Temperature follows daily cycle
    temp_base = 25 + 8 * np.sin(2 * np.pi * (current_hour - 6) / 24)
    temperature = temp_base + np.random.normal(0, 2)
    
    # Sunlight follows daily cycle
    sunlight_base = max(0, 800 * np.sin(np.pi * (current_hour - 6) / 12))
    sunlight = sunlight_base + np.random.normal(0, 50)
    
    # Humidity inversely related to temperature
    humidity = 70 - 0.5 * (temperature - 25) + np.random.normal(0, 3)
    
    # Soil moisture decreases over time (simulating evaporation)
    # Occasionally reset (simulating irrigation)
    if np.random.random() < 0.05:  # 5% chance of irrigation
        soil_moisture = np.random.uniform(60, 80)
    else:
        soil_moisture = max(0, np.random.uniform(20, 40))
    
    # Clip to realistic ranges
    temperature = np.clip(temperature, -5, 45)
    humidity = np.clip(humidity, 0, 100)
    sunlight = np.clip(sunlight, 0, 2000)
    soil_moisture = np.clip(soil_moisture, 0, 100)
    
    return {
        'timestamp': datetime.now(),
        'soil_moisture': soil_moisture,
        'temperature': temperature,
        'humidity': humidity,
        'sunlight': sunlight
    }

def predict_irrigation(sensor_data):
    """Simple irrigation prediction logic."""
    # Simple heuristic-based prediction
    water_needed = (
        sensor_data['soil_moisture'] < 25 and 
        (sensor_data['temperature'] > 30 or sensor_data['sunlight'] > 800)
    )
    
    # Add some randomness for demonstration
    confidence = np.random.uniform(0.7, 0.95)
    
    return {
        'water_needed': water_needed,
        'confidence': confidence,
        'timestamp': sensor_data['timestamp']
    }

def simulate_inference_performance():
    """Simulate inference performance based on device and model."""
    device_spec = device_specs[device_type]
    model_spec = model_specs[model_type]
    
    # Base inference time (simulated)
    base_time_ms = 10.0
    
    # Adjust based on device and model
    adjusted_time = base_time_ms / (device_spec['inference_multiplier'] * model_spec['speed_multiplier'])
    
    # Add some randomness
    inference_time = adjusted_time + np.random.normal(0, 1)
    inference_time = max(1, inference_time)  # Minimum 1ms
    
    # Calculate throughput
    throughput = 1000 / inference_time  # FPS
    
    # Estimate memory usage
    memory_mb = model_spec['size_mb'] + np.random.uniform(10, 50)
    
    return {
        'inference_time_ms': inference_time,
        'throughput_fps': throughput,
        'memory_usage_mb': memory_mb
    }

# Main dashboard
col1, col2, col3, col4 = st.columns(4)

# Current sensor readings
with col1:
    st.markdown("### 🌡️ Current Conditions")
    
    # Generate new reading
    current_reading = generate_sensor_reading()
    
    st.metric("Soil Moisture", f"{current_reading['soil_moisture']:.1f}%")
    st.metric("Temperature", f"{current_reading['temperature']:.1f}°C")
    st.metric("Humidity", f"{current_reading['humidity']:.1f}%")
    st.metric("Sunlight", f"{current_reading['sunlight']:.0f} lux")

# Irrigation prediction
with col2:
    st.markdown("### 💧 Irrigation Status")
    
    if enable_predictions:
        prediction = predict_irrigation(current_reading)
        
        if prediction['water_needed']:
            st.markdown("""
            <div class="warning-box">
                <h4>🚨 Water Needed!</h4>
                <p>Irrigation recommended based on current conditions.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="success-box">
                <h4>✅ No Water Needed</h4>
                <p>Current conditions are adequate.</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.metric("Confidence", f"{prediction['confidence']:.1%}")
        
        # Store prediction
        st.session_state.predictions.append(prediction)
        if len(st.session_state.predictions) > 50:
            st.session_state.predictions.pop(0)
    else:
        st.info("AI predictions disabled")

# Device performance
with col3:
    st.markdown("### ⚡ Device Performance")
    
    perf_metrics = simulate_inference_performance()
    
    st.metric("Inference Time", f"{perf_metrics['inference_time_ms']:.1f} ms")
    st.metric("Throughput", f"{perf_metrics['throughput_fps']:.1f} FPS")
    st.metric("Memory Usage", f"{perf_metrics['memory_usage_mb']:.1f} MB")
    
    # Store performance metrics
    st.session_state.performance_metrics['inference_time'].append(perf_metrics['inference_time_ms'])
    st.session_state.performance_metrics['throughput'].append(perf_metrics['throughput_fps'])
    st.session_state.performance_metrics['memory_usage'].append(perf_metrics['memory_usage_mb'])
    
    # Keep only recent data
    for key in st.session_state.performance_metrics:
        if len(st.session_state.performance_metrics[key]) > 20:
            st.session_state.performance_metrics[key].pop(0)

# System status
with col4:
    st.markdown("### 📊 System Status")
    
    device_spec = device_specs[device_type]
    model_spec = model_specs[model_type]
    
    st.metric("Device", device_type)
    st.metric("Model Size", f"{model_spec['size_mb']:.2f} MB")
    st.metric("Model Accuracy", f"{model_spec['accuracy']:.1%}")
    st.metric("Power Consumption", f"{device_spec['power_w']:.1f} W")

# Store sensor data
st.session_state.sensor_data.append(current_reading)
if len(st.session_state.sensor_data) > 100:
    st.session_state.sensor_data.pop(0)

# Charts section
st.markdown("---")
st.markdown("### 📈 Real-time Monitoring")

# Create tabs for different visualizations
tab1, tab2, tab3, tab4 = st.tabs(["Sensor Data", "Predictions", "Performance", "System Overview"])

with tab1:
    st.markdown("#### Sensor Readings Over Time")
    
    if len(st.session_state.sensor_data) > 1:
        df = pd.DataFrame(st.session_state.sensor_data)
        
        # Create subplot with secondary y-axis
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Soil Moisture (%)', 'Temperature (°C)', 'Humidity (%)', 'Sunlight (lux)'),
            vertical_spacing=0.1
        )
        
        fig.add_trace(
            go.Scatter(x=df['timestamp'], y=df['soil_moisture'], name='Soil Moisture', line=dict(color='brown')),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=df['timestamp'], y=df['temperature'], name='Temperature', line=dict(color='red')),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Scatter(x=df['timestamp'], y=df['humidity'], name='Humidity', line=dict(color='blue')),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=df['timestamp'], y=df['sunlight'], name='Sunlight', line=dict(color='orange')),
            row=2, col=2
        )
        
        fig.update_layout(height=600, showlegend=False)
        fig.update_xaxes(title_text="Time")
        fig.update_yaxes(title_text="Value")
        
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Collecting sensor data...")

with tab2:
    st.markdown("#### Irrigation Predictions")
    
    if len(st.session_state.predictions) > 1:
        df_pred = pd.DataFrame(st.session_state.predictions)
        
        # Create prediction timeline
        fig = go.Figure()
        
        # Add prediction points
        colors = ['red' if pred else 'green' for pred in df_pred['water_needed']]
        
        fig.add_trace(go.Scatter(
            x=df_pred['timestamp'],
            y=df_pred['confidence'],
            mode='markers',
            marker=dict(color=colors, size=10),
            name='Predictions',
            text=[f"{'Water Needed' if pred else 'No Water'}" for pred in df_pred['water_needed']],
            hovertemplate='<b>%{text}</b><br>Confidence: %{y:.1%}<br>Time: %{x}<extra></extra>'
        ))
        
        fig.update_layout(
            title="Irrigation Predictions Over Time",
            xaxis_title="Time",
            yaxis_title="Confidence",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Prediction statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            water_needed_count = sum(pred['water_needed'] for pred in st.session_state.predictions)
            st.metric("Water Needed Events", water_needed_count)
        
        with col2:
            avg_confidence = np.mean([pred['confidence'] for pred in st.session_state.predictions])
            st.metric("Average Confidence", f"{avg_confidence:.1%}")
        
        with col3:
            recent_predictions = st.session_state.predictions[-10:] if len(st.session_state.predictions) >= 10 else st.session_state.predictions
            recent_accuracy = np.mean([pred['confidence'] for pred in recent_predictions])
            st.metric("Recent Accuracy", f"{recent_accuracy:.1%}")
    else:
        st.info("No predictions available yet")

with tab3:
    st.markdown("#### Performance Metrics")
    
    if len(st.session_state.performance_metrics['inference_time']) > 1:
        # Performance over time
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=('Inference Time (ms)', 'Throughput (FPS)', 'Memory Usage (MB)'),
            horizontal_spacing=0.1
        )
        
        timestamps = [datetime.now() - timedelta(seconds=i) for i in range(len(st.session_state.performance_metrics['inference_time']))]
        
        fig.add_trace(
            go.Scatter(x=timestamps, y=st.session_state.performance_metrics['inference_time'], 
                      name='Inference Time', line=dict(color='blue')),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=timestamps, y=st.session_state.performance_metrics['throughput'], 
                      name='Throughput', line=dict(color='green')),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Scatter(x=timestamps, y=st.session_state.performance_metrics['memory_usage'], 
                      name='Memory Usage', line=dict(color='red')),
            row=1, col=3
        )
        
        fig.update_layout(height=400, showlegend=False)
        fig.update_xaxes(title_text="Time")
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Performance summary
        col1, col2, col3 = st.columns(3)
        with col1:
            avg_inference = np.mean(st.session_state.performance_metrics['inference_time'])
            st.metric("Avg Inference Time", f"{avg_inference:.1f} ms")
        
        with col2:
            avg_throughput = np.mean(st.session_state.performance_metrics['throughput'])
            st.metric("Avg Throughput", f"{avg_throughput:.1f} FPS")
        
        with col3:
            avg_memory = np.mean(st.session_state.performance_metrics['memory_usage'])
            st.metric("Avg Memory Usage", f"{avg_memory:.1f} MB")
    else:
        st.info("Collecting performance data...")

with tab4:
    st.markdown("#### System Overview")
    
    # Device specifications
    device_spec = device_specs[device_type]
    model_spec = model_specs[model_type]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("##### Device Specifications")
        spec_df = pd.DataFrame([
            ["CPU Cores", device_spec['cpu_cores']],
            ["RAM", f"{device_spec['ram_gb']} GB"],
            ["Power Consumption", f"{device_spec['power_w']} W"],
            ["Performance Multiplier", f"{device_spec['inference_multiplier']:.1f}x"]
        ], columns=["Specification", "Value"])
        st.dataframe(spec_df, use_container_width=True)
    
    with col2:
        st.markdown("##### Model Specifications")
        model_df = pd.DataFrame([
            ["Model Size", f"{model_spec['size_mb']:.2f} MB"],
            ["Accuracy", f"{model_spec['accuracy']:.1%}"],
            ["Speed Multiplier", f"{model_spec['speed_multiplier']:.1f}x"],
            ["Compression Ratio", f"{model_specs['Original (FP32)']['size_mb'] / model_spec['size_mb']:.1f}x"]
        ], columns=["Specification", "Value"])
        st.dataframe(model_df, use_container_width=True)
    
    # Edge readiness score
    edge_score = (
        model_spec['accuracy'] * 40 +  # 40% weight on accuracy
        min(1.0, 100 / (perf_metrics['inference_time_ms'] + 1)) * 30 +  # 30% weight on speed
        min(1.0, 100 / (perf_metrics['memory_usage_mb'] + 1)) * 20 +  # 20% weight on memory
        min(1.0, 10 / (device_spec['power_w'] + 1)) * 10  # 10% weight on power
    ) * 100
    
    st.markdown(f"##### Edge Readiness Score: {edge_score:.1f}/100")
    
    # Progress bar for edge readiness
    st.progress(edge_score / 100)
    
    if edge_score >= 80:
        st.success("Excellent edge readiness!")
    elif edge_score >= 60:
        st.warning("Good edge readiness with room for improvement")
    else:
        st.error("Poor edge readiness - consider optimization")

# Auto-refresh
if st.button("🔄 Refresh Data"):
    st.rerun()

# Auto-refresh toggle
auto_refresh = st.checkbox("Auto-refresh", value=False)
if auto_refresh:
    time.sleep(update_interval)
    st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; margin-top: 2rem;">
    <p>Agricultural Monitoring System Demo | Edge AI & IoT Project</p>
    <p><strong>NOT FOR SAFETY-CRITICAL USE</strong> - Research and educational purposes only</p>
</div>
""", unsafe_allow_html=True)
