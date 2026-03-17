"""
IoT Communication Module for Agricultural Monitoring

This module handles real-time sensor data collection and MQTT communication
for the agricultural monitoring system.
"""

import logging
import asyncio
import json
import time
from typing import Dict, Any, Optional, Callable, List
from dataclasses import dataclass, asdict
from datetime import datetime
import numpy as np
import paho.mqtt.client as mqtt
from paho.mqtt.client import MQTTMessage

logger = logging.getLogger(__name__)


@dataclass
class SensorReading:
    """
    Represents a single sensor reading from agricultural sensors.
    """
    timestamp: str
    soil_moisture: float  # percentage (0-100)
    temperature: float    # Celsius
    humidity: float       # percentage (0-100)
    sunlight: float       # lux
    device_id: str
    location: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SensorReading':
        """Create from dictionary."""
        return cls(**data)


class SensorSimulator:
    """
    Simulates agricultural sensors for testing and demonstration.
    
    Generates realistic sensor readings based on environmental patterns.
    """
    
    def __init__(self, device_id: str, location: str = "field_1", seed: int = 42):
        """
        Initialize sensor simulator.
        
        Args:
            device_id: Unique identifier for this sensor device
            location: Physical location identifier
            seed: Random seed for reproducible data
        """
        self.device_id = device_id
        self.location = location
        self.rng = np.random.RandomState(seed)
        
        # Base environmental conditions
        self.base_soil_moisture = 30.0
        self.base_temperature = 28.0
        self.base_humidity = 60.0
        self.base_sunlight = 700.0
        
        # Environmental patterns (daily cycles)
        self.time_offset = 0.0
        
    def generate_reading(self) -> SensorReading:
        """
        Generate a realistic sensor reading.
        
        Returns:
            SensorReading object with current sensor values
        """
        current_time = datetime.now()
        
        # Simulate daily environmental patterns
        hour_of_day = current_time.hour + current_time.minute / 60.0
        
        # Temperature follows daily cycle (cooler at night, warmer during day)
        temp_variation = 5 * np.sin(2 * np.pi * (hour_of_day - 6) / 24)
        temperature = self.base_temperature + temp_variation + self.rng.normal(0, 2)
        
        # Sunlight follows daily cycle (zero at night, peak at noon)
        sunlight_multiplier = max(0, np.sin(np.pi * (hour_of_day - 6) / 12))
        sunlight = self.base_sunlight * sunlight_multiplier + self.rng.normal(0, 50)
        
        # Humidity inversely related to temperature
        humidity_variation = -0.5 * temp_variation
        humidity = self.base_humidity + humidity_variation + self.rng.normal(0, 3)
        
        # Soil moisture decreases over time (simulating evaporation)
        # Reset to higher value occasionally (simulating irrigation)
        if self.rng.random() < 0.01:  # 1% chance of irrigation
            self.base_soil_moisture = min(100, self.base_soil_moisture + 20)
        
        # Gradual decrease in soil moisture
        self.base_soil_moisture = max(0, self.base_soil_moisture - 0.1)
        soil_moisture = self.base_soil_moisture + self.rng.normal(0, 2)
        
        # Clip values to realistic ranges
        soil_moisture = np.clip(soil_moisture, 0, 100)
        temperature = np.clip(temperature, -10, 50)
        humidity = np.clip(humidity, 0, 100)
        sunlight = np.clip(sunlight, 0, 2000)
        
        return SensorReading(
            timestamp=current_time.isoformat(),
            soil_moisture=float(soil_moisture),
            temperature=float(temperature),
            humidity=float(humidity),
            sunlight=float(sunlight),
            device_id=self.device_id,
            location=self.location
        )


class MQTTClient:
    """
    MQTT client for agricultural monitoring system.
    
    Handles publishing sensor data and receiving commands.
    """
    
    def __init__(self, broker_host: str = "localhost", broker_port: int = 1883,
                 client_id: Optional[str] = None, username: Optional[str] = None,
                 password: Optional[str] = None):
        """
        Initialize MQTT client.
        
        Args:
            broker_host: MQTT broker hostname
            broker_port: MQTT broker port
            client_id: Client ID (auto-generated if None)
            username: MQTT username (optional)
            password: MQTT password (optional)
        """
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.client_id = client_id or f"agri_monitor_{int(time.time())}"
        
        # Initialize MQTT client
        self.client = mqtt.Client(client_id=self.client_id)
        
        if username and password:
            self.client.username_pw_set(username, password)
        
        # Set up callbacks
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.client.on_publish = self._on_publish
        
        # Connection state
        self.connected = False
        self.message_callbacks: List[Callable[[str, Dict[str, Any]], None]] = []
        
    def _on_connect(self, client, userdata, flags, rc):
        """Handle MQTT connection."""
        if rc == 0:
            self.connected = True
            logger.info(f"Connected to MQTT broker at {self.broker_host}:{self.broker_port}")
            
            # Subscribe to command topics
            client.subscribe("agriculture/+/commands")
            client.subscribe("agriculture/+/config")
            
        else:
            logger.error(f"Failed to connect to MQTT broker. Return code: {rc}")
    
    def _on_disconnect(self, client, userdata, rc):
        """Handle MQTT disconnection."""
        self.connected = False
        logger.info("Disconnected from MQTT broker")
    
    def _on_message(self, client, userdata, msg: MQTTMessage):
        """Handle incoming MQTT messages."""
        try:
            topic = msg.topic
            payload = json.loads(msg.payload.decode('utf-8'))
            
            logger.info(f"Received message on topic {topic}: {payload}")
            
            # Call registered callbacks
            for callback in self.message_callbacks:
                callback(topic, payload)
                
        except Exception as e:
            logger.error(f"Error processing MQTT message: {e}")
    
    def _on_publish(self, client, userdata, mid):
        """Handle successful message publish."""
        logger.debug(f"Message {mid} published successfully")
    
    def connect(self) -> bool:
        """
        Connect to MQTT broker.
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            self.client.connect(self.broker_host, self.broker_port, 60)
            self.client.loop_start()
            
            # Wait for connection
            timeout = 10
            start_time = time.time()
            while not self.connected and (time.time() - start_time) < timeout:
                time.sleep(0.1)
            
            return self.connected
            
        except Exception as e:
            logger.error(f"Failed to connect to MQTT broker: {e}")
            return False
    
    def disconnect(self):
        """Disconnect from MQTT broker."""
        if self.connected:
            self.client.loop_stop()
            self.client.disconnect()
            self.connected = False
    
    def publish_sensor_data(self, device_id: str, reading: SensorReading) -> bool:
        """
        Publish sensor reading to MQTT broker.
        
        Args:
            device_id: Device identifier
            reading: Sensor reading to publish
            
        Returns:
            True if publish successful, False otherwise
        """
        if not self.connected:
            logger.warning("Not connected to MQTT broker")
            return False
        
        topic = f"agriculture/{device_id}/sensors"
        payload = json.dumps(reading.to_dict())
        
        try:
            result = self.client.publish(topic, payload, qos=1)
            return result.rc == mqtt.MQTT_ERR_SUCCESS
            
        except Exception as e:
            logger.error(f"Failed to publish sensor data: {e}")
            return False
    
    def publish_irrigation_command(self, device_id: str, command: str, 
                                 parameters: Optional[Dict[str, Any]] = None) -> bool:
        """
        Publish irrigation command to MQTT broker.
        
        Args:
            device_id: Target device identifier
            command: Command type (e.g., "start_irrigation", "stop_irrigation")
            parameters: Optional command parameters
            
        Returns:
            True if publish successful, False otherwise
        """
        if not self.connected:
            logger.warning("Not connected to MQTT broker")
            return False
        
        topic = f"agriculture/{device_id}/commands"
        payload = {
            "command": command,
            "timestamp": datetime.now().isoformat(),
            "parameters": parameters or {}
        }
        
        try:
            result = self.client.publish(topic, json.dumps(payload), qos=1)
            return result.rc == mqtt.MQTT_ERR_SUCCESS
            
        except Exception as e:
            logger.error(f"Failed to publish irrigation command: {e}")
            return False
    
    def add_message_callback(self, callback: Callable[[str, Dict[str, Any]], None]):
        """
        Add callback for incoming MQTT messages.
        
        Args:
            callback: Function to call with (topic, payload) arguments
        """
        self.message_callbacks.append(callback)


class AgriculturalMonitor:
    """
    Main agricultural monitoring system coordinator.
    
    Manages sensor simulation, MQTT communication, and irrigation predictions.
    """
    
    def __init__(self, device_id: str, location: str = "field_1",
                 mqtt_broker: str = "localhost", mqtt_port: int = 1883,
                 prediction_model: Optional[Any] = None):
        """
        Initialize agricultural monitor.
        
        Args:
            device_id: Unique device identifier
            location: Physical location
            mqtt_broker: MQTT broker hostname
            mqtt_port: MQTT broker port
            prediction_model: Trained irrigation prediction model
        """
        self.device_id = device_id
        self.location = location
        
        # Initialize components
        self.sensor_sim = SensorSimulator(device_id, location)
        self.mqtt_client = MQTTClient(mqtt_broker, mqtt_port)
        self.prediction_model = prediction_model
        
        # Data storage
        self.recent_readings: List[SensorReading] = []
        self.max_readings = 100
        
        # Monitoring state
        self.monitoring_active = False
        self.publish_interval = 30  # seconds
        
    def start_monitoring(self) -> bool:
        """
        Start the monitoring system.
        
        Returns:
            True if started successfully, False otherwise
        """
        logger.info(f"Starting agricultural monitoring for device {self.device_id}")
        
        # Connect to MQTT broker
        if not self.mqtt_client.connect():
            logger.error("Failed to connect to MQTT broker")
            return False
        
        # Set up command handling
        self.mqtt_client.add_message_callback(self._handle_command)
        
        self.monitoring_active = True
        logger.info("Agricultural monitoring started successfully")
        return True
    
    def stop_monitoring(self):
        """Stop the monitoring system."""
        logger.info("Stopping agricultural monitoring")
        self.monitoring_active = False
        self.mqtt_client.disconnect()
    
    def _handle_command(self, topic: str, payload: Dict[str, Any]):
        """
        Handle incoming MQTT commands.
        
        Args:
            topic: MQTT topic
            payload: Command payload
        """
        command = payload.get("command")
        
        if command == "start_irrigation":
            logger.info("Received irrigation start command")
            # In a real system, this would trigger physical irrigation
            self._log_irrigation_event("start", payload.get("parameters", {}))
            
        elif command == "stop_irrigation":
            logger.info("Received irrigation stop command")
            # In a real system, this would stop physical irrigation
            self._log_irrigation_event("stop", payload.get("parameters", {}))
            
        elif command == "adjust_interval":
            new_interval = payload.get("parameters", {}).get("interval")
            if new_interval:
                self.publish_interval = new_interval
                logger.info(f"Updated publish interval to {new_interval} seconds")
    
    def _log_irrigation_event(self, event_type: str, parameters: Dict[str, Any]):
        """
        Log irrigation events.
        
        Args:
            event_type: Type of irrigation event
            parameters: Event parameters
        """
        event = {
            "timestamp": datetime.now().isoformat(),
            "device_id": self.device_id,
            "event_type": event_type,
            "parameters": parameters
        }
        
        logger.info(f"Irrigation event: {event}")
        
        # Publish event to MQTT
        topic = f"agriculture/{self.device_id}/events"
        self.mqtt_client.client.publish(topic, json.dumps(event), qos=1)
    
    def collect_and_publish_data(self) -> Optional[SensorReading]:
        """
        Collect sensor data and publish to MQTT.
        
        Returns:
            SensorReading object if successful, None otherwise
        """
        if not self.monitoring_active:
            return None
        
        # Generate sensor reading
        reading = self.sensor_sim.generate_reading()
        
        # Store recent readings
        self.recent_readings.append(reading)
        if len(self.recent_readings) > self.max_readings:
            self.recent_readings.pop(0)
        
        # Publish to MQTT
        success = self.mqtt_client.publish_sensor_data(self.device_id, reading)
        
        if success:
            logger.debug(f"Published sensor data: {reading}")
            
            # Make irrigation prediction if model is available
            if self.prediction_model:
                self._make_irrigation_prediction(reading)
        else:
            logger.error("Failed to publish sensor data")
            return None
        
        return reading
    
    def _make_irrigation_prediction(self, reading: SensorReading):
        """
        Make irrigation prediction using the trained model.
        
        Args:
            reading: Current sensor reading
        """
        try:
            # Prepare input data
            input_data = np.array([
                reading.soil_moisture,
                reading.temperature,
                reading.humidity,
                reading.sunlight
            ]).reshape(1, -1)
            
            # Make prediction (this would use the actual trained model)
            # For now, we'll use a simple heuristic
            water_needed = (
                reading.soil_moisture < 25 and 
                (reading.temperature > 30 or reading.sunlight > 800)
            )
            
            prediction = {
                "timestamp": reading.timestamp,
                "device_id": reading.device_id,
                "water_needed": water_needed,
                "confidence": 0.85,  # Placeholder
                "sensor_data": reading.to_dict()
            }
            
            # Publish prediction
            topic = f"agriculture/{self.device_id}/predictions"
            self.mqtt_client.client.publish(topic, json.dumps(prediction), qos=1)
            
            logger.info(f"Irrigation prediction: {'Water needed' if water_needed else 'No water needed'}")
            
        except Exception as e:
            logger.error(f"Error making irrigation prediction: {e}")
    
    async def run_monitoring_loop(self):
        """
        Run the main monitoring loop.
        
        This method runs continuously, collecting and publishing sensor data.
        """
        logger.info("Starting monitoring loop")
        
        while self.monitoring_active:
            try:
                # Collect and publish data
                reading = self.collect_and_publish_data()
                
                if reading:
                    logger.info(f"Published reading: Soil={reading.soil_moisture:.1f}%, "
                              f"Temp={reading.temperature:.1f}°C, "
                              f"Humidity={reading.humidity:.1f}%, "
                              f"Sunlight={reading.sunlight:.0f} lux")
                
                # Wait for next interval
                await asyncio.sleep(self.publish_interval)
                
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                await asyncio.sleep(5)  # Short delay before retry
        
        logger.info("Monitoring loop stopped")


async def main():
    """Example usage of the agricultural monitoring system."""
    # Initialize monitor
    monitor = AgriculturalMonitor(
        device_id="sensor_001",
        location="field_north",
        mqtt_broker="localhost"
    )
    
    # Start monitoring
    if monitor.start_monitoring():
        try:
            # Run monitoring loop
            await monitor.run_monitoring_loop()
        except KeyboardInterrupt:
            logger.info("Received interrupt signal")
        finally:
            monitor.stop_monitoring()
    else:
        logger.error("Failed to start monitoring")


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run the monitoring system
    asyncio.run(main())
