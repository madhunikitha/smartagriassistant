# iot_handler.py

import paho.mqtt.client as mqtt
import json

# Global variable to store latest IoT data
iot_data = {
    "Nitrogen": 90,
    "Phosphorous": 42,
    "Potassium": 43,
    "Temperature": 24.0,
    "Humidity": 80.0,
    "pH": 6.5,
    "Rainfall": 50.0
}

def on_message(client, userdata, msg):
    global iot_data
    try:
        payload = json.loads(msg.payload.decode())
        iot_data.update(payload)
        print("IoT Data Updated:", iot_data)
    except Exception as e:
        print("Error parsing MQTT message:", e)

def setup_mqtt(broker="broker.hivemq.com", port=1883, topic="your/iot/topic"):
    client = mqtt.Client()
    client.on_message = on_message
    client.connect(broker, port)
    client.subscribe(topic)
    client.loop_start()
    print(f"Subscribed to MQTT topic: {topic}")
    return client

def get_iot_data():
    global iot_data
    return iot_data
