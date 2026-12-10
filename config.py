import json
import os

CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")

DEFAULT_CONFIG = {
    "camera_source": "0",  # "0" for webcam, or video file path, or RTSP url
    "confidence_threshold": 0.45,
    "line_orientation": "horizontal",  # "horizontal" (top/bottom) or "vertical" (left/right)
    "line_position": 0.50,  # 0.0 to 1.0 (relative position across frame)
    "direction_normal": True,  # True: Top->Bottom is IN, Bottom->Top is OUT (or Left->Right is IN)
    "max_occupancy": 15,
    "enable_sound_alerts": True,
    "track_history_len": 30,
    "min_distance_threshold": 25,  # pixels crossing threshold
    "model_name": "yolov8n.pt"
}

def load_config():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                data = json.load(f)
                config = DEFAULT_CONFIG.copy()
                config.update(data)
                return config
        except Exception as e:
            print(f"[Config] Error loading config: {e}. Using defaults.")
    return DEFAULT_CONFIG.copy()

def save_config(config_data):
    try:
        with open(CONFIG_FILE, "w") as f:
            json.dump(config_data, f, indent=4)
        return True
    except Exception as e:
        print(f"[Config] Error saving config: {e}")
        return False
