# AI Camera Bidirectional People Counter

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://github.com/ALWINTR/AI-Camera-People-Counter)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

Real-time computer vision occupancy monitor combining **YOLOv8 + ByteTrack / centroid tracking** with a live **Flask web dashboard**, directional entry/exit line crossing logic, video upload playback, and CSV event export.

## Key Capabilities

- **Person Detection & ID Tracking**: Runs `YOLOv8Detector` (`yolov8n.pt`, COCO class 0) with ByteTrack ID persistence and a lightweight `SimpleCentroidTracker` fallback.
- **Bidirectional Tripwire Crossing**: Configurable horizontal/vertical counting line orientation, entry/exit polarity, and maximum room occupancy alerts (`config.json`).
- **Flask Web Stream & REST API**: Streams MJPEG frames (`/video_feed`) alongside `/api/stats`, `/api/events`, `/api/config`, `/api/camera`, `/api/upload`, `/api/reset`, and `/api/export`.
- **Built-in Demo Mode**: Includes `sample_corridor.mp4` and synthetic silhouette frame generator for headless verification.

## Quick Start

```bash
pip install -r requirements.txt
python run.py
```

Open `http://localhost:5055` in a browser.
