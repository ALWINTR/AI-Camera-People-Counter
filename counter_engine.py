import cv2
import numpy as np
import time
import threading
import os
import csv
from datetime import datetime
from config import load_config, save_config
from tracker import PeopleTracker
from detector import create_detector

class SyntheticPeopleGenerator:
    """Generates synthetic frames with walking silhouettes for demonstration/testing."""
    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        self.people = [
            {"id": 1, "x": 200, "y": 40, "speed_y": 3.0, "dir": "down", "size": 35},
            {"id": 2, "x": 420, "y": 440, "speed_y": -2.8, "dir": "up", "size": 38},
            {"id": 3, "x": 300, "y": -80, "speed_y": 3.5, "dir": "down", "size": 36},
        ]
        self.last_spawn = time.time()
        self.next_id = 4

    def get_frame(self):
        # Create subtle floor gradient
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:] = (35, 30, 30)  # Dark slate background
        
        # Floor grid lines
        for y in range(0, self.height, 40):
            cv2.line(frame, (0, y), (self.width, y), (45, 40, 40), 1)
        for x in range(0, self.width, 40):
            cv2.line(frame, (x, 0), (x, self.height), (45, 40, 40), 1)

        # Update and draw synthetic people
        now = time.time()
        if now - self.last_spawn > 4.5:
            # Spawn a new person periodically
            spawn_down = (self.next_id % 2 == 0)
            spawn_x = np.random.randint(150, self.width - 150)
            spawn_y = -50 if spawn_down else self.height + 50
            speed = np.random.uniform(2.5, 4.0) * (1.0 if spawn_down else -1.0)
            self.people.append({
                "id": self.next_id,
                "x": spawn_x,
                "y": spawn_y,
                "speed_y": speed,
                "dir": "down" if spawn_down else "up",
                "size": np.random.randint(34, 42)
            })
            self.next_id += 1
            self.last_spawn = now

        for p in self.people[:]:
            p["y"] += p["speed_y"]
            x, y, s = int(p["x"]), int(p["y"]), p["size"]
            
            # Remove if exited screen
            if (p["speed_y"] > 0 and y > self.height + 70) or (p["speed_y"] < 0 and y < -70):
                self.people.remove(p)
                continue

            # Draw person body (torso and head)
            color = (180, 200, 220)
            head_radius = int(s * 0.28)
            head_y = y - int(s * 0.7)
            body_w = int(s * 0.5)
            body_h = int(s * 0.9)
            
            # Torso
            cv2.rectangle(frame, (x - body_w, y - body_h // 2), (x + body_w, y + body_h // 2), color, -1)
            # Head
            cv2.circle(frame, (x, head_y), head_radius, (200, 220, 240), -1)
            # Legs
            cv2.line(frame, (x - body_w // 2, y + body_h // 2), (x - body_w // 2, y + body_h), (160, 180, 200), 3)
            cv2.line(frame, (x + body_w // 2, y + body_h // 2), (x + body_w // 2, y + body_h), (160, 180, 200), 3)

        return frame

class PeopleCounterEngine:
    def __init__(self):
        self.config = load_config()
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.cap = None
        self.is_synthetic = False
        self.synthetic_gen = None

        self.tracker = PeopleTracker(
            line_orientation=self.config.get("line_orientation", "horizontal"),
            line_ratio=self.config.get("line_position", 0.5),
            direction_normal=self.config.get("direction_normal", True)
        )
        self.detector = create_detector(self.config.get("model_name", "yolov8n.pt"))

        self.current_frame = None
        self.jpeg_bytes = None
        self.fps = 0.0
        self.peak_occupancy = 0
        self.last_crossing_time = 0
        self.last_crossing_type = None

        # CSV Logging
        self.csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "events_log.csv")
        self._init_csv()

    def _init_csv(self):
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, mode="w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Timestamp", "Date", "Time", "Event", "Track_ID", "Occupancy"])

    def _log_event_to_csv(self, event):
        try:
            now = datetime.now()
            with open(self.csv_path, mode="a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    now.isoformat(),
                    now.strftime("%Y-%m-%d"),
                    event["timestamp"],
                    event["type"],
                    event["track_id"],
                    event["occupancy"]
                ])
        except Exception as e:
            print(f"[Engine] Error logging to CSV: {e}")

    def _open_camera(self):
        src = self.config.get("camera_source", "0")
        self.is_synthetic = False

        if src.lower() in ["demo", "synthetic", "simulation"]:
            print("[Engine] Starting in Synthetic Simulation mode.")
            self.is_synthetic = True
            self.synthetic_gen = SyntheticPeopleGenerator()
            return True

        if src.isdigit():
            src_val = int(src)
            # Use CAP_DSHOW on Windows for fast, reliable webcam initialization
            if os.name == 'nt':
                print(f"[Engine] Connecting to webcam {src_val} with cv2.CAP_DSHOW...")
                self.cap = cv2.VideoCapture(src_val, cv2.CAP_DSHOW)
            else:
                self.cap = cv2.VideoCapture(src_val)
        else:
            src_val = src
            print(f"[Engine] Connecting to video source: {src_val}...")
            self.cap = cv2.VideoCapture(src_val)

        if not self.cap or not self.cap.isOpened():
            print(f"[Engine] Warning: Could not open camera {src_val}. Switching to Synthetic Simulation mode.")
            self.is_synthetic = True
            self.synthetic_gen = SyntheticPeopleGenerator()
        else:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            # Test-read first frame
            ret, test_frame = self.cap.read()
            if not ret or test_frame is None:
                print(f"[Engine] Warning: Camera {src_val} opened but failed to read frame (busy or blocked). Falling back to demo mode.")
                self.cap.release()
                self.cap = None
                self.is_synthetic = True
                self.synthetic_gen = SyntheticPeopleGenerator()
            else:
                print(f"[Engine] Camera {src_val} verified and streaming successfully.")
        return True

    def start(self):
        if self.running:
            return
        self.running = True
        self._open_camera()
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()
        print("[Engine] People counter engine started.")

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        if self.cap:
            self.cap.release()
        print("[Engine] Engine stopped.")

    def restart_camera(self, new_source):
        with self.lock:
            self.config["camera_source"] = str(new_source)
            save_config(self.config)
            if self.cap:
                self.cap.release()
                self.cap = None
            self._open_camera()

    def update_config(self, line_orientation=None, line_position=None, direction_normal=None, max_occupancy=None):
        with self.lock:
            if line_orientation is not None:
                self.config["line_orientation"] = line_orientation
            if line_position is not None:
                self.config["line_position"] = float(line_position)
            if direction_normal is not None:
                self.config["direction_normal"] = bool(direction_normal)
            if max_occupancy is not None:
                self.config["max_occupancy"] = int(max_occupancy)

            save_config(self.config)
            self.tracker.update_settings(
                line_orientation=self.config["line_orientation"],
                line_ratio=self.config["line_position"],
                direction_normal=self.config["direction_normal"]
            )

    def reset_stats(self):
        with self.lock:
            self.tracker.reset_counts()
            self.peak_occupancy = 0
            self.last_crossing_type = None

    def _run_loop(self):
        prev_time = time.time()
        frame_count = 0
        fps_timer = time.time()

        while self.running:
            if self.is_synthetic:
                frame = self.synthetic_gen.get_frame()
                time.sleep(0.033)  # ~30 FPS
            else:
                if self.cap is None or not self.cap.isOpened():
                    time.sleep(0.5)
                    continue
                ret, frame = self.cap.read()
                if not ret:
                    # Video stream ended or camera disconnected; if video file, loop it
                    src = self.config.get("camera_source", "0")
                    if not src.isdigit() and os.path.exists(src):
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    time.sleep(0.1)
                    continue

            # Calculate FPS
            frame_count += 1
            now = time.time()
            if now - fps_timer >= 1.0:
                self.fps = round(frame_count / (now - fps_timer), 1)
                frame_count = 0
                fps_timer = now

            # Process Detections and Tracking
            conf_thresh = self.config.get("confidence_threshold", 0.45)
            detections = self.detector.detect_and_track(frame, conf_thresh=conf_thresh)

            # Process tripwire crossing events
            new_events = self.tracker.process_tracks(detections, frame.shape)
            for event in new_events:
                self.last_crossing_time = time.time()
                self.last_crossing_type = event["type"]
                self._log_event_to_csv(event)

            # Update peak occupancy
            current_occ = self.tracker.current_occupancy
            if current_occ > self.peak_occupancy:
                self.peak_occupancy = current_occ

            # Draw visual HUD and tracking overlay
            annotated_frame = self._render_visuals(frame.copy(), detections)

            # Encode to JPEG for web stream
            ret, buffer = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ret:
                with self.lock:
                    self.current_frame = annotated_frame
                    self.jpeg_bytes = buffer.tobytes()

    def _render_visuals(self, frame, detections):
        h, w = frame.shape[:2]
        line_orientation = self.config.get("line_orientation", "horizontal")
        line_ratio = self.config.get("line_position", 0.5)
        dir_normal = self.config.get("direction_normal", True)
        max_occ = self.config.get("max_occupancy", 15)
        curr_occ = self.tracker.current_occupancy

        # Check if line flash effect active (< 0.8s after crossing)
        time_since_crossing = time.time() - self.last_crossing_time
        flashing = time_since_crossing < 0.8
        
        if flashing:
            if self.last_crossing_type == "IN":
                line_color = (0, 255, 0)  # Bright Green
            else:
                line_color = (0, 140, 255) # Bright Orange/Amber
            line_thickness = 4
        else:
            line_color = (0, 220, 255)  # Cyan
            line_thickness = 2

        # 1. Draw Tripwire Line & Direction Indicators
        if line_orientation == "horizontal":
            line_y = int(h * line_ratio)
            # Buffer band (subtle translucent overlay)
            buffer = self.tracker.buffer_pixels
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, max(0, line_y - buffer)), (w, min(h, line_y + buffer)), (20, 180, 220), -1)
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

            # Main crossing line
            cv2.line(frame, (0, line_y), (w, line_y), line_color, line_thickness)

            # Direction Labels
            top_label = "IN (Entry)" if dir_normal else "OUT (Exit)"
            bot_label = "OUT (Exit)" if dir_normal else "IN (Entry)"
            
            # Subtle labels beside line
            cv2.putText(frame, f"[ {top_label} ]", (15, max(25, line_y - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, f"[ {bot_label} ]", (15, min(h - 10, line_y + 25)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            line_x = int(w * line_ratio)
            buffer = self.tracker.buffer_pixels
            overlay = frame.copy()
            cv2.rectangle(overlay, (max(0, line_x - buffer), 0), (min(w, line_x + buffer), h), (20, 180, 220), -1)
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

            cv2.line(frame, (line_x, 0), (line_x, h), line_color, line_thickness)

            left_label = "IN (Entry)" if dir_normal else "OUT (Exit)"
            right_label = "OUT (Exit)" if dir_normal else "IN (Entry)"
            cv2.putText(frame, left_label, (max(10, line_x - 130), 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, right_label, (min(w - 130, line_x + 15), 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        # 2. Draw Detected Persons & Motion Trails
        for det in detections:
            tid = det['id']
            x1, y1, x2, y2 = det['bbox']
            conf = det['conf']
            person = self.tracker.tracks.get(tid)

            box_color = (0, 240, 120) if person and person.counted else (220, 160, 40)
            
            # Draw sleek bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            # Draw trajectory breadcrumbs
            if person and len(person.history) > 1:
                pts = list(person.history)
                for i in range(1, len(pts)):
                    alpha_thickness = int(1 + (i / len(pts)) * 3)
                    cv2.line(frame, pts[i - 1], pts[i], (255, 200, 0), alpha_thickness)

            # Draw Centroid
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

            # Badge / Label above head
            badge_text = f"ID #{tid}"
            if person and person.counted:
                badge_text += f" [{person.counted_type}]"
            
            (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(frame, (x1, max(0, y1 - 20)), (x1 + tw + 8, y1), box_color, -1)
            cv2.putText(frame, badge_text, (x1 + 4, max(14, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

        # 3. On-Screen Compact HUD Top Bar
        hud_bg = frame.copy()
        cv2.rectangle(hud_bg, (0, 0), (w, 42), (18, 18, 20), -1)
        cv2.addWeighted(hud_bg, 0.8, frame, 0.2, 0, frame)

        # Status text in HUD
        fps_text = f"FPS: {self.fps}"
        cv2.putText(frame, fps_text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)

        # IN badge
        cv2.circle(frame, (115, 22), 6, (0, 230, 0), -1)
        cv2.putText(frame, f"IN: {self.tracker.total_in}", (127, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 100), 2, cv2.LINE_AA)

        # OUT badge
        cv2.circle(frame, (230, 22), 6, (0, 140, 255), -1)
        cv2.putText(frame, f"OUT: {self.tracker.total_out}", (242, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 160, 255), 2, cv2.LINE_AA)

        # OCCUPANCY badge
        occ_color = (0, 0, 255) if curr_occ >= max_occ else (0, 255, 255)
        cv2.putText(frame, f"OCCUPANCY: {curr_occ}/{max_occ}", (360, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, occ_color, 2, cv2.LINE_AA)

        # Warning banner if capacity exceeded
        if curr_occ >= max_occ:
            warn_overlay = frame.copy()
            cv2.rectangle(warn_overlay, (0, 42), (w, 75), (0, 0, 180), -1)
            cv2.addWeighted(warn_overlay, 0.75, frame, 0.25, 0, frame)
            cv2.putText(frame, "WARNING: MAXIMUM CAPACITY EXCEEDED!", (w // 2 - 180, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        return frame

    def get_jpeg_frame(self):
        with self.lock:
            return self.jpeg_bytes

    def get_stats(self):
        with self.lock:
            curr_occ = self.tracker.current_occupancy
            max_occ = self.config.get("max_occupancy", 15)
            return {
                "total_in": self.tracker.total_in,
                "total_out": self.tracker.total_out,
                "occupancy": curr_occ,
                "peak_occupancy": self.peak_occupancy,
                "max_occupancy": max_occ,
                "capacity_percentage": min(100, round((curr_occ / max(1, max_occ)) * 100, 1)),
                "is_full": curr_occ >= max_occ,
                "fps": self.fps,
                "camera_source": self.config.get("camera_source", "0"),
                "is_synthetic": self.is_synthetic,
                "line_orientation": self.config.get("line_orientation", "horizontal"),
                "line_position": self.config.get("line_position", 0.5),
                "direction_normal": self.config.get("direction_normal", True),
                "last_crossing": {
                    "type": self.last_crossing_type,
                    "time": self.last_crossing_time
                }
            }

    def get_recent_events(self):
        with self.lock:
            return list(self.tracker.events)[-30:]
