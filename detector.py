import cv2
import numpy as np

class BaseDetector:
    def detect_and_track(self, frame, conf_thresh=0.45):
        """
        Takes a BGR frame and returns a list of detections:
        [
            {'id': int, 'bbox': (x1, y1, x2, y2), 'conf': float},
            ...
        ]
        """
        raise NotImplementedError

class YOLOv8Detector(BaseDetector):
    def __init__(self, model_name="yolov8n.pt"):
        from ultralytics import YOLO
        print(f"[Detector] Loading YOLOv8 model: {model_name}...")
        self.model = YOLO(model_name)
        print("[Detector] YOLOv8 model loaded successfully.")

    def detect_and_track(self, frame, conf_thresh=0.45):
        detections = []
        try:
            # Class 0 is person in COCO dataset
            results = self.model.track(
                frame,
                persist=True,
                classes=[0],
                conf=conf_thresh,
                verbose=False,
                tracker="bytetrack.yaml"
            )
            
            if results and len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                for box in boxes:
                    if box.id is None:
                        continue
                    tid = int(box.id[0])
                    xyxy = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = map(int, xyxy)
                    conf = float(box.conf[0].cpu().numpy())
                    detections.append({
                        'id': tid,
                        'bbox': (x1, y1, x2, y2),
                        'conf': conf
                    })
        except Exception as e:
            try:
                results = self.model(frame, classes=[0], conf=conf_thresh, verbose=False)
                if results and len(results) > 0 and results[0].boxes is not None:
                    for i, box in enumerate(results[0].boxes):
                        xyxy = box.xyxy[0].cpu().numpy()
                        x1, y1, x2, y2 = map(int, xyxy)
                        conf = float(box.conf[0].cpu().numpy())
                        detections.append({
                            'id': i + 1,
                            'bbox': (x1, y1, x2, y2),
                            'conf': conf
                        })
            except Exception:
                pass
        return detections

class SimpleCentroidTracker:
    def __init__(self, max_distance=60):
        self.next_id = 1
        self.objects = {}  # id -> centroid (cx, cy)
        self.disappeared = {}  # id -> consecutive frames disappeared
        self.max_distance = max_distance

    def update(self, rects):
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > 20:
                    del self.objects[object_id]
                    del self.disappeared[object_id]
            return []

        input_centroids = np.zeros((len(rects), 2), dtype="int")
        for i, (x1, y1, x2, y2) in enumerate(rects):
            input_centroids[i] = (int((x1 + x2) / 2), int((y1 + y2) / 2))

        if len(self.objects) == 0:
            results = []
            for i in range(len(input_centroids)):
                oid = self.next_id
                self.next_id += 1
                self.objects[oid] = input_centroids[i]
                self.disappeared[oid] = 0
                results.append({'id': oid, 'bbox': rects[i], 'conf': 0.8})
            return results

        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())

        # Compute Euclidean distance between each existing centroid and new input centroid
        D = np.linalg.norm(np.array(object_centroids)[:, np.newaxis] - input_centroids, axis=2)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        assigned_rows = set()
        assigned_cols = set()
        results = []

        for row, col in zip(rows, cols):
            if row in assigned_rows or col in assigned_cols:
                continue
            if D[row, col] > self.max_distance:
                continue

            oid = object_ids[row]
            self.objects[oid] = input_centroids[col]
            self.disappeared[oid] = 0
            assigned_rows.add(row)
            assigned_cols.add(col)
            results.append({'id': oid, 'bbox': rects[col], 'conf': 0.8})

        unassigned_rows = set(range(D.shape[0])) - assigned_rows
        for row in unassigned_rows:
            oid = object_ids[row]
            self.disappeared[oid] += 1
            if self.disappeared[oid] > 20:
                del self.objects[oid]
                del self.disappeared[oid]

        unassigned_cols = set(range(D.shape[1])) - assigned_cols
        for col in unassigned_cols:
            oid = self.next_id
            self.next_id += 1
            self.objects[oid] = input_centroids[col]
            self.disappeared[oid] = 0
            results.append({'id': oid, 'bbox': rects[col], 'conf': 0.8})

        return results

class OpenCVHOGDetector(BaseDetector):
    def __init__(self):
        print("[Detector] Initializing OpenCV HOG Person Detector...")
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.tracker = SimpleCentroidTracker()

    def detect_and_track(self, frame, conf_thresh=0.45):
        # Resize frame slightly for speed if too large
        h, w = frame.shape[:2]
        scale = 1.0
        if w > 640:
            scale = 640.0 / w
            resized = cv2.resize(frame, (640, int(h * scale)))
        else:
            resized = frame

        boxes, weights = self.hog.detectMultiScale(
            resized,
            winStride=(8, 8),
            padding=(4, 4),
            scale=1.05
        )

        rects = []
        for i, (x, y, bw, bh) in enumerate(boxes):
            if len(weights) > i and weights[i] < (conf_thresh * 0.5):
                continue
            # Rescale back to original coords
            x1 = int(x / scale)
            y1 = int(y / scale)
            x2 = int((x + bw) / scale)
            y2 = int((y + bh) / scale)
            rects.append((x1, y1, x2, y2))

        tracked = self.tracker.update(rects)
        return tracked

def create_detector(model_name="yolov8n.pt"):
    try:
        import ultralytics
        return YOLOv8Detector(model_name)
    except Exception as e:
        print(f"[Detector] Ultralytics/Torch unavailable or failed: {e}")
        print("[Detector] Falling back to OpenCV HOG Detector.")
        return OpenCVHOGDetector()
