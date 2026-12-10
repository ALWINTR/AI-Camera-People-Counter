import math
import time
from collections import deque

class TrackedPerson:
    def __init__(self, track_id, centroid, bbox):
        self.track_id = track_id
        self.centroid = centroid  # (x, y)
        self.bbox = bbox          # (x1, y1, x2, y2)
        self.history = deque(maxlen=30)
        self.history.append(centroid)
        self.last_seen = time.time()
        self.initial_side = None   # -1 (side A), 0 (near line), +1 (side B)
        self.current_side = None
        self.counted = False
        self.counted_type = None   # 'IN' or 'OUT'
        self.counted_timestamp = None

    def update(self, centroid, bbox):
        self.centroid = centroid
        self.bbox = bbox
        self.history.append(centroid)
        self.last_seen = time.time()

class PeopleTracker:
    def __init__(self, line_orientation="horizontal", line_ratio=0.5, direction_normal=True, buffer_pixels=15):
        self.line_orientation = line_orientation  # "horizontal" or "vertical"
        self.line_ratio = line_ratio
        self.direction_normal = direction_normal
        self.buffer_pixels = buffer_pixels
        self.tracks = {}  # track_id -> TrackedPerson
        self.total_in = 0
        self.total_out = 0
        self.events = []  # list of dicts: {time, type, track_id, occupancy}
        self.max_history_events = 200

    def update_settings(self, line_orientation, line_ratio, direction_normal):
        self.line_orientation = line_orientation
        self.line_ratio = line_ratio
        self.direction_normal = direction_normal

    def get_line_coord(self, frame_shape):
        h, w = frame_shape[:2]
        if self.line_orientation == "horizontal":
            return int(h * self.line_ratio)
        else:
            return int(w * self.line_ratio)

    def determine_side(self, centroid, line_coord):
        """
        Returns -1 if significantly on Side A (above/left of line buffer),
        +1 if significantly on Side B (below/right of line buffer),
        0 if within buffer strip.
        """
        pos = centroid[1] if self.line_orientation == "horizontal" else centroid[0]
        if pos < line_coord - self.buffer_pixels:
            return -1
        elif pos > line_coord + self.buffer_pixels:
            return 1
        return 0

    def process_tracks(self, detections, frame_shape):
        """
        detections: list of dicts: {'id': int, 'bbox': (x1, y1, x2, y2), 'conf': float}
        Returns: list of new events triggered in this frame
        """
        current_time = time.time()
        line_coord = self.get_line_coord(frame_shape)
        new_events = []
        active_ids = set()

        for det in detections:
            tid = det['id']
            bbox = det['bbox']
            x1, y1, x2, y2 = bbox
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            centroid = (cx, cy)
            active_ids.add(tid)

            if tid not in self.tracks:
                person = TrackedPerson(tid, centroid, bbox)
                side = self.determine_side(centroid, line_coord)
                person.initial_side = side
                person.current_side = side
                self.tracks[tid] = person
            else:
                person = self.tracks[tid]
                person.update(centroid, bbox)
                new_side = self.determine_side(centroid, line_coord)

                # Initialize initial_side if it was in buffer originally
                if person.initial_side == 0 and new_side != 0:
                    person.initial_side = new_side

                # Check for crossing condition
                # Side transition from -1 -> 1 or 1 -> -1
                if not person.counted and person.initial_side != 0 and new_side != 0:
                    if person.initial_side == -1 and new_side == 1:
                        # Crossed from Side A to Side B (e.g. Top to Bottom, or Left to Right)
                        event_type = "IN" if self.direction_normal else "OUT"
                        self._record_crossing(person, event_type, current_time, new_events)
                    elif person.initial_side == 1 and new_side == -1:
                        # Crossed from Side B to Side A (e.g. Bottom to Top, or Right to Left)
                        event_type = "OUT" if self.direction_normal else "IN"
                        self._record_crossing(person, event_type, current_time, new_events)

                person.current_side = new_side

        # Clean up old tracks unseen for > 3.0 seconds
        stale_ids = [tid for tid, p in self.tracks.items() if current_time - p.last_seen > 3.0]
        for tid in stale_ids:
            del self.tracks[tid]

        return new_events

    def _record_crossing(self, person, event_type, timestamp, new_events):
        person.counted = True
        person.counted_type = event_type
        person.counted_timestamp = timestamp

        if event_type == "IN":
            self.total_in += 1
        elif event_type == "OUT":
            self.total_out += 1

        occupancy = max(0, self.total_in - self.total_out)
        time_str = time.strftime("%H:%M:%S", time.localtime(timestamp))

        event_data = {
            "timestamp": time_str,
            "raw_time": timestamp,
            "type": event_type,
            "track_id": person.track_id,
            "occupancy": occupancy
        }
        self.events.append(event_data)
        if len(self.events) > self.max_history_events:
            self.events.pop(0)

        new_events.append(event_data)

    def reset_counts(self):
        self.total_in = 0
        self.total_out = 0
        self.events.clear()
        for p in self.tracks.values():
            p.counted = False
            p.counted_type = None

    @property
    def current_occupancy(self):
        return max(0, self.total_in - self.total_out)
