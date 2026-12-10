import cv2
import numpy as np
import os

def create_sample_video(output_path="sample_corridor.mp4", duration_sec=15, fps=25):
    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    total_frames = duration_sec * fps
    print(f"[Generator] Generating {total_frames} frames to {output_path}...")

    # Simulated pedestrians
    people = [
        {"x": 220, "y": -40, "vy": 3.2, "color": (190, 210, 230), "size": 36},
        {"x": 420, "y": height + 40, "vy": -2.8, "color": (160, 220, 180), "size": 38},
        {"x": 310, "y": -120, "vy": 3.6, "color": (210, 190, 230), "size": 35},
        {"x": 180, "y": height + 180, "vy": -3.0, "color": (230, 200, 170), "size": 40},
        {"x": 460, "y": -220, "vy": 3.0, "color": (180, 230, 230), "size": 37},
    ]

    for frame_idx in range(total_frames):
        # Background: Modern hallway / floor
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (35, 32, 30)

        # Floor tiles
        for y in range(0, height, 40):
            cv2.line(frame, (0, y), (width, y), (48, 44, 40), 1)
        for x in range(0, width, 40):
            cv2.line(frame, (x, 0), (x, height), (48, 44, 40), 1)

        # Draw people
        for p in people:
            p["y"] += p["vy"]
            x, y, s = int(p["x"]), int(p["y"]), p["size"]

            # Head
            head_y = y - int(s * 0.7)
            head_r = int(s * 0.28)
            cv2.circle(frame, (x, head_y), head_r, p["color"], -1)

            # Torso
            bw = int(s * 0.45)
            bh = int(s * 0.85)
            cv2.rectangle(frame, (x - bw, y - bh // 2), (x + bw, y + bh // 2), p["color"], -1)

            # Legs
            leg_offset = int(np.sin(frame_idx * 0.3) * 6)
            cv2.line(frame, (x - bw // 2, y + bh // 2), (x - bw // 2 + leg_offset, y + bh + 10), p["color"], 4)
            cv2.line(frame, (x + bw // 2, y + bh // 2), (x + bw // 2 - leg_offset, y + bh + 10), p["color"], 4)

        out.write(frame)

    out.release()
    print(f"[Generator] Done! Video saved at: {os.path.abspath(output_path)}")

if __name__ == "__main__":
    create_sample_video()
