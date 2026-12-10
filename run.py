import sys
import os
import webbrowser
import time
import socket

def find_free_port(start_port=5055, max_attempts=30):
    for p in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("0.0.0.0", p))
                return p
            except OSError:
                continue
    return start_port

def main():
    print("=" * 65)
    print("   AI SMART PEOPLE COUNTER & OCCUPANCY MONITOR")
    print("   Real-time Computer Vision & Entry/Exit Tracking")
    print("=" * 65)

    project_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_dir)

    print("\n[1/3] Checking environment...")
    try:
        import cv2
        print(f"      - OpenCV: {cv2.__version__}")
    except ImportError:
        print("      [!] OpenCV not installed. Run: pip install opencv-python")
        sys.exit(1)

    try:
        import flask
        print(f"      - Flask: {flask.__version__}")
    except ImportError:
        print("      [!] Flask not installed. Run: pip install flask")
        sys.exit(1)

    try:
        import ultralytics
        print("      - Ultralytics YOLOv8: Ready (Hardware-accelerated tracking)")
    except ImportError:
        print("      - Ultralytics YOLOv8: Fallback mode (OpenCV HOG detector)")

    print("\n[2/3] Checking sample video...")
    sample_video = os.path.join(project_dir, "sample_corridor.mp4")
    if not os.path.exists(sample_video):
        print("      Generating synthetic test video...")
        try:
            from generate_sample_video import create_sample_video
            create_sample_video(sample_video)
        except Exception as e:
            print(f"      Video generation skipped: {e}")
    else:
        print("      - sample_corridor.mp4: Ready")

    port = find_free_port(5055)
    os.environ["PORT"] = str(port)
    url = f"http://localhost:{port}"

    print("\n[3/3] Launching Web Application...")
    print("=" * 65)
    print(f"  -> DASHBOARD URL:  {url}")
    print(f"  -> VIDEO STREAM:   {url}/video_feed")
    print(f"  -> API STATS:      {url}/api/stats")
    print("=" * 65)
    print("  * Opening your default web browser...")
    print("  * Press Ctrl+C in this terminal window to stop the server.\n")

    def open_browser():
        time.sleep(1.8)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    import threading
    threading.Thread(target=open_browser, daemon=True).start()

    from app import app, engine
    try:
        app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
    finally:
        engine.stop()

if __name__ == "__main__":
    main()
