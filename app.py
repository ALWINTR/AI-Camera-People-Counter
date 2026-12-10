import os
import time
from flask import Flask, render_template, Response, jsonify, request, send_file
from werkzeug.utils import secure_filename
from counter_engine import PeopleCounterEngine

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Instantiate and start the video processing engine
engine = PeopleCounterEngine()
engine.start()

def gen_frames():
    """Video streaming generator function."""
    while True:
        frame_bytes = engine.get_jpeg_frame()
        if frame_bytes is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        else:
            time.sleep(0.04)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/stats')
def api_stats():
    return jsonify(engine.get_stats())

@app.route('/api/events')
def api_events():
    return jsonify({
        "events": engine.get_recent_events(),
        "stats": engine.get_stats()
    })

@app.route('/api/config', methods=['GET', 'POST'])
def api_config():
    if request.method == 'POST':
        data = request.json or {}
        line_orientation = data.get('line_orientation')
        line_position = data.get('line_position')
        direction_normal = data.get('direction_normal')
        max_occupancy = data.get('max_occupancy')
        engine.update_config(
            line_orientation=line_orientation,
            line_position=line_position,
            direction_normal=direction_normal,
            max_occupancy=max_occupancy
        )
        return jsonify({"status": "success", "config": engine.config})
    return jsonify(engine.config)

@app.route('/api/camera', methods=['POST'])
def api_camera():
    data = request.json or {}
    source = data.get('source', '0')
    engine.restart_camera(source)
    return jsonify({"status": "success", "camera_source": source})

@app.route('/api/upload', methods=['POST'])
def api_upload():
    if 'video' not in request.files:
        return jsonify({"status": "error", "message": "No file uploaded"}), 400
    file = request.files['video']
    if file.filename == '':
        return jsonify({"status": "error", "message": "No file selected"}), 400
    
    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(save_path)
    
    # Switch camera source to this video file
    engine.restart_camera(save_path)
    return jsonify({"status": "success", "file_path": save_path})

@app.route('/api/reset', methods=['POST'])
def api_reset():
    engine.reset_stats()
    return jsonify({"status": "success"})

@app.route('/api/export')
def api_export():
    if os.path.exists(engine.csv_path):
        return send_file(engine.csv_path, as_attachment=True, download_name="people_counter_logs.csv")
    return jsonify({"status": "error", "message": "No log file found"}), 404

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5055))
    try:
        print(f"\n[App] Smart People Counter running at: http://localhost:{port}")
        app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
    finally:
        engine.stop()
