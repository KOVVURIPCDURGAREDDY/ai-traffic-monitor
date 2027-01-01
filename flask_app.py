"""
AI Traffic Monitor - Flask Web App
====================================
Streams YOLOv8 vehicle detection via browser.
Supports demo video and webcam modes.
"""

import cv2
import os
import time
import threading
import numpy as np
from collections import defaultdict
from flask import Flask, Response, render_template, request, jsonify
from ultralytics import YOLO

app = Flask(__name__)

# ─────────────────────────────────────────────
# GLOBALS
# ─────────────────────────────────────────────
model = None
current_source = None
cap = None
lock = threading.Lock()
latest_stats = {"total": 0, "congestion": "🟢 LOW", "signal_time": 10, "counts": {}}

VEHICLE_CLASSES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

DEMO_VIDEO = "traffic.mp4"
STREAM_WIDTH = 640            # resize frame before inference
MOTO_CONF = 0.10              # low threshold for motorcycles


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def get_signal_timing(count):
    if count == 0:
        return 10, "🟢 LOW"
    elif count <= 5:
        return 20, "🟡 MODERATE"
    elif count <= 15:
        return 40, "🟠 HIGH"
    else:
        return 60, "🔴 HEAVY"


def draw_dashboard(frame, counts, total, signal_time, congestion):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (280, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.putText(frame, "AI TRAFFIC MONITOR", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.line(frame, (10, 40), (270, 40), (0, 255, 255), 1)

    y = 70
    colors = {"Car": (0, 200, 255), "Motorcycle": (0, 255, 150),
              "Bus": (255, 180, 0), "Truck": (255, 80, 80)}
    for label, count in counts.items():
        cv2.putText(frame, f"{label}s : {count}", (15, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, colors.get(label, (255, 255, 255)), 1)
        y += 28

    cv2.line(frame, (10, y), (270, y), (100, 100, 100), 1)
    y += 20
    cv2.putText(frame, f"Total Vehicles: {total}", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    y += 35
    cv2.putText(frame, f"Congestion:", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    y += 25
    cv2.putText(frame, congestion, (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 100), 2)
    y += 35
    cv2.putText(frame, f"Signal Time:", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    y += 25
    cv2.putText(frame, f"{signal_time} seconds", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    cv2.putText(frame, time.strftime("%H:%M:%S"), (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    return frame


def generate_frames(source, speed=1.0):
    global cap, latest_stats
    cap = cv2.VideoCapture(source)

    is_video_file = isinstance(source, str)

    # Use slower default speed for uploaded videos to catch fast bikes
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    target_fps = min(video_fps * speed, video_fps)  # never exceed original fps
    frame_delay = 1.0 / max(target_fps, 1)

    frame_idx = 0
    last_counts = {v: 0 for v in VEHICLE_CLASSES.values()}
    last_boxes = []

    while True:
        t_start = time.time()

        with lock:
            ret, frame = cap.read()
            if not ret:
                if is_video_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                if not ret:
                    break

        h, w = frame.shape[:2]
        scale = STREAM_WIDTH / w
        frame = cv2.resize(frame, (STREAM_WIDTH, int(h * scale)))

        frame_idx += 1
        # Always process every frame for uploaded video for better detection
        results = model(frame, conf=0.10, verbose=False, imgsz=640)[0]
        counts = defaultdict(int)
        last_boxes = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in VEHICLE_CLASSES:  # strictly ignore all non-vehicle classes
                continue
            conf_val = float(box.conf[0])
            if cls_id == 3 and conf_val < MOTO_CONF:   # motorcycle — very sensitive
                continue
            if cls_id != 3 and conf_val < 0.25:         # other vehicles — normal threshold
                continue
            label = VEHICLE_CLASSES[cls_id]
            counts[label] += 1
            last_boxes.append((box.xyxy[0], conf_val, label))

        for v in VEHICLE_CLASSES.values():
            if v not in counts:
                counts[v] = 0
        last_counts = dict(counts)

        total = sum(counts.values())
        signal_time, congestion = get_signal_timing(total)
        latest_stats = {"total": total, "congestion": congestion,
                        "signal_time": signal_time, "counts": last_counts}

        for xyxy, conf, label in last_boxes:
            x1, y1, x2, y2 = map(int, xyxy)
            color = (0, 255, 150) if label == "Motorcycle" else (0, 200, 100)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {conf:.0%}", (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        frame = draw_dashboard(frame, last_counts, total, signal_time, congestion)

        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

        # Enforce correct playback speed
        elapsed = time.time() - t_start
        sleep_time = frame_delay - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    source = request.args.get("source", "demo")
    speed = float(request.args.get("speed", 1.0))
    if source == "demo":
        src = DEMO_VIDEO
    elif source == "upload":
        src = app.config.get("UPLOADED_VIDEO", DEMO_VIDEO)
    else:
        src = DEMO_VIDEO
    return Response(generate_frames(src, speed=speed),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/upload_video", methods=["POST"])
def upload_video():
    if "video" not in request.files:
        return jsonify({"error": "No file"}), 400
    f = request.files["video"]
    save_path = os.path.join("uploads", f.filename)
    os.makedirs("uploads", exist_ok=True)
    f.save(save_path)
    app.config["UPLOADED_VIDEO"] = save_path
    return jsonify({"status": "ok", "filename": f.filename})


@app.route("/webcam_feed", methods=["POST"])
def webcam_feed():
    """Receive a frame from browser webcam, run detection, return annotated JPEG."""
    data = request.get_data()
    np_arr = np.frombuffer(data, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        return b"", 400

    results = model(frame, conf=0.10, verbose=False, imgsz=640)[0]
    counts = defaultdict(int)
    for box in results.boxes:
        cls_id = int(box.cls[0])
        if cls_id not in VEHICLE_CLASSES:
            continue
        conf_val = float(box.conf[0])
        if cls_id == 3 and conf_val < 0.10:
            continue
        if cls_id != 3 and conf_val < 0.25:
            continue
        label = VEHICLE_CLASSES[cls_id]
        counts[label] += 1
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = (0, 255, 150) if cls_id == 3 else (0, 200, 100)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{label} {conf_val:.0%}", (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    for v in VEHICLE_CLASSES.values():
        if v not in counts:
            counts[v] = 0

    total = sum(counts.values())
    signal_time, congestion = get_signal_timing(total)
    global latest_stats
    latest_stats = {"total": total, "congestion": congestion,
                    "signal_time": signal_time, "counts": dict(counts)}

    frame = draw_dashboard(frame, counts, total, signal_time, congestion)
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return Response(buffer.tobytes(), mimetype="image/jpeg")


@app.route("/stats")
def stats():
    return jsonify(latest_stats)


# ─────────────────────────────────────────────
# STARTUP
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("🚦 Loading YOLOv8 model...")
    # Auto-download model if not present
    if not os.path.exists("yolov8n.pt"):
        print("📥 Downloading yolov8n.pt...")
    model = YOLO("yolov8n.pt")
    print("✅ Model loaded! Starting server...\n")
    try:
        from werkzeug.serving import make_ssl_devcert
        make_ssl_devcert("ssl_cert", host="localhost")
        app.run(debug=False, host="0.0.0.0", port=5000, ssl_context=("ssl_cert.crt", "ssl_cert.key"))
    except Exception:
        app.run(debug=False, host="0.0.0.0", port=5000, ssl_context="adhoc")
