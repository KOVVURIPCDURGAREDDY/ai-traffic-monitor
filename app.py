"""
AI Traffic Monitor using YOLOv8
================================
Detects vehicles in real-time from webcam or video file,
counts them, and suggests smart signal timings.

Author: Your Name
Project: AI Tools for Traffic & Transportation
"""

import cv2
import time
import argparse
from collections import defaultdict
from ultralytics import YOLO

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
VEHICLE_CLASSES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

# Signal timing rules (seconds) based on vehicle count
def get_signal_timing(count):
    if count == 0:
        return 10, "🟢 LOW"
    elif count <= 5:
        return 20, "🟡 MODERATE"
    elif count <= 15:
        return 40, "🟠 HIGH"
    else:
        return 60, "🔴 HEAVY"


# ─────────────────────────────────────────────
# DRAW DASHBOARD ON FRAME
# ─────────────────────────────────────────────
def draw_dashboard(frame, counts, total, signal_time, congestion):
    h, w = frame.shape[:2]

    # Semi-transparent dark panel on the left
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (280, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Title
    cv2.putText(frame, "AI TRAFFIC MONITOR", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.line(frame, (10, 40), (270, 40), (0, 255, 255), 1)

    # Vehicle counts
    y = 70
    colors = {
        "Car": (0, 200, 255),
        "Motorcycle": (0, 255, 150),
        "Bus": (255, 180, 0),
        "Truck": (255, 80, 80),
    }
    for label, count in counts.items():
        color = colors.get(label, (255, 255, 255))
        cv2.putText(frame, f"{label}s : {count}", (15, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        y += 28

    cv2.line(frame, (10, y), (270, y), (100, 100, 100), 1)
    y += 20

    # Total
    cv2.putText(frame, f"Total Vehicles: {total}", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    y += 35

    # Congestion level
    cv2.putText(frame, f"Congestion:", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    y += 25
    cv2.putText(frame, congestion, (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 100), 2)
    y += 35

    # Signal time
    cv2.putText(frame, f"Signal Time:", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    y += 25
    cv2.putText(frame, f"{signal_time} seconds", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

    # Timestamp
    ts = time.strftime("%H:%M:%S")
    cv2.putText(frame, ts, (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    return frame


# ─────────────────────────────────────────────
# MAIN DETECTION LOOP
# ─────────────────────────────────────────────
def run(source=0, model_path="yolov8n.pt", confidence=0.4):
    print("\n🚦 Loading YOLOv8 model...")
    model = YOLO(model_path)
    print("✅ Model loaded!\n")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"❌ Could not open source: {source}")
        return

    print("📹 Starting traffic detection... Press 'Q' to quit.\n")

    frame_count = 0
    fps_start = time.time()
    fps = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️  End of video or camera disconnected.")
            break

        frame_count += 1

        # Run YOLO detection
        results = model(frame, conf=confidence, verbose=False)[0]

        # Count detected vehicles
        counts = defaultdict(int)
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id in VEHICLE_CLASSES:
                label = VEHICLE_CLASSES[cls_id]
                counts[label] += 1

                # Draw bounding box
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                color = (0, 200, 100)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} {conf:.0%}", (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        # Ensure all vehicle types appear even if 0
        for v in VEHICLE_CLASSES.values():
            if v not in counts:
                counts[v] = 0

        total = sum(counts.values())
        signal_time, congestion = get_signal_timing(total)

        # FPS calculation
        if frame_count % 10 == 0:
            fps = 10 / (time.time() - fps_start)
            fps_start = time.time()

        # Draw dashboard
        frame = draw_dashboard(frame, counts, total, signal_time, congestion)

        # FPS display (top right)
        cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 110, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

        cv2.imshow("🚦 AI Traffic Monitor - YOLOv8", frame)

        # Print stats to terminal
        if frame_count % 30 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] Vehicles: {total} | "
                  f"Congestion: {congestion} | Signal: {signal_time}s")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n🛑 Stopped by user.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print("✅ Traffic monitor closed.")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Traffic Monitor using YOLOv8")
    parser.add_argument(
        "--source", default=0,
        help="Video source: 0 for webcam, or path to video file (e.g. traffic.mp4)"
    )
    parser.add_argument(
        "--model", default="yolov8n.pt",
        help="YOLOv8 model: yolov8n.pt (fast) or yolov8s.pt (accurate)"
    )
    parser.add_argument(
        "--conf", type=float, default=0.4,
        help="Detection confidence threshold (0.0 to 1.0)"
    )
    args = parser.parse_args()

    # If source is a digit string, convert to int (webcam index)
    source = int(args.source) if str(args.source).isdigit() else args.source

    run(source=source, model_path=args.model, confidence=args.conf)