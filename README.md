# 🚦 AI Traffic Monitor

Real-time vehicle detection and smart signal timing using YOLOv8 and Flask.

## 🎯 Features

- 🎥 **Demo Video** — Watch live vehicle detection on a sample traffic video
- 📂 **Upload Video** — Upload your own traffic video for detection
- 📷 **Live Webcam** — Real-time detection using your device's camera
- 📊 **Smart Signal Timing** — Automatically suggests green light duration based on congestion
- 🏍️ **Detects** Cars, Motorcycles, Buses, Trucks

## 🖥️ Demo

![AI Traffic Monitor](https://img.shields.io/badge/YOLOv8-Powered-blue) ![Flask](https://img.shields.io/badge/Flask-Web%20App-green) ![Python](https://img.shields.io/badge/Python-3.10-yellow)

## 🚀 Run Locally

```bash
# Clone the repo
git clone https://github.com/KOVVURIPCDURGAREDDY/ai-traffic-monitor.git
cd ai-traffic-monitor

# Install dependencies
pip install -r requirements.txt

# Run the app
python flask_app.py
```

Then open **https://localhost:5000** in your browser.

> ⚠️ Use `https://` not `http://` — required for webcam access.
> Browser will show a security warning → click **Advanced → Proceed to localhost**

## 🧠 How It Works

1. YOLOv8 detects vehicles frame by frame
2. Counts Cars, Motorcycles, Buses, Trucks
3. Based on total vehicle count, suggests signal timing:

| Vehicles | Signal Time | Congestion |
|---|---|---|
| 0 | 10s | 🟢 LOW |
| 1-5 | 20s | 🟡 MODERATE |
| 6-15 | 40s | 🟠 HIGH |
| 16+ | 60s | 🔴 HEAVY |

## 🛠️ Tech Stack

- [YOLOv8](https://github.com/ultralytics/ultralytics) — Object Detection
- [Flask](https://flask.palletsprojects.com/) — Web Framework
- [OpenCV](https://opencv.org/) — Video Processing
- HTML/CSS/JavaScript — Frontend

## 📁 Project Structure

```
ai-traffic-monitor/
├── app.py              # Original desktop app
├── flask_app.py        # Flask web app
├── templates/
│   └── index.html      # Web UI
├── requirements.txt
├── render.yaml         # Render deployment config
└── .gitignore
```

## 👤 Author

**KOVVURI PC DURGA REDDY**  
AI Tools for Traffic & Transportation
