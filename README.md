# 🚦 Python Multi-Object Traffic Analytics (YOLOv8 + ByteTrack)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?logo=yolo&logoColor=black)
![ByteTrack](https://img.shields.io/badge/Tracker-ByteTrack-green)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)

An engineering **Computer Vision Pipeline** in Python designed for automated bidirectional vehicle counting, heuristic classification refinement, and real-time traffic congestion detection from video streams. The system is engineered to ensure tracking stability under challenging conditions (occlusions, fast-moving motorcycles, varying camera perspectives) while supporting multi-lane bidirectional traffic.

---

## 📸 System Demonstration (Test Scenarios)

The pipeline was validated across two distinct road infrastructure environments — **bidirectional urban traffic** (featuring a dedicated bus lane and high vehicle density) and **multi-lane highway traffic**:

### Scenario 1: Urban Infrastructure (Bidirectional Traffic)
<img width="2560" height="1236" alt="91056b1a-5d37-4270-baab-0cb5d9c4fa8b" src="https://github.com/user-attachments/assets/3c70326c-a946-4515-b7be-e4a1cc28357b" />

*Traffic jam detection across lanes, accurate distinction between a delivery van (white Sprinter in the foreground) and a city bus, and motorcycle tracking near the counting line.*

### Scenario 2: Highway / Expressway
<img width="2551" height="1322" alt="6095b5b5-95d6-4ea6-8e64-75c8333b02a3" src="https://github.com/user-attachments/assets/3b297f7e-eba6-477b-bd57-755ce5da52f6" />

*Multi-lane vehicle tracking in both directions with accurate classification of heavy trucks (semi-trailers) and passenger cars, plus a slowdown alert in the background.*

> **Visualization Legend:**  
> 🟩 **Green bounding box** — free-flowing vehicle  
> 🟥 **Red bounding box** — stationary vehicle / moving below the velocity threshold  
> 🟦 **Blue line** — virtual counting cross-section (`y = 0.60 * H`)

---

## 🛠️ Key System Features

- **Bidirectional Cross-Line Analysis:** Detects the centroid displacement vector (`cy`) in both directions (approaching and receding relative to the camera).
- **Heuristic Class Refinement (Geometry-Based):** Resolves misclassifications of large delivery vans (e.g., Mercedes Sprinter) as heavy trucks (`truck`) or buses (`bus`) by evaluating normalized bounding-box height ratios (`ratio_h`).
- **Anti-Ghosting & Duplicate Suppression:** Two-stage filtering utilizing a protection zone around the counting line (`Spawn Protection`) and a minimum track lifespan threshold (`Frame Age`).
- **Temporal Label Stabilization (Voting & Class Locking):** Majority-voting buffer over the last 20 frames combined with permanent class locking upon crossing the counting line.
- **Traffic Congestion Detection:** Real-time Euclidean displacement tracking across vehicles with automated congestion alert triggering.

---

## 🧠 Architecture & Processing Logic

The single-frame processing pipeline consists of 5 core stages:

### 1. Stream Initialization & Object Detection
- **Detector:** `yolov8l.pt` (*YOLOv8 Large*, confidence threshold `conf=0.25`) providing high detection sensitivity even for distant vehicles.
- **Video Source:** Direct 720p stream ingestion from YouTube (`cap_from_youtube`) or local video files via OpenCV.
- **Counting Cross-Section:** Virtual counting line dynamically positioned at `60%` of the frame height (`line_y = int(h * 0.60)`).

### 2. Multi-Object Tracking
- Powered by the **ByteTrack** algorithm (`tracker="bytetrack.yaml"` with `persist=True`), associating both high- and low-confidence detections to preserve `track_id` continuity during partial occlusions.

### 3. Track Stability Mechanisms (*Anti-Ghosting*)
To prevent double-counting the same vehicle (particularly fast motorcycles or objects near detection boundaries), two filters are enforced:
- **Spawn Protection (`dist_to_line < 40 px`):** If the tracker initializes a new `track_id` within $\pm 40$ pixels of the counting line, the object is initialized with `counted = True` and treated as a re-identified duplicate.
- **Frame Age Filter (`MIN_AGE = 4`):** A vehicle is eligible for counting only if it has been continuously tracked for more than 4 frames, filtering out transient single-frame detection artifacts.

### 4. Heuristic Class Refinement & Temporal Voting
Raw YOLO predictions are refined using the relative height of the bounding box ($ratio\_h = \frac{y_{max} - y_{min}}{H_{frame}}$):

| Base Class (YOLO) | Geometric Condition | Refined Class | Engineering Rationale |
| :--- | :--- | :--- | :--- |
| `truck` | `ratio_h < 0.33` | `van` (*Van / Delivery*) | Prevents delivery vans (e.g., Sprinter) from being misclassified as heavy semi-trucks. |
| `bus` | `ratio_h < 0.15` | `van` (*Van / Delivery*) | Corrects false bus classifications for smaller vehicles in the mid-to-far background. |
| `car` | `ratio_h > 0.30` | `van` (*Van / Delivery*) | Reclassifies large vans erroneously detected as standard passenger cars. |

- **Voting Buffer (`deque(maxlen=20)`):** Aggregates refined class predictions over the last 20 frames and selects the statistical mode (`Counter.most_common(1)`).
- **Class Locking (`locked_class`):** Once a vehicle crosses the counting line, its assigned category is locked for the remainder of its trajectory in the frame.

### 5. Traffic Congestion Detection Algorithm
- Analysis is restricted below the top `15%` of the frame (`cy > 0.15 * h`) to exclude distant horizon vehicles exhibiting near-zero perspective motion.
- Frame-to-frame centroid displacement is computed as $\Delta d = \sqrt{(x_t - x_{t-1})^2 + (y_t - y_{t-1})^2}$.
- Vehicles with displacement $\Delta d < 2.0\text{ px}$ are flagged as stationary (bounding box turns red).
- If **at least 3 vehicles** remain stationary continuously for more than **5 seconds** (`JAM_DURATION_THRESHOLD = 5.0 * fps`), the system triggers a global alert banner: **`WYKRYTO ZATOR / KOREK`** (with an automatic 30-second per-vehicle timeout reset to ignore parked cars).

---

## 📊 Vehicle Class Mapping

The system aggregates telemetry across 5 vehicle categories (mapped to Polish labels in the HUD overlay):

- 🚗 **Auto osobowe** (`car` — Passenger Car)
- 🚐 **Wan / Dostawczy** (`van` — Delivery Van after geometric refinement)
- 🚛 **Ciezarowka (TIR)** (`truck` — Heavy Truck / Semi-Trailer)
- 🚌 **Autobus** (`bus` — Bus)
- 🏍️ **Motocykl** (`motorcycle` — Motorcycle)

---

## ⚙️ Installation & Usage

### 1. Prerequisites
Requires **Python 3.10+** and a recommended NVIDIA GPU with **CUDA** support (falls back automatically to `cpu` if no GPU is detected).

### 2. Install Dependencies
```bash
git clone https://github.com/PChatys/Python-Multi-Object-Traffic-Analytics.git
cd Python-Multi-Object-Traffic-Analytics
pip install ultralytics opencv-python numpy torch cap-from-youtube lap
```

### 3. Run the Pipeline
```bash
python traffic_analysis.py
```

Upon completion (default: `total_frames = 2700`), the annotated output video with real-time telemetry overlays is saved as `Analiza_ruchu.mp4`.

---

## 🔧 Parameter Configuration

Key pipeline parameters can be customized directly in the configuration section of the script:

```python
youtube_url = 'https://www.youtube.com/watch?v=MNn9qKG2UFI'  # Video source (YouTube URL or local file path)
model = YOLO('yolov8l.pt')                                   # YOLO model weights (e.g., yolov8n.pt, yolov8m.pt, yolov8l.pt)
line_y = int(h * 0.60)                                       # Counting line vertical position (60% of frame height)
total_frames = 2700                                          # Number of frames to process
JAM_DURATION_THRESHOLD = 5.0 * fps                           # Stationary duration threshold to trigger jam alert [s]
```

## 🎓 Course Context

This project was developed as part of the **Głębokie uczenie maszynowe** (*Deep Learning*) course.
