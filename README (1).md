# 🚧 Obstacle Detection + NLP Description

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?style=flat-square&logo=pytorch)
![Gradio](https://img.shields.io/badge/Gradio-UI-green?style=flat-square)
![SQLite](https://img.shields.io/badge/SQLite-Database-lightblue?style=flat-square&logo=sqlite)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

A real-time obstacle detection system that uses **YOLOv8** (fine-tuned via transfer learning) to detect 25 classes of obstacles in public spaces, then applies **NLP logic** to generate natural English scene descriptions and danger assessments.

---

## 📸 Demo

| 🟢 SAFE | 🟡 CAUTION | 🔴 DANGER |
|:---:|:---:|:---:|
| Empty road, no obstacles | Person or single obstacle detected | Vehicle close by or multiple vehicles |
| *"No obstacles detected. The path appears clear."* | *"A Person directly ahead (nearby)."* | *"Stop immediately — a vehicle is very close."* |

---

## ✨ Features

- **Real-time obstacle detection** using YOLOv8m fine-tuned on 5,000 street images
- **25 obstacle classes** — cars, bikes, trucks, motorcycles, persons, stairs, traffic cones, benches, and more
- **NLP scene description** — converts raw detections into natural English sentences
- **3-level danger assessment** — SAFE 🟢 / CAUTION 🟡 / DANGER 🔴
- **Spatial awareness** — detects position (left / ahead / right) and distance (very close / nearby / moderate / far)
- **SQL logging** — every detection event logged to a database with timestamp and danger level
- **Gradio web UI** — clean interface with confidence threshold slider and session summary

---

## 🧠 How It Works

```
Input Image
     │
     ▼
YOLOv8m (fine-tuned)
     │
     ▼
parse_detections()  ──→  label + confidence + distance + position
     │
     ▼
describe_scene()    ──→  natural description + danger level + advice
     │
     ├──→  Gradio UI  (annotated image + text outputs)
     │
     └──→  SQL Database  (timestamp, objects, danger level)
```

---

## 🗂️ Project Structure

```
obstacle_nlp/
├── app.py            # Gradio UI — entry point
├── pipeline.py       # Full inference pipeline
├── nlp.py            # Scene description + danger logic
├── database.py       # SQL logging with SQLAlchemy
├── best.pt           # Fine-tuned YOLOv8 weights
└── requirements.txt
```

---

## 🏷️ Detected Classes (25)

| Category | Classes |
|---|---|
| 🚗 Vehicles (DANGER) | Car, Bike, Motorcycle, Truck, Bus |
| 🚶 People & Animals | Person, Dog |
| 🚧 Street Furniture | Traffic Cone, Guard rail, Bench, Chair, Stairs |
| 🌳 Environment | Tree, Building, Road, Manhole, Electrical Pole |
| 🪧 Signage | Traffic sign, Pedestrian crosswalk, Electrical Box |
| 🗑️ Objects | Dustbin, Fire hydrant, Plant Pot, Traffic Barrel, Bicycle Rack |

---

## 📊 Model Performance

Trained on **ROD Dataset** (Real-Time Obstacle Detection) — 5,000 image subset  
Base model: `yolov8m.pt` | Transfer learning with `freeze=10`

| Metric | Score |
|---|---|
| **mAP50** | 88.9% |
| **Precision** | 83.4% |
| **Recall** | 83.2% |
| Training Time | ~1.5 hours on Kaggle T4 GPU |

**Per-class highlights:**

| Class | mAP50 | Precision |
|---|---|---|
| Bike | 91.8% | 96.4% |
| Car | 88.4% | 87.6% |
| Person | 81.0% | 84.1% |
| Stairs | 84.9% | 79.6% |

---

## ⚙️ NLP Logic

The NLP module requires **no external model** — pure Python logic that converts detections into language:

**Distance estimation** (from bounding box size):
```
box_area / frame_area > 0.08  →  "very close"
box_area / frame_area > 0.03  →  "nearby"
box_area / frame_area > 0.01  →  "at moderate distance"
otherwise                      →  "far away"
```

**Danger scoring:**
```
Vehicle (very close or nearby)     →  🔴 DANGER
2+ vehicles detected               →  🔴 DANGER
Vehicle + close person             →  🔴 DANGER
Any vehicle detected               →  🟡 CAUTION
Person/obstacle close              →  🟡 CAUTION
Any caution-class object           →  🟡 CAUTION
Nothing significant                →  🟢 SAFE
```

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/obstacle-detection-nlp.git
cd obstacle-detection-nlp
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add your trained weights
Place your `best.pt` file in the project root directory.  
*(Or train your own — see Training section below)*

### 4. Run the app
```bash
python app.py
```

Open `http://localhost:7860` in your browser.

---

## 📦 Requirements

```
ultralytics
gradio
sqlalchemy
pandas
numpy
pillow
```

---

## 🏋️ Training Your Own Model

The model was trained on Kaggle using the [ROD Obstacle Detection Dataset](https://www.kaggle.com/datasets/abtinzandi/obstacle-detection-dataset).

**Key training config:**
```python
model = YOLO('yolov8m.pt')
model.train(
    data    = 'subset.yaml',
    epochs  = 50,
    imgsz   = 640,
    batch   = 16,
    lr0     = 0.001,
    freeze  = 10,        # transfer learning
    patience= 15,
    augment = True,
)
```

Full training notebook available in the repo: `obstacle_kaggle.ipynb`

---

## 🗄️ SQL Logging

Every detection is logged to a local SQLite database (`detections.db`):

```sql
SELECT danger_level, COUNT(*) as count
FROM detections
GROUP BY danger_level;
```

Switch to PostgreSQL by changing one line in `database.py`:
```python
engine = create_engine('postgresql://user:password@localhost/obstacle_db')
```

---

## 🔮 Future Improvements

- [ ] Real-time webcam / video stream support
- [ ] GPS tagging for outdoor deployments
- [ ] Export detection reports as PDF
- [ ] REST API with FastAPI
- [ ] Fine-tune on local Pakistani street data (Rawalpindi/Islamabad)
- [ ] Mobile deployment with ONNX export

---

## 📁 Dataset

**ROD Dataset — Real-Time Obstacle Detection**
- 24,326 annotated images | 40,195 bounding boxes
- 25 obstacle categories
- Standard YOLO Darknet TXT format
- Source: Amirkabir University of Technology, Tehran
- [Kaggle Link](https://www.kaggle.com/datasets/abtinzandi/obstacle-detection-dataset)

---

## 🙌 Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [ROD Dataset — Abtin Zandi et al.](https://www.kaggle.com/datasets/abtinzandi/obstacle-detection-dataset)
- [Gradio](https://gradio.app/)
- Inspired by real-world assistive technology use cases for visually impaired individuals

---

## 📄 License

This project is licensed under the MIT License.

---

> Built with ❤️ | Computer Vision + NLP | YOLOv8 · PyTorch · Gradio · SQLAlchemy
