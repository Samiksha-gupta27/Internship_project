# Real-Time Traffic Video Analytics and Incident Detection

## Overview
This project implements a **real-time traffic monitoring and incident detection system** using **YOLOv8** for object detection and **DeepSORT** for multi-object tracking. The system analyzes traffic video streams or live camera feeds to detect vehicles, track their movement, count vehicles per class, and identify traffic incidents like jams or accidents.

The project is designed for **smart city applications**, traffic management, and research in intelligent transportation systems.

---

## Problem Statement
Traffic congestion and accidents are major urban challenges. Traditional traffic monitoring systems rely on manual observation or expensive hardware. The goal of this project is to develop a **cost-effective, automated solution** that:  
- Detects and classifies vehicles in real-time.  
- Tracks individual vehicles across video frames.  
- Provides per-class vehicle counts and analytics.  
- Alerts traffic operators to unusual events or incidents.

---

## Key Features
- **Multi-Class Vehicle Detection:** Detects cars, buses, trucks, motorcycles, scooters, autorickshaws, tempos, and more.  
- **Real-Time Tracking:** Assigns unique IDs to each vehicle across frames using DeepSORT.  
- **Vehicle Counting:** Maintains cumulative counts and timestamps per vehicle type.  
- **Incident Detection:** Flags traffic jams or unusual stoppages based on vehicle speed and density.  
- **Dashboard Visualization:** Streamlit app displays live video, bounding boxes, vehicle IDs, and analytics.  
- **Multiple Input Sources:** Webcam, local videos, or uploaded files.

---

## Methodology

### 1. Dataset
- **DATS_2022** dataset: Traffic videos and annotated frames.  
- Classes include: `car, bus, truck, autorickshaw, motorcycle, scooter, tempo`, and others.  
- Annotations are in Pascal VOC XML format.

### 2. Model
- **YOLOv8 (Nano/S/M/L variants)**: Real-time object detection.  
- **Training Setup:**  
  - Image size: 640x640  
  - Epochs: 300 (with early stopping)  
  - Optimizer: SGD/Adam  
  - Metrics: mAP@0.5, mAP@0.5:0.95  
- **Performance:**  
  - Overall mAP@0.5: 0.814  
  - mAP@0.5:0.95: 0.645  
  - Best performing classes: `car (0.906), autorickshaw (0.891), truck (0.827)`  

### 3. Tracking Pipeline
1. **YOLOv8 detection:** Detects vehicles in each frame.  
2. **DeepSORT tracking:**  
   - Assigns unique IDs to detected vehicles.  
   - Tracks vehicles across frames based on motion and appearance features.  
3. **Counting and Logging:**  
   - Updates per-class vehicle count.  
   - Logs vehicle ID, class, and timestamp.  
4. **Incident Detection:**  
   - Computes average speed and density in ROI.  
   - Flags abnormal stoppages or congestion.

### 4. Dashboard
- **Streamlit app:**  
  - Displays real-time video with bounding boxes and vehicle IDs.  
  - Shows vehicle count summary per class.  
  - Option to select video source (webcam or file).  
  - Provides downloadable logs for analysis.

---

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd <your-repo-folder>
```
2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
```

3. Run Streamlit Dashboard
```bash
streamlit run app.py
```

### Evaluation Metrics
- Detection Accuracy: mAP@0.5, mAP@0.5:0.95 per class
- Tracking Performance: ID switch rate, MOTA (Multiple Object Tracking Accuracy), MOTP (Precision)
- Real-Time Performance: ~3.7ms/frame inference on GPU

### Results
- Accurately detects and tracks multiple vehicle types in real-time.
- Provides per-class vehicle counts and logs for analytics.
- Incident detection identifies traffic jams and unusual stoppages.

### Future Enhancements
- Integrate cloud-based storage and analytics for multiple camera feeds.
- Automatic classification of incidents (accident, breakdown, jam).
- Edge deployment on devices like Jetson Nano or Raspberry Pi.
- Advanced predictive analytics for traffic management.