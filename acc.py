import os
import io
import cv2
import time
import math
import json
import shutil
import tempfile
import numpy as np
import streamlit as st
from collections import defaultdict, deque
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# =========================
# ------- PATHS -----------
# =========================
MODEL_A_PATH = "C:/Users/SAMIKSHA GUPTA/vehicle_detection/runs/detect/train75/weights/best.pt"   # Adverse-weather specialist (runs every frame)
MODEL_B_PATH = "C:/Users/SAMIKSHA GUPTA/vehicle_detection/runs/detect/train33/weights/best.pt"   # Small objects/two-wheelers (runs every n frames)
MODEL_C_PATH = "C:/Users/SAMIKSHA GUPTA/vehicle_detection/runs/detect/train50/weights/best.pt"   # Heavy/rare classes (runs every n frames)

INCIDENT_ROOT = os.path.join(os.getcwd(), "incidents")  # Clips saved here
os.makedirs(INCIDENT_ROOT, exist_ok=True)

# =========================
# ------- CLASSES ---------
# =========================
UNIFIED_CLASSES = [
    "Auto", "Bus", "Car", "Heavy Truck", "Light/Medium Truck", "Person", "Two-Wheeler", "Other"
]

MODEL_A_CLASSNAMES = ['bicycle','bus','car','motorcycle','person','train','truck']
MODEL_B_CLASSNAMES = ['auto','bike','bus','car','scooty','taxi','tempo','toto','truck']
MODEL_C_CLASSNAMES = ['autorickshaw','bus','car','mini-bus','motorcycle','scooter','truck']

# For specialization filtering (keep only what each model is best at)
MODEL_SPECIALIZATION = {
    "A": {'bicycle','bus','car','motorcycle','person','train','truck'},
    "B": {'auto','bike','bus','scooty','taxi','tempo','toto','truck'},
    "C": {'bus','mini-bus','scooter', 'autorickshaw','truck','motorcycle'}
}

# Map model-specific class to unified class labels
MODEL_TO_UNIFIED = {
    "A": {
        'bicycle': 'Two-Wheeler',
        'bus': 'Bus',
        'car': 'Car',
        'motorcycle': 'Two-Wheeler',
        'person': 'Person',
        'train': 'Other',
        'truck': 'Heavy Truck'
    },
    "B": {
        'auto': 'Auto',
        'bike': 'Two-Wheeler',
        'bus': 'Bus',
        'car': 'Car',
        'scooty': 'Two-Wheeler',
        'taxi': 'Car',
        'tempo': 'Light/Medium Truck',
        'toto': 'Auto',
        'truck': 'Heavy Truck'
    },
    "C": {
        'autorickshaw': 'Auto',
        'bus': 'Bus',
        'car': 'Car',
        'mini-bus': 'Light/Medium Truck',
        'motorcycle': 'Two-Wheeler',
        'scooter': 'Two-Wheeler',
        'truck': 'Heavy Truck'
    }
}

# =========================
# ------ PARAMETERS -------
# =========================
DEFAULT_CONF_THRES = 0.5
DEFAULT_IOU_THRES = 0.5
DEFAULT_DETECT_EVERY_N_FRAMES = 3

COUNT_LINE_Y = 380
PEDESTRIAN_LABEL = 'Person'
ANIMAL_LABELS = {"Cattle", "Cow", "Bull", "Buffalo", "Goat", "Sheep", "Dog", "Animal"}

SEVERITY_MAP = {
    "Object on Road": "Low",
    "Unexpected Obstacle": "Medium",
    "Stationary Vehicle": "Medium",
    "Pedestrian in Restricted Zone": "High",
    "Accident Suspected": "High",
}

# =========================
# ------- UTILITIES -------
# =========================

def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, inter_x2 - inter_x1), max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (ay2 - ay1)
    union = (area_a + area_b - inter + 1e-6)
    return inter / union if union > 0 else 0.0


def yolo_results_to_dets(results, model_tag, conf_thres):
    out = []
    if results is None or results.boxes is None or len(results.boxes) == 0:
        return out
    boxes = results.boxes
    if model_tag == "A":
        names = MODEL_A_CLASSNAMES
    elif model_tag == "B":
        names = MODEL_B_CLASSNAMES
    else:
        names = MODEL_C_CLASSNAMES

    for i in range(len(boxes)):
        b = boxes[i]
        conf = float(b.conf[0].item()) if b.conf is not None else 0.0
        if conf < conf_thres:
            continue
        cls_idx = int(b.cls[0].item()) if b.cls is not None else -1
        if cls_idx < 0 or cls_idx >= len(names):
            continue
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        cname = names[cls_idx]
        ucl = MODEL_TO_UNIFIED[model_tag].get(cname)
        if not ucl:
            continue
        out.append({"xyxy": [x1, y1, x2, y2], "conf": conf, "ucl": ucl, "raw": cname})
    return out


def classwise_nms(dets, iou_thres):
    by_class = defaultdict(list)
    for d in dets:
        by_class[d["ucl"].strip()].append(d)
    merged = []
    for ucl, arr in by_class.items():
        arr = sorted(arr, key=lambda x: x["conf"], reverse=True)
        keep = []
        while arr:
            best = arr.pop(0)
            keep.append(best)
            arr = [d for d in arr if iou_xyxy(best["xyxy"], d["xyxy"]) < iou_thres]
        merged.extend(keep)
    return merged


def centroid(ltrb):
    x1, y1, x2, y2 = ltrb
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def bbox_area(ltrb):
    x1, y1, x2, y2 = ltrb
    return max(0, x2 - x1) * max(0, y2 - y1)


def point_in_polygon(pt, polygon_pts):
    if polygon_pts is None or len(polygon_pts) < 3:
        return False
    contour = np.array(polygon_pts, dtype=np.int32)
    return cv2.pointPolygonTest(contour, (float(pt[0]), float(pt[1])), False) >= 0

# =========================
# ---- STREAMLIT UI -------
# =========================
st.set_page_config(page_title="Final Traffic Analytics – Detection + Incidents + Logging", layout="wide")
st.title("Real-Time Vehicle Tracking with Incident Detection, Logging, and Clips")

col_video, col_right = st.columns([3, 2])
with col_right:
    st.header("Stats")
    current_placeholder = st.empty()
    st.markdown("---")
    overall_placeholder = st.empty()
    st.markdown("---")
    st.subheader("Incidents")
    incidents_placeholder = st.empty()
    st.markdown("---")
    debug_placeholder = st.expander("Debug / Performance", expanded=False)

# Sidebar controls
with st.sidebar:
    st.subheader("Sources & Thresholds")
    source = st.selectbox("Video Source", ["Webcam", "File"], index=0)
    conf_thres = st.slider("Detection Confidence", 0.1, 0.9, DEFAULT_CONF_THRES, 0.05)
    iou_thres = st.slider("NMS IoU Threshold", 0.2, 0.9, DEFAULT_IOU_THRES, 0.05)
    detect_every = st.number_input("Run B/C models every N frames", 1, 10, DEFAULT_DETECT_EVERY_N_FRAMES)

    st.markdown("---")
    st.subheader("Incident Sensitivity")
    stationary_speed_px = st.slider("Stationary speed (px/frame)", 0.5, 10.0, 2.0, 0.5)
    stationary_frames = st.number_input("Frames to mark stationary", 10, 180, 45)
    sudden_decel_ratio = st.slider("Sudden decel ratio (drop %)", 0.1, 0.9, 0.5, 0.05)
    collision_iou_thres = st.slider("Collision IOU threshold", 0.1, 0.9, 0.35, 0.05)
    collision_persist_frames = st.number_input("Collision persist frames", 1, 60, 6)
    debris_max_area_ratio = st.slider("Debris max area ratio", 0.001, 0.1, 0.03, 0.001)
    debris_stationary_frames = st.number_input("Debris stationary frames", 10, 240, 50)

    st.markdown("---")
    st.subheader("Restricted Zone")
    enable_zone = st.checkbox("Enable pedestrian restricted zone", value=True)
    st.caption("Polygon as x:y pairs, e.g. 100:100, 600:100, 600:400, 100:400")
    zone_str = st.text_input("Restricted Zone Polygon", value="")

    st.markdown("---")
    st.subheader("Clips & Logging")
    record_clips = st.checkbox("Record incident clips", value=True)
    pre_seconds = st.slider("Seconds before incident", 1, 10, 3)
    post_seconds = st.slider("Seconds after incident", 1, 15, 5)
    clear_incident_dir = st.button("Clear incident folder")

if clear_incident_dir:
    try:
        shutil.rmtree(INCIDENT_ROOT)
    except Exception:
        pass
    os.makedirs(INCIDENT_ROOT, exist_ok=True)
    st.sidebar.success("Incident folder cleared.")

# Parse zone polygon
restricted_zone = None
if enable_zone and zone_str.strip():
    try:
        pts = []
        for p in zone_str.split(','):
            x, y = p.strip().split(':')
            pts.append((int(float(x)), int(float(y))))
        restricted_zone = pts
    except Exception:
        st.sidebar.warning("Invalid polygon; zone disabled.")
        restricted_zone = None

# Load models lazily
@st.cache_resource(show_spinner=True)
def load_models():
    return YOLO(MODEL_A_PATH), YOLO(MODEL_B_PATH), YOLO(MODEL_C_PATH)

modelA, modelB, modelC = load_models()

# Tracker instance (resource cached)
@st.cache_resource(show_spinner=False)
def get_tracker():
    return DeepSort(max_age=30, n_init=5, max_iou_distance=0.7, max_cosine_distance=0.4, nn_budget=None)

TRACKER = get_tracker()

# Video capture
video_file = None
if source == "Webcam":
    cap = cv2.VideoCapture(0)
else:
    video_file = st.sidebar.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"]) 
    if video_file is None:
        st.stop()
    temp_dir = tempfile.gettempdir()
    tpath = os.path.join(temp_dir, f"uploaded_{int(time.time())}.mp4")
    with open(tpath, "wb") as f:
        f.write(video_file.read())
    cap = cv2.VideoCapture(tpath)

# Estimate FPS for clip recording
cap_fps = cap.get(cv2.CAP_PROP_FPS)
if not cap_fps or cap_fps <= 0:
    cap_fps = 20.0  # fallback

# =========================
# ---- FRAME BUFFER --------
# =========================
class FrameBuffer:
    def __init__(self, seconds, fps):
        self.maxlen = int(seconds * fps)
        self.buf = deque(maxlen=self.maxlen)
    def push(self, frame):
        # store a copy to avoid later modifications
        self.buf.append(frame.copy())
    def last_frames(self):
        return list(self.buf)

pre_buffer = FrameBuffer(pre_seconds, cap_fps)

# =========================
# ---- CLIP RECORDER -------
# =========================
class ClipRecorder:
    def __init__(self, root_dir, fps):
        self.root = root_dir
        self.fps = fps
        self.active = {}  # key -> {writer, frames_left, path, size}
    def start(self, incident_type, frame_shape, pre_frames, post_frames):
        h, w = frame_shape[:2]
        ts = time.strftime('%Y%m%d_%H%M%S')
        out_dir = os.path.join(self.root, incident_type.replace(' ', '_'))
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{incident_type.replace(' ', '_')}_{ts}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(path, fourcc, self.fps, (w, h))
        # write pre-frames immediately
        for f in pre_frames:
            writer.write(f)
        key = f"{incident_type}_{ts}"
        self.active[key] = {"writer": writer, "frames_left": post_frames, "path": path}
        return key, path
    def write(self, key, frame):
        if key in self.active:
            self.active[key]["writer"].write(frame)
            self.active[key]["frames_left"] -= 1
            if self.active[key]["frames_left"] <= 0:
                self.active[key]["writer"].release()
                return self.active.pop(key)["path"]
        return None

recorder = ClipRecorder(INCIDENT_ROOT, cap_fps)

# =========================
# ---- STATE ---------------
# =========================
frame_idx = 0
accum_counts = {ucl: 0 for ucl in UNIFIED_CLASSES}
current_counts = {ucl: 0 for ucl in UNIFIED_CLASSES}
counted_ids = {ucl: set() for ucl in UNIFIED_CLASSES}
centroid_hist = defaultdict(lambda: deque(maxlen=120))   # 120 frames history
speed_hist = defaultdict(lambda: deque(maxlen=60))        # recent speeds

iou_persist = defaultdict(int)  # (min_tid, max_tid) -> frames overlapped
fps_hist = deque(maxlen=30)
incidents = deque(maxlen=500)    # list of dicts: {type, severity, track_id, frame, note, time, clip}
active_clip_keys = {}            # incident_uid -> recorder key

# =========================
# ---- HELPERS -------------
# =========================
video_canvas = col_video.empty()


def draw_count_line(img):
    h, w = img.shape[:2]
    cv2.line(img, (0, COUNT_LINE_Y), (w, COUNT_LINE_Y), (255, 0, 0), 2)


def put_label(img, text, x, y, bg=(0, 255, 0)):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    x, y = int(x), int(y)
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 4, y), bg, -1)
    cv2.putText(img, text, (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)


def log_incident(kind, frame_no, note, track_id=None, clip_path=None):
    inc = {
        "frame": frame_no,
        "type": kind,
        "severity": SEVERITY_MAP.get(kind, "Low"),
        "track_id": track_id,
        "note": note,
        "time": time.strftime('%Y-%m-%d %H:%M:%S'),
        "clip": clip_path or ""
    }
    incidents.appendleft(inc)
    return inc


def update_speeds(track_id, c_now):
    hist = centroid_hist[track_id]
    hist.append(c_now)
    if len(hist) >= 2:
        (x0, y0) = hist[-2]
        (x1, y1) = hist[-1]
        sp = math.hypot(x1 - x0, y1 - y0)
        speed_hist[track_id].append(sp)


def avg_speed(track_id, k=5):
    s = speed_hist[track_id]
    if not s:
        return 0.0
    vals = list(s)[-k:]
    return sum(vals) / max(1, len(vals))


def was_stationary(track_id, stationary_speed_px, stationary_frames):
    s = speed_hist[track_id]
    if len(s) < stationary_frames:
        return False
    last_vals = list(s)[-stationary_frames:]
    return all(v <= stationary_speed_px for v in last_vals)


def sudden_decel(track_id, ratio):
    s = list(speed_hist[track_id])
    if len(s) < 8:
        return False
    prev_avg = sum(s[-8:-4]) / 4.0
    now_avg = sum(s[-4:]) / 4.0
    return prev_avg > 0 and (now_avg / prev_avg) < (1.0 - ratio)


def is_small_stationary_debris(ltrb, frame_shape, track_id, max_area_ratio, stationary_frames, stationary_speed_px):
    h, w = frame_shape[:2]
    area_ratio = bbox_area(ltrb) / float(max(1, w * h))
    if area_ratio >= max_area_ratio:
        return False
    s = speed_hist[track_id]
    if len(s) < stationary_frames:
        return False
    last_vals = list(s)[-stationary_frames:]
    return all(v <= stationary_speed_px for v in last_vals)


def pair_key(a, b):
    return (a, b) if a < b else (b, a)

# =========================
# -------- MAIN LOOP ------
# =========================
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t0 = time.time()
    frame_idx += 1

    # push frame to pre-buffer for future clips
    if record_clips:
        pre_buffer.push(frame)

    # 1) DETECTION
    resA = modelA.predict(source=frame, verbose=False, conf=conf_thres, iou=iou_thres)
    detsA = yolo_results_to_dets(resA[0], "A", conf_thres) if len(resA) else []

    all_dets = detsA

    if frame_idx % detect_every == 0:
        resB = modelB.predict(source=frame, verbose=False, conf=conf_thres, iou=iou_thres)
        resC = modelC.predict(source=frame, verbose=False, conf=conf_thres, iou=iou_thres)
        detsB = yolo_results_to_dets(resB[0], "B", conf_thres) if len(resB) else []
        detsC = yolo_results_to_dets(resC[0], "C", conf_thres) if len(resC) else []
        # keep classes from specialization only
        detsB = [d for d in detsB if d.get("raw") in MODEL_SPECIALIZATION["B"]]
        detsC = [d for d in detsC if d.get("raw") in MODEL_SPECIALIZATION["C"]]
        all_dets = detsA + detsB + detsC

    merged_dets = classwise_nms(all_dets, iou_thres)

    # 2) TRACKING
    ds_inputs = [[d["xyxy"], d["conf"], d["ucl"]] for d in merged_dets]
    tracks = TRACKER.update_tracks(ds_inputs, frame=frame)

    # 3) COUNTING + INCIDENTS
    current_counts = {ucl: 0 for ucl in UNIFIED_CLASSES}

    vehicle_tracks = []  # for collision checks

    for trk in tracks:
        if not trk.is_confirmed():
            continue
        tid = trk.track_id
        ltrb = trk.to_ltrb()
        x1, y1, x2, y2 = ltrb
        cx, cy = centroid(ltrb)
        label = trk.get_det_class() or "Other"
        if label not in UNIFIED_CLASSES:
            label = "Other"

        # visible counts
        current_counts[label] += 1

        # update motion
        update_speeds(tid, (cx, cy))
        sp_now = avg_speed(tid)

        # line crossing
        prev_cy = centroid_hist[tid][-2][1] if len(centroid_hist[tid]) >= 2 else cy
        crossed_down = (prev_cy < COUNT_LINE_Y) and (cy >= COUNT_LINE_Y)
        crossed_up = (prev_cy > COUNT_LINE_Y) and (cy <= COUNT_LINE_Y)
        if (crossed_down or crossed_up) and (tid not in counted_ids[label]):
            counted_ids[label].add(tid)
            accum_counts[label] += 1

        # INCIDENTS
        # 1) Stationary vehicle
        if label in {"Auto","Bus","Car","Heavy Truck","Light/Medium Truck","Two-Wheeler"}:
            if was_stationary(tid, stationary_speed_px, stationary_frames):
                put_label(frame, f"Stationary: ID {tid}", x1, max(0, y1 - 8), bg=(0, 255, 255))
                inc = log_incident("Stationary Vehicle", frame_idx, f"{label} ID {tid}", tid)
                if record_clips and (inc["clip"] == ""):
                    key, path = recorder.start("Stationary Vehicle", frame.shape, pre_buffer.last_frames(), int(post_seconds * cap_fps))
                    active_clip_keys[id(inc)] = key

        # 2) Debris / Object lying on road
        if label == "Other" and is_small_stationary_debris(ltrb, frame.shape, tid, debris_max_area_ratio, debris_stationary_frames, stationary_speed_px):
            put_label(frame, f"Debris ID {tid}", x1, max(0, y1 - 8), bg=(0, 165, 255))
            inc = log_incident("Object on Road", frame_idx, f"Track ID {tid}", tid)
            if record_clips and (inc["clip"] == ""):
                key, path = recorder.start("Object on Road", frame.shape, pre_buffer.last_frames(), int(post_seconds * cap_fps))
                active_clip_keys[id(inc)] = key

        # 3) Pedestrian in restricted zone
        if enable_zone and restricted_zone and label == PEDESTRIAN_LABEL:
            if point_in_polygon((cx, cy), restricted_zone):
                put_label(frame, f"Restricted: ID {tid}", x1, max(0, y1 - 8), bg=(0, 0, 255))
                inc = log_incident("Pedestrian in Restricted Zone", frame_idx, f"Person ID {tid}", tid)
                if record_clips and (inc["clip"] == ""):
                    key, path = recorder.start("Pedestrian in Restricted Zone", frame.shape, pre_buffer.last_frames(), int(post_seconds * cap_fps))
                    active_clip_keys[id(inc)] = key

        # 5) Cattle crossing / unexpected obstacles
        if label in ANIMAL_LABELS or (label == "Other" and sp_now < stationary_speed_px and (y2 - y1) > 20):
            put_label(frame, f"Obstacle: ID {tid}", x1, max(0, y1 - 8), bg=(128, 0, 128))
            inc = log_incident("Unexpected Obstacle", frame_idx, f"Label {label} ID {tid}", tid)
            if record_clips and (inc["clip"] == ""):
                key, path = recorder.start("Unexpected Obstacle", frame.shape, pre_buffer.last_frames(), int(post_seconds * cap_fps))
                active_clip_keys[id(inc)] = key

        # Draw tracked box
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        put_label(frame, f"ID:{tid} {label}", x1, y1)

        # Collect vehicles for collision logic
        if label in {"Auto","Bus","Car","Heavy Truck","Light/Medium Truck","Two-Wheeler"}:
            vehicle_tracks.append((tid, ltrb, sp_now, label))

    # 4) Accident detection: overlap + sudden stop
    for i in range(len(vehicle_tracks)):
        for j in range(i + 1, len(vehicle_tracks)):
            tid1, box1, sp1, lab1 = vehicle_tracks[i]
            tid2, box2, sp2, lab2 = vehicle_tracks[j]
            iou = iou_xyxy(box1, box2)
            keypair = pair_key(tid1, tid2)
            if iou >= collision_iou_thres:
                iou_persist[keypair] += 1
            else:
                iou_persist[keypair] = 0
            if iou_persist[keypair] >= collision_persist_frames:
                if sudden_decel(tid1, sudden_decel_ratio) or sudden_decel(tid2, sudden_decel_ratio) or (avg_speed(tid1) < stationary_speed_px and avg_speed(tid2) < stationary_speed_px):
                    x1, y1, x2, y2 = [int(v) for v in box1]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    put_label(frame, "Accident Suspected", x1, max(0, y1 - 10), bg=(0, 0, 255))
                    inc = log_incident("Accident Suspected", frame_idx, f"Tracks {tid1} & {tid2}")
                    if record_clips and (inc["clip"] == ""):
                        key, path = recorder.start("Accident Suspected", frame.shape, pre_buffer.last_frames(), int(post_seconds * cap_fps))
                        active_clip_keys[id(inc)] = key

    # Write frames to any active clip recorders
    to_remove = []
    for uid, key in active_clip_keys.items():
        p = recorder.write(key, frame)
        if p is not None:
            # find incident by uid and attach path
            for inc in incidents:
                if id(inc) == uid:
                    inc["clip"] = p
                    break
            to_remove.append(uid)
    for uid in to_remove:
        active_clip_keys.pop(uid, None)

    # Draw count line and restricted zone
    draw_count_line(frame)
    if enable_zone and restricted_zone is not None and len(restricted_zone) >= 3:
        cv2.polylines(frame, [np.array(restricted_zone, dtype=np.int32)], isClosed=True, color=(0, 0, 255), thickness=2)

    # 5) UI updates
    with current_placeholder.container():
        st.subheader("Current Frame Counts")
        for ucl in UNIFIED_CLASSES:
            st.write(f"- {ucl}: {current_counts[ucl]}")

    with overall_placeholder.container():
        st.subheader("Cumulative Counts")
        for ucl in UNIFIED_CLASSES:
            st.write(f"- {ucl}: {accum_counts[ucl]}")

    # Incidents panel with downloads
    with incidents_placeholder.container():
        if len(incidents) == 0:
            st.info("No incidents logged yet.")
        else:
            st.write("Most recent incidents (max 30 shown):")
            for inc in list(incidents)[:30]:
                line = f"[{inc['time']}] Frame {inc['frame']} | {inc['severity']} | {inc['type']} | {inc.get('note','')}"
                st.write(line)
                if inc.get("clip") and os.path.exists(inc["clip"]):
                    with open(inc["clip"], "rb") as fh:
                        st.download_button(label=f"Download clip: {os.path.basename(inc['clip'])}", data=fh.read(), file_name=os.path.basename(inc['clip']))

    # Debug panel
    dt = time.time() - t0
    fps = 1.0 / max(1e-6, dt)
    fps_hist.append(fps)

    with debug_placeholder:
        st.write({
            "frame": frame_idx,
            "fps(avg)": round(sum(fps_hist) / max(1, len(fps_hist)), 2),
            "detections": len(merged_dets),
            "tracks": sum(1 for t in tracks if t.is_confirmed()),
        })

    # Show video
    video_canvas.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")

# After loop ends: allow export of logs
cap.release()

# Prepare CSV/JSON buffers
csv_buf = io.StringIO()
if len(incidents) > 0:
    # header
    csv_buf.write("time,frame,type,severity,track_id,note,clip\n")
    for inc in reversed(list(incidents)):
        csv_buf.write(f"{inc['time']},{inc['frame']},{inc['type']},{inc['severity']},{inc.get('track_id','')},{inc.get('note','')},{inc.get('clip','')}\n")
json_buf = io.StringIO()
json_buf.write(json.dumps(list(incidents), indent=2))

st.markdown("---")
st.subheader("Export Logs")
if len(incidents) == 0:
    st.info("No incidents to export.")
else:
    st.download_button("Download incidents CSV", data=csv_buf.getvalue(), file_name="incidents.csv", mime="text/csv")
    st.download_button("Download incidents JSON", data=json_buf.getvalue(), file_name="incidents.json", mime="application/json")

st.success("Processing complete.")
