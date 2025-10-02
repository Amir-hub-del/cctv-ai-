



import argparse
import collections
import io
import os
import time
import threading
from dataclasses import dataclass, field
from typing import Dict, Tuple, List, Optional

import cv2
import numpy as np
from ultralytics import YOLO

# Optional imports
try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    DS_AVAILABLE = True
except Exception:
    DS_AVAILABLE = False

try:
    import mediapipe as mp
    MP_AVAILABLE = True
except Exception:
    MP_AVAILABLE = False

from fastapi import FastAPI, Request, Form, UploadFile, File
from fastapi.responses import HTMLResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
import uvicorn


# ----------------------------- Configuration -----------------------------
MODEL_PATH = "yolov8n.pt"
DETECT_CLASSES = [0]
FPS = 10
WRITE_CLIP_SECONDS = 8
LOITER_SECONDS = 15
LOITER_SPEED_PX_PER_S = 2.0
RUN_SPEED_PX_PER_S = 120.0
MIN_TRACK_FRAMES = 5
EVENT_COOLDOWN = 20
CLIP_DIR = "clips"
THUMB_DIR = "thumbs"
LINE_SEG = ((100, 100), (500, 100))
FASTAPI_PORT = 8000

os.makedirs(CLIP_DIR, exist_ok=True)
os.makedirs(THUMB_DIR, exist_ok=True)


# ----------------------------- Utilities ---------------------------------

def now_str():
    return time.strftime("%Y%m%d_%H%M%S")


# ----------------------------- Track & Tracker ---------------------------

@dataclass
class Track:
    id: int
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[float, float]
    last_seen: float
    history: collections.deque = field(default_factory=lambda: collections.deque(maxlen=100))
    start_time: float = field(default_factory=time.time)
    alerted: Dict[str, float] = field(default_factory=dict)
    ds_track_id: Optional[int] = None


class CentroidTracker:
    def __init__(self, max_lost_seconds=2.0, iou_threshold=0.3):
        self.next_id = 1
        self.tracks: Dict[int, Track] = {}
        self.max_lost = max_lost_seconds
        self.iou_thr = iou_threshold

    @staticmethod
    def bbox_to_centroid(bbox):
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @staticmethod
    def iou(a, b):
        xa1, ya1, xa2, ya2 = a
        xb1, yb1, xb2, yb2 = b
        xi1 = max(xa1, xb1)
        yi1 = max(ya1, yb1)
        xi2 = min(xa2, xb2)
        yi2 = min(ya2, yb2)
        inter_w = max(0, xi2 - xi1)
        inter_h = max(0, yi2 - yi1)
        inter = inter_w * inter_h
        area_a = (xa2 - xa1) * (ya2 - ya1)
        area_b = (xb2 - xb1) * (yb2 - yb1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0

    def update(self, detections: List[Tuple[int, int, int, int]]):
        now = time.time()
        assigned = set()
        iou_matrix = []
        track_ids = list(self.tracks.keys())

        for tid in track_ids:
            row = [self.iou(self.tracks[tid].bbox, d) for d in detections]
            iou_matrix.append(row)

        if track_ids and detections:
            iou_matrix = np.array(iou_matrix)
            for _ in range(min(len(track_ids), len(detections))):
                idx = np.unravel_index(np.argmax(iou_matrix, axis=None), iou_matrix.shape)
                r, c = idx
                val = iou_matrix[r, c]
                if val < self.iou_thr:
                    break
                tid = track_ids[r]
                det = detections[c]
                self._update_track(tid, det, now)
                assigned.add(c)
                iou_matrix[r, :] = -1
                iou_matrix[:, c] = -1

        for i, det in enumerate(detections):
            if i in assigned:
                continue
            self._create_track(det, now)

        stale = []
        for tid, tr in list(self.tracks.items()):
            if now - tr.last_seen > self.max_lost:
                stale.append(tid)
        for tid in stale:
            del self.tracks[tid]

        return list(self.tracks.values())

    def _create_track(self, bbox, now):
        cid = self.next_id
        self.next_id += 1
        cent = self.bbox_to_centroid(bbox)
        tr = Track(id=cid, bbox=bbox, centroid=cent, last_seen=now)
        tr.history.append((now, cent))
        self.tracks[cid] = tr

    def _update_track(self, tid, bbox, now):
        tr = self.tracks[tid]
        tr.bbox = bbox
        cent = self.bbox_to_centroid(bbox)
        tr.centroid = cent
        tr.last_seen = now
        tr.history.append((now, cent))


# ----------------------------- Behavior detectors ------------------------

def compute_speed_px_per_s(track: Track) -> float:
    if len(track.history) < 2:
        return 0.0
    pts = list(track.history)
    t0, p0 = pts[0]
    tn, pn = pts[-1]
    dist = np.hypot(pn[0] - p0[0], pn[1] - p0[1])
    dt = tn - t0 if tn - t0 > 0 else 1e-6
    return dist / dt


def check_loitering(track: Track) -> bool:
    dur = time.time() - track.start_time
    if dur < LOITER_SECONDS:
        return False
    speed = compute_speed_px_per_s(track)
    return speed < LOITER_SPEED_PX_PER_S


def check_running(track: Track) -> bool:
    speed = compute_speed_px_per_s(track)
    return speed > RUN_SPEED_PX_PER_S


def check_line_cross(track: Track, line_seg=LINE_SEG) -> bool:
    if len(track.history) < 2:
        return False
    (_, p_old), (_, p_new) = (track.history[0], track.history[-1])
    x1, y1 = line_seg[0]
    x2, y2 = line_seg[1]

    def side(p):
        return np.sign((x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1))

    s1 = side(p_old)
    s2 = side(p_new)
    return s1 != 0 and s2 != 0 and s1 != s2


# ----------------------------- MediaPipe Pose ----------------------------

if MP_AVAILABLE:
    mp_pose = mp.solutions.pose
    pose_model = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.4)


def estimate_pose_aggression(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> float:
    """
    Returns aggression score [0..1] based on pose heuristics:
    - raised hands above shoulder -> higher score
    - forward-leaning / rapid arm movement could be detected by temporal comparisons
    This is a lightweight heuristic — replace with trained classifier for production.
    """
    if not MP_AVAILABLE:
        return 0.0
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    # crop and expand a bit
    pad = 0.15
    dx = int((x2 - x1) * pad)
    dy = int((y2 - y1) * pad)
    xa = max(0, x1 - dx)
    ya = max(0, y1 - dy)
    xb = min(w, x2 + dx)
    yb = min(h, y2 + dy)
    crop = cv2.cvtColor(frame[ya:yb, xa:xb], cv2.COLOR_BGR2RGB)
    results = pose_model.process(crop)
    if not results.pose_landmarks:
        return 0.0
    lm = results.pose_landmarks.landmark
    # heuristics: compare hand y to shoulder y (normalized)
    def get_y(idx):
        return lm[idx].y
    # indices from MediaPipe Pose
    left_shoulder = get_y(mp_pose.PoseLandmark.LEFT_SHOULDER.value)
    right_shoulder = get_y(mp_pose.PoseLandmark.RIGHT_SHOULDER.value)
    left_wrist = get_y(mp_pose.PoseLandmark.LEFT_WRIST.value)
    right_wrist = get_y(mp_pose.PoseLandmark.RIGHT_WRIST.value)
    shoulders_avg = (left_shoulder + right_shoulder) / 2.0
    hands_raised = 0
    if left_wrist < shoulders_avg:
        hands_raised += 1
    if right_wrist < shoulders_avg:
        hands_raised += 1
    score = hands_raised / 2.0
    return float(score)


# ----------------------------- Alert Manager & FastAPI --------------------

@dataclass
class Alert:
    id: int
    event: str
    track_id: int
    timestamp: float
    clip_path: str
    thumb_path: str
    score: float
    status: str = "pending"  # pending, accepted, rejected


class AlertManager:
    def __init__(self):
        self.alerts: Dict[int, Alert] = {}
        self.next_id = 1
        self.lock = threading.Lock()

    def create_alert(self, event, track_id, clip_path, thumb_path, score=0.0):
        with self.lock:
            aid = self.next_id
            self.next_id += 1
            a = Alert(id=aid, event=event, track_id=track_id, timestamp=time.time(), clip_path=clip_path, thumb_path=thumb_path, score=score)
            self.alerts[aid] = a
            return a

    def set_status(self, aid, status):
        with self.lock:
            if aid in self.alerts:
                self.alerts[aid].status = status
                return True
            return False

    def list_alerts(self):
        with self.lock:
            return list(self.alerts.values())


alert_manager = AlertManager()
app = FastAPI()
app.mount("/clips", StaticFiles(directory=CLIP_DIR), name="clips")
app.mount("/thumbs", StaticFiles(directory=THUMB_DIR), name="thumbs")


@app.get("/", response_class=HTMLResponse)
def dashboard():
    alerts = alert_manager.list_alerts()
    html = "<html><head><title>Operator Dashboard</title></head><body>"
    html += "<h1>Pending Alerts</h1>"
    html += "<table border='1' cellpadding='6'><tr><th>ID</th><th>Event</th><th>Track</th><th>Score</th><th>Thumb</th><th>Clip</th><th>Status</th><th>Actions</th></tr>"
    for a in sorted(alerts, key=lambda x: x.timestamp, reverse=True):
        html += f"<tr><td>{a.id}</td><td>{a.event}</td><td>{a.track_id}</td><td>{a.score:.2f}</td>"
        html += f"<td><img src='/thumbs/{os.path.basename(a.thumb_path)}' width=160/></td>"
        html += f"<td><a href='/clips/{os.path.basename(a.clip_path)}'>clip</a></td>"
        html += f"<td>{a.status}</td>"
        if a.status == "pending":
            html += f"<td><a href='/accept/{a.id}'>Accept</a> | <a href='/reject/{a.id}'>Reject</a></td>"
        else:
            html += "<td>-</td>"
        html += "</tr>"
    html += "</table></body></html>"
    return html


@app.get("/accept/{aid}")
def accept_alert(aid: int):
    alert_manager.set_status(aid, "accepted")
    return RedirectResponse(url="/", status_code=303)


@app.get("/reject/{aid}")
def reject_alert(aid: int):
    alert_manager.set_status(aid, "rejected")
    return RedirectResponse(url="/", status_code=303)


# ----------------------------- Clip Exporter -----------------------------

class ClipExporter:
    def __init__(self, width, height, fps=FPS):
        self.width = width
        self.height = height
        self.fps = fps

    def export(self, frames: List[np.ndarray], out_path: str):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, self.fps, (self.width, self.height))
        for f in frames:
            writer.write(f)
        writer.release()

    def make_thumbnail(self, frame: np.ndarray, out_path: str):
        thumb = cv2.resize(frame, (320, 180))
        cv2.imwrite(out_path, thumb)


# ----------------------------- Main Processor ----------------------------

class CCTVProcessor:
    def __init__(self, source: str, start_server: bool = True):
        self.source = source
        self.cap = cv2.VideoCapture(source)
        assert self.cap.isOpened(), "Failed to open source"
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        self.model = YOLO(MODEL_PATH)
        self.tracker = None
        self.use_ds = DS_AVAILABLE
        if self.use_ds:
            try:
                self.ds = DeepSort(max_age=30)
                print("DeepSORT available: using Deepsort for tracking")
            except Exception as e:
                print("DeepSORT init failed, falling back to centroid tracker:", e)
                self.use_ds = False
        if not self.use_ds:
            self.tracker = CentroidTracker()
        self.clip_buffer = collections.deque(maxlen=FPS * WRITE_CLIP_SECONDS)
        self.exporter = ClipExporter(self.width, self.height, fps=FPS)
        self.last_frame_time = 0
        self.server_thread = None
        if start_server:
            self.server_thread = threading.Thread(target=self._start_server, daemon=True)
            self.server_thread.start()

    def _start_server(self):
        uvicorn.run(app, host="0.0.0.0", port=FASTAPI_PORT)

    def run(self):
        print("Starting processing loop. Press Ctrl+C to stop.")
        try:
            while True:
                t0 = time.time()
                ret, frame = self.cap.read()
                if not ret:
                    print("Stream ended or read error")
                    break

                if t0 - self.last_frame_time < 1.0 / FPS:
                    time.sleep(max(0, 1.0 / FPS - (t0 - self.last_frame_time)))
                self.last_frame_time = time.time()

                self.clip_buffer.append(frame.copy())

                results = self.model(frame, imgsz=640, conf=0.4, verbose=False)
                detections = []
                det_centers = []
                for r in results:
                    for det in r.boxes:
                        cls = int(det.cls.cpu().numpy())
                        if cls in DETECT_CLASSES:
                            x1, y1, x2, y2 = det.xyxy.cpu().numpy().astype(int)[0]
                            detections.append([x1, y1, x2, y2])
                            det_centers.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))

                # tracking
                tracks = []
                if self.use_ds:
                    # build detections in DeepSORT format: center_x, center_y, w, h
                    ds_dets = []
                    for d in detections:
                        x1, y1, x2, y2 = d
                        w = x2 - x1
                        h = y2 - y1
                        cx = x1 + w / 2.0
                        cy = y1 + h / 2.0
                        ds_dets.append(((cx, cy, w, h), 0.9, "person"))
                    ds_tracks = self.ds.update_tracks(ds_dets, frame=frame)
                    for t in ds_tracks:
                        if not t.is_confirmed():
                            continue
                        tid = t.track_id
                        ltrb = t.to_ltrb()  # left, top, right, bottom
                        bbox = (int(ltrb[0]), int(ltrb[1]), int(ltrb[2]), int(ltrb[3]))
                        tr = Track(id=tid, bbox=bbox, centroid=((bbox[0]+bbox[2])/2,(bbox[1]+bbox[3])/2), last_seen=time.time())
                        tracks.append(tr)
                else:
                    tracks = self.tracker.update(detections)

                # check behaviors and pose
                for tr in tracks:
                    if time.time() - tr.start_time < 0.5:
                        continue
                    if len(tr.history) < MIN_TRACK_FRAMES:
                        continue

                    now = time.time()
                    score = 0.0

                    if check_loitering(tr):
                        score += 0.4
                        if now - tr.alerted.get("loiter", 0) > EVENT_COOLDOWN:
                            tr.alerted["loiter"] = now
                            self._on_event("loiter", tr, score)

                    if check_running(tr):
                        score += 0.4
                        if now - tr.alerted.get("running", 0) > EVENT_COOLDOWN:
                            tr.alerted["running"] = now
                            self._on_event("running", tr, score)

                    if check_line_cross(tr):
                        score += 0.4
                        if now - tr.alerted.get("line_cross", 0) > EVENT_COOLDOWN:
                            tr.alerted["line_cross"] = now
                            self._on_event("line_cross", tr, score)

                    # pose-based aggression
                    pose_score = 0.0
                    try:
                        pose_score = estimate_pose_aggression(frame, tr.bbox)
                    except Exception:
                        pose_score = 0.0
                    if pose_score > 0:
                        score += 0.6 * pose_score
                        if pose_score > 0.5 and time.time() - tr.alerted.get("pose", 0) > EVENT_COOLDOWN:
                            tr.alerted["pose"] = time.time()
                            self._on_event("pose_aggression", tr, score)

                # display overlay
                vis = frame.copy()
                cv2.line(vis, LINE_SEG[0], LINE_SEG[1], (0, 255, 255), 2)
                for tr in tracks:
                    x1, y1, x2, y2 = tr.bbox
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(vis, f"ID:{tr.id}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                cv2.imshow("CCTV", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        except KeyboardInterrupt:
            print("Stopping...")
        finally:
            self.cap.release()
            cv2.destroyAllWindows()

    def _on_event(self, event_name: str, track: Track, score: float = 0.0):
        print(f"Event {event_name} for track {track.id} at {now_str()} (score={score:.2f})")
        frames = list(self.clip_buffer)
        out_path = os.path.join(CLIP_DIR, f"alert_{event_name}_track{track.id}_{now_str()}.mp4")
        thumb_path = os.path.join(THUMB_DIR, f"thumb_{event_name}_track{track.id}_{now_str()}.jpg")
        # export async
        threading.Thread(target=self.export_and_register, args=(frames, out_path, thumb_path, event_name, track.id, score), daemon=True).start()

    def export_and_register(self, frames, out_path, thumb_path, event_name, track_id, score):
        if frames:
            self.exporter.export(frames, out_path)
            # thumbnail: middle frame
            mid = frames[len(frames) // 2]
            self.exporter.make_thumbnail(mid, thumb_path)
        else:
            # create placeholder
            cv2.imwrite(thumb_path, np.zeros((180, 320, 3), dtype=np.uint8))
        a = alert_manager.create_alert(event_name, track_id, out_path, thumb_path, score=score)
        print(f"Registered alert {a.id}")


# ----------------------------- CLI --------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default=0, help="RTSP url or video file or camera index")
    parser.add_argument("--no-server", action="store_true", help="Don't start FastAPI server")
    args = parser.parse_args()
    processor = CCTVProcessor(args.source, start_server=not args.no_server)
    processor.run()
