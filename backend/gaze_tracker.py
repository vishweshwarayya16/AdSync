import ctypes
import json
import os
import threading
import time
from datetime import datetime, timezone

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "face_landmarker.task"
)

# MediaPipe 478-landmark indices for eyes, irises, and head pose reference points
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
LEFT_IRIS_IDX = [468, 469, 470, 471, 472]
RIGHT_IRIS_IDX = [473, 474, 475, 476, 477]
KEY_FACE_IDX = {
    "nose_tip": 1,
    "forehead": 10,
    "chin": 152,
    "left_cheek": 234,
    "right_cheek": 454,
    "left_eye_outer": 33,
    "left_eye_inner": 133,
    "left_eye_top": 159,
    "left_eye_bottom": 145,
    "right_eye_inner": 362,
    "right_eye_outer": 263,
    "right_eye_top": 386,
    "right_eye_bottom": 374,
    "left_iris": 468,
    "right_iris": 473,
}


def get_system_screen_size() -> tuple[int, int]:
    try:
        user32 = ctypes.windll.user32
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    except Exception:
        return 1920, 1080


class OpenCVMediaPipeTracker:
    """Captures webcam frames with OpenCV, extracts 478 facial & iris landmarks
    using MediaPipe FaceLandmarker, estimates screen gaze coordinates, draws
    visual overlays with OpenCV, and invokes an optional persistence callback."""

    def __init__(self, on_sample=None):
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._on_sample = on_sample

        self._running = False
        self._error: str | None = None
        self._user_id = "user-1"
        self._session_id = ""
        sw, sh = get_system_screen_size()
        self._screen_w = sw
        self._screen_h = sh

        self._smooth_x = 0.5
        self._smooth_y = 0.5
        self._neutral_h = 0.0
        self._neutral_v = 0.30
        self._last_gaze_h = 0.0
        self._last_gaze_v = 0.30
        self._slot_ad_ids: list[str | None] = [None, None, None, None]
        self._samples_collected = 0
        self._latest_jpeg: bytes | None = None
        self._latest_state: dict = self._empty_state()

    SPLIT_X = 0.50
    SPLIT_Y = 0.62

    @classmethod
    def _quadrant_from_norm(cls, nx: float, ny: float) -> tuple[int, str]:
        if nx < cls.SPLIT_X and ny < cls.SPLIT_Y:
            return 0, "top-left"
        if nx >= cls.SPLIT_X and ny < cls.SPLIT_Y:
            return 1, "top-right"
        if nx < cls.SPLIT_X and ny >= cls.SPLIT_Y:
            return 2, "bottom-left"
        return 3, "bottom-right"

    def _empty_state(self) -> dict:
        return {
            "running": self._running,
            "face_detected": False,
            "error": self._error,
            "user_id": self._user_id,
            "session_id": self._session_id,
            "screen_width": self._screen_w,
            "screen_height": self._screen_h,
            "norm_x": 0.5,
            "norm_y": 0.5,
            "screen_x": round(self._screen_w * 0.5, 1),
            "screen_y": round(self._screen_h * 0.5, 1),
            "quadrant_index": None,
            "quadrant": None,
            "ad_id": None,
            "left_iris": None,
            "right_iris": None,
            "nose": None,
            "head_yaw": 0.0,
            "head_pitch": 0.0,
            "landmark_count": 0,
            "samples_collected": self._samples_collected,
            "timestamp": None,
        }

    def set_slots(self, ad_ids: list[str | None]) -> list[str | None]:
        padded = list(ad_ids[:4]) + [None] * max(0, 4 - len(ad_ids))
        with self._lock:
            self._slot_ad_ids = padded
            return list(self._slot_ad_ids)

    def start(
        self,
        user_id: str,
        session_id: str,
        screen_width: int | None = None,
        screen_height: int | None = None,
        slot_ad_ids: list[str | None] | None = None,
    ) -> dict:
        with self._lock:
            self._user_id = user_id or "user-1"
            self._session_id = session_id or ""
            if screen_width and screen_width > 100:
                self._screen_w = int(screen_width)
            if screen_height and screen_height > 100:
                self._screen_h = int(screen_height)
            if slot_ad_ids is not None:
                self._slot_ad_ids = list(slot_ad_ids[:4]) + [None] * max(
                    0, 4 - len(slot_ad_ids)
                )

            if self._running and self._thread and self._thread.is_alive():
                self._latest_state["user_id"] = self._user_id
                self._latest_state["session_id"] = self._session_id
                self._latest_state["screen_width"] = self._screen_w
                self._latest_state["screen_height"] = self._screen_h
                return dict(self._latest_state)

            if not os.path.exists(MODEL_PATH):
                self._error = f"MediaPipe model missing at {MODEL_PATH}"
                self._running = False
                self._latest_state = self._empty_state()
                return dict(self._latest_state)

            self._stop_event.clear()
            self._error = None
            self._running = True
            self._smooth_x = 0.5
            self._smooth_y = 0.5
            self._latest_state = self._empty_state()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            return dict(self._latest_state)

    def stop(self) -> dict:
        self._stop_event.set()
        t = self._thread
        if t and t.is_alive():
            t.join(timeout=3.0)
        with self._lock:
            self._running = False
            self._latest_jpeg = None
            self._latest_state = self._empty_state()
            return dict(self._latest_state)

    def recenter(self) -> dict:
        with self._lock:
            self._neutral_h = self._last_gaze_h
            self._neutral_v = self._last_gaze_v
            self._smooth_x = 0.5
            self._smooth_y = 0.5
            return {
                "recentered": True,
                "neutral_h": round(self._neutral_h, 4),
                "neutral_v": round(self._neutral_v, 4),
            }

    def get_status(self) -> dict:
        with self._lock:
            return dict(self._latest_state)

    def get_latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    def _open_camera(self):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(0)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        return cap

    def _loop(self):
        cap = self._open_camera()
        if not cap.isOpened():
            with self._lock:
                self._error = "Could not open webcam (camera index 0). Check if another app is using it."
                self._running = False
                self._latest_state = self._empty_state()
            return

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
        )

        last_save = 0.0
        try:
            with vision.FaceLandmarker.create_from_options(options) as landmarker:
                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        time.sleep(0.03)
                        continue

                    # Mirror horizontally so user's left/right matches screen left/right
                    frame = cv2.flip(frame, 1)
                    h, w, _ = frame.shape
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    res = landmarker.detect(mp_img)

                    now = time.time()
                    if res.face_landmarks:
                        lms = res.face_landmarks[0]
                        bs = (
                            {c.category_name: c.score for c in res.face_blendshapes[0]}
                            if res.face_blendshapes
                            else {}
                        )
                        sample = self._extract_and_draw(frame, lms, bs, w, h)
                        with self._lock:
                            self._latest_state = {
                                "running": True,
                                "face_detected": True,
                                "error": None,
                                "user_id": self._user_id,
                                "session_id": self._session_id,
                                "screen_width": self._screen_w,
                                "screen_height": self._screen_h,
                                "norm_x": sample["norm_x"],
                                "norm_y": sample["norm_y"],
                                "screen_x": sample["screen_x"],
                                "screen_y": sample["screen_y"],
                                "quadrant_index": sample["quadrant_index"],
                                "quadrant": sample["quadrant"],
                                "ad_id": sample["ad_id"],
                                "left_iris": sample["left_iris"],
                                "right_iris": sample["right_iris"],
                                "nose": sample["nose"],
                                "head_yaw": sample["head_yaw"],
                                "head_pitch": sample["head_pitch"],
                                "landmark_count": len(lms),
                                "samples_collected": self._samples_collected,
                                "timestamp": datetime.now(timezone.utc).isoformat(),
                            }
                            user_id = self._user_id
                            session_id = self._session_id
                            sw, sh = self._screen_w, self._screen_h

                        # Collect landmark, quadrant, and ad sample every 0.5 seconds
                        if self._on_sample and (now - last_save >= 0.5):
                            last_save = now
                            try:
                                self._on_sample(
                                    {
                                        "user_id": user_id,
                                        "session_id": session_id,
                                        "quadrant": sample["quadrant"],
                                        "ad_id": sample["ad_id"] or "",
                                        "screen_x": sample["screen_x"],
                                        "screen_y": sample["screen_y"],
                                        "norm_x": sample["norm_x"],
                                        "norm_y": sample["norm_y"],
                                        "screen_width": sw,
                                        "screen_height": sh,
                                        "left_iris_x": sample["left_iris"][0],
                                        "left_iris_y": sample["left_iris"][1],
                                        "right_iris_x": sample["right_iris"][0],
                                        "right_iris_y": sample["right_iris"][1],
                                        "nose_x": sample["nose"][0],
                                        "nose_y": sample["nose"][1],
                                        "head_yaw": sample["head_yaw"],
                                        "head_pitch": sample["head_pitch"],
                                        "landmarks_json": json.dumps(
                                            sample["key_landmarks"]
                                        ),
                                    }
                                )
                                with self._lock:
                                    self._samples_collected += 1
                                    self._latest_state["samples_collected"] = (
                                        self._samples_collected
                                    )
                            except Exception:
                                pass
                    else:
                        cv2.putText(
                            frame,
                            "No face detected - look at camera",
                            (16, 32),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (0, 80, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        with self._lock:
                            self._latest_state["running"] = True
                            self._latest_state["face_detected"] = False
                            self._latest_state["landmark_count"] = 0

                    ok_jpg, buf = cv2.imencode(
                        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 78]
                    )
                    if ok_jpg:
                        with self._lock:
                            self._latest_jpeg = buf.tobytes()

                    time.sleep(0.03)
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
        finally:
            cap.release()
            with self._lock:
                self._running = False
                self._latest_state["running"] = False
                self._latest_state["face_detected"] = False
                self._latest_state["error"] = self._error

    def _extract_and_draw(self, frame, lms, bs: dict, w: int, h: int) -> dict:
        # Iris & eye corners
        l_outer, l_inner = lms[33], lms[133]
        r_inner, r_outer = lms[362], lms[263]

        has_iris = len(lms) > 473
        l_iris = lms[468] if has_iris else lms[159]
        r_iris = lms[473] if has_iris else lms[386]

        nose = lms[1]
        forehead = lms[10]
        chin = lms[152]
        l_cheek = lms[234]
        r_cheek = lms[454]

        # Normalized horizontal iris position inside each eye (corners don't droop)
        lx_min, lx_max = min(l_outer.x, l_inner.x), max(l_outer.x, l_inner.x)
        rx_min, rx_max = min(r_inner.x, r_outer.x), max(r_inner.x, r_outer.x)

        l_ratio_x = (l_iris.x - lx_min) / (lx_max - lx_min + 1e-6)
        r_ratio_x = (r_iris.x - rx_min) / (rx_max - rx_min + 1e-6)
        iris_x = float(np.clip((l_ratio_x + r_ratio_x) * 0.5, 0.0, 1.0))

        # Head yaw and pitch proxy from face geometry
        face_cx = (l_cheek.x + r_cheek.x) * 0.5
        face_w = abs(r_cheek.x - l_cheek.x) + 1e-6
        head_yaw = float((nose.x - face_cx) / face_w)

        face_cy = (forehead.y + chin.y) * 0.5
        face_h = abs(chin.y - forehead.y) + 1e-6
        head_pitch = float((nose.y - face_cy) / face_h)

        # MediaPipe neural eye-gaze blendshapes (accurately track looking down despite eyelid droop)
        look_down = (
            bs.get("eyeLookDownLeft", 0.0) + bs.get("eyeLookDownRight", 0.0)
        ) * 0.5
        look_up = (
            bs.get("eyeLookUpLeft", 0.0) + bs.get("eyeLookUpRight", 0.0)
        ) * 0.5
        eye_v = float(look_down - look_up)

        blinking = (
            bs.get("eyeBlinkLeft", 0.0) > 0.6 and bs.get("eyeBlinkRight", 0.0) > 0.6
        )

        # Combine iris/blendshape eye gaze + head orientation
        gaze_h = (iris_x - 0.5) * 2.8 + head_yaw * 1.5
        gaze_v = eye_v * 1.45 + head_pitch * 2.6

        with self._lock:
            self._last_gaze_h = gaze_h
            self._last_gaze_v = gaze_v
            neutral_h = self._neutral_h
            neutral_v = self._neutral_v
            sw, sh = self._screen_w, self._screen_h
            slot_ads = list(self._slot_ad_ids)

        if not blinking:
            raw_x = float(np.clip(0.5 + (gaze_h - neutral_h), 0.0, 1.0))
            raw_y = float(np.clip(0.5 + (gaze_v - neutral_v), 0.0, 1.0))
            alpha = 0.3
            self._smooth_x = (1 - alpha) * self._smooth_x + alpha * raw_x
            self._smooth_y = (1 - alpha) * self._smooth_y + alpha * raw_y

        norm_x = round(self._smooth_x, 4)
        norm_y = round(self._smooth_y, 4)
        screen_x = round(norm_x * sw, 1)
        screen_y = round(norm_y * sh, 1)
        quadrant_index, quadrant = self._quadrant_from_norm(norm_x, norm_y)
        ad_id = slot_ads[quadrant_index] if quadrant_index < len(slot_ads) else None

        # Draw subtle face mesh points using OpenCV
        for i in range(0, min(len(lms), 468), 4):
            pt = lms[i]
            cv2.circle(frame, (int(pt.x * w), int(pt.y * h)), 1, (180, 220, 180), -1)

        # Draw eye outlines (green)
        for eye_idx in (LEFT_EYE_IDX, RIGHT_EYE_IDX):
            pts = np.array(
                [[int(lms[i].x * w), int(lms[i].y * h)] for i in eye_idx],
                dtype=np.int32,
            )
            cv2.polylines(frame, [pts], True, (0, 255, 120), 1, cv2.LINE_AA)

        # Draw iris landmarks (cyan/yellow)
        if has_iris:
            for iris_idx in (LEFT_IRIS_IDX, RIGHT_IRIS_IDX):
                for idx in iris_idx:
                    p = lms[idx]
                    cv2.circle(frame, (int(p.x * w), int(p.y * h)), 2, (0, 255, 255), -1)

        # Draw nose tip (orange) and gaze direction arrow
        nx_px, ny_px = int(nose.x * w), int(nose.y * h)
        cv2.circle(frame, (nx_px, ny_px), 4, (0, 165, 255), -1)
        gx_px = int(nx_px + (norm_x - 0.5) * 140)
        gy_px = int(ny_px + (norm_y - 0.5) * 140)
        cv2.arrowedLine(
            frame, (nx_px, ny_px), (gx_px, gy_px), (255, 180, 0), 2, tipLength=0.25
        )

        # Draw HUD banner on OpenCV frame
        cv2.rectangle(frame, (8, 8), (w - 8, 66), (16, 28, 46), -1)
        cv2.putText(
            frame,
            f"Quadrant: {quadrant.upper()}  |  Ad: {ad_id or 'none'}",
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (120, 255, 180),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Norm: ({norm_x:.2f}, {norm_y:.2f})  Landmarks: {len(lms)}  Yaw:{head_yaw:+.2f} Pitch:{head_pitch:+.2f}",
            (16, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        key_landmarks = {}
        for name, idx in KEY_FACE_IDX.items():
            if idx < len(lms):
                p = lms[idx]
                key_landmarks[name] = [round(p.x, 4), round(p.y, 4), round(p.z, 4)]

        return {
            "norm_x": norm_x,
            "norm_y": norm_y,
            "screen_x": screen_x,
            "screen_y": screen_y,
            "quadrant_index": quadrant_index,
            "quadrant": quadrant,
            "ad_id": ad_id,
            "left_iris": [round(l_iris.x, 4), round(l_iris.y, 4)],
            "right_iris": [round(r_iris.x, 4), round(r_iris.y, 4)],
            "nose": [round(nose.x, 4), round(nose.y, 4)],
            "head_yaw": round(head_yaw, 4),
            "head_pitch": round(head_pitch, 4),
            "key_landmarks": key_landmarks,
        }
