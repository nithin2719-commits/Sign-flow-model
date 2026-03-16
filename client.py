"""
SignFlow Local Client — runs webcam + MediaPipe locally, sends landmarks to server.

Usage:
  python client.py                              # server at localhost:8000
  python client.py --server https://your-app.onrender.com
  python client.py --camera 1                   # different webcam
"""

import argparse
import collections
import json
import os
import sys
import time

import cv2
import numpy as np
import requests

import mediapipe as mp_lib
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker, FaceLandmarkerOptions,
    HandLandmarker, HandLandmarkerOptions,
    PoseLandmarker, PoseLandmarkerOptions,
    RunningMode,
)

# ---------------------------------------------------------------
# Constants (must match server/training)
# ---------------------------------------------------------------
NUM_LANDMARKS = 92
NUM_COORDS = 3

LIPS_FACE_IDXS = np.array([
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
], dtype=np.int32)

POSE_UPPER_IDXS = np.array([0, 11, 12, 13, 14, 15, 16, 23, 24, 25], dtype=np.int32)

HAND_CONNS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17),
]


# ---------------------------------------------------------------
# Landmark Extractor (runs locally, never on server)
# ---------------------------------------------------------------
class LandmarkExtractor:
    def __init__(self, model_dir):
        self.face_available = True
        try:
            self.face_lm = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=os.path.join(model_dir, "face_landmarker.task")),
                running_mode=RunningMode.IMAGE, num_faces=1,
                min_face_detection_confidence=0.3, min_face_presence_confidence=0.3,
            ))
        except Exception:
            self.face_available = False

        self.hand_lm = HandLandmarker.create_from_options(HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(model_dir, "hand_landmarker.task")),
            running_mode=RunningMode.IMAGE, num_hands=2,
            min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3,
        ))
        self.pose_lm = PoseLandmarker.create_from_options(PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(model_dir, "pose_landmarker_heavy.task")),
            running_mode=RunningMode.IMAGE, num_poses=1,
            min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3,
        ))

    def extract(self, rgb):
        mp_img = mp_lib.Image(image_format=mp_lib.ImageFormat.SRGB,
                              data=np.ascontiguousarray(rgb))
        lm = np.zeros((NUM_LANDMARKS, NUM_COORDS), dtype=np.float32)

        face_ok = False
        if self.face_available:
            fr = self.face_lm.detect(mp_img)
            if fr.face_landmarks:
                face = fr.face_landmarks[0]
                for i, fi in enumerate(LIPS_FACE_IDXS):
                    if fi < len(face):
                        lm[i] = [face[fi].x, face[fi].y, face[fi].z]
                face_ok = True

        hr = self.hand_lm.detect(mp_img)
        if hr.hand_landmarks and hr.handedness:
            hands = []
            for hinfo, hlms in zip(hr.handedness, hr.hand_landmarks):
                label = hinfo[0].category_name
                wrist_x = hlms[0].x
                hands.append((label, wrist_x, hlms))

            if len(hands) == 2 and hands[0][0] == hands[1][0]:
                if hands[0][1] > hands[1][1]:
                    hands[0] = ("Left", hands[0][1], hands[0][2])
                    hands[1] = ("Right", hands[1][1], hands[1][2])
                else:
                    hands[0] = ("Right", hands[0][1], hands[0][2])
                    hands[1] = ("Left", hands[1][1], hands[1][2])

            for label, wrist_x, hlms in hands:
                off = 40 if label == "Left" else 61
                for li in range(min(21, len(hlms))):
                    lm[off + li] = [hlms[li].x, hlms[li].y, hlms[li].z]

        pr = self.pose_lm.detect(mp_img)
        if pr.pose_landmarks:
            pose = pr.pose_landmarks[0]
            for k, pidx in enumerate(POSE_UPPER_IDXS):
                if pidx < len(pose):
                    lm[82 + k] = [pose[pidx].x, pose[pidx].y, pose[pidx].z]

        return lm, face_ok

    def close(self):
        if self.face_available:
            self.face_lm.close()
        self.hand_lm.close()
        self.pose_lm.close()


# ---------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------
def draw_hand(frame, lm, offset, color, w, h):
    for i in range(21):
        x, y = lm[offset + i, 0], lm[offset + i, 1]
        if x > 0 or y > 0:
            cv2.circle(frame, (int(x * w), int(y * h)), 4, color, -1)
    for a, b in HAND_CONNS:
        x1, y1 = lm[offset + a, 0], lm[offset + a, 1]
        x2, y2 = lm[offset + b, 0], lm[offset + b, 1]
        if (x1 > 0 or y1 > 0) and (x2 > 0 or y2 > 0):
            cv2.line(frame, (int(x1*w), int(y1*h)), (int(x2*w), int(y2*h)), color, 2)


def draw_landmarks(frame, lm):
    h, w = frame.shape[:2]
    for i in range(40):
        x, y = lm[i, 0], lm[i, 1]
        if x > 0 or y > 0:
            cv2.circle(frame, (int(x * w), int(y * h)), 2, (0, 255, 0), -1)
    draw_hand(frame, lm, 40, (255, 150, 0), w, h)
    draw_hand(frame, lm, 61, (0, 130, 255), w, h)
    for i in range(82, 92):
        x, y = lm[i, 0], lm[i, 1]
        if x > 0 or y > 0:
            cv2.circle(frame, (int(x * w), int(y * h)), 5, (0, 255, 255), -1)


def flip_lm(lm):
    f = lm.copy()
    mask = np.any(lm != 0, axis=1)
    f[mask, 0] = 1.0 - f[mask, 0]
    return f


# ---------------------------------------------------------------
# Server call
# ---------------------------------------------------------------
def call_server(server_url, landmarks_list, top_k=5):
    """Send landmarks to the API server and return prediction dict."""
    payload = {
        "landmarks": [lm.tolist() for lm in landmarks_list],
        "top_k": top_k,
    }
    try:
        r = requests.post(f"{server_url}/predict", json=payload, timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"\r  [Server error: {e}]", end="", flush=True)
        return None


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="SignFlow Client — webcam + MediaPipe locally, prediction via server")
    parser.add_argument("--server", type=str, default="http://localhost:8000",
                        help="Server URL (e.g. http://localhost:8000 or https://your-app.onrender.com)")
    parser.add_argument("--mediapipe-dir", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "mediapipe_models"))
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    server = args.server.rstrip("/")

    # Check server is reachable
    print(f"Connecting to server: {server}")
    try:
        r = requests.get(f"{server}/health", timeout=5)
        info = r.json()
        print(f"Server OK: model_loaded={info['model_loaded']}, device={info['device']}")
    except Exception as e:
        print(f"ERROR: Cannot reach server at {server} — {e}")
        print("Start the server first:  uvicorn app.main:app --port 8000")
        sys.exit(1)

    # Get model info
    try:
        r = requests.get(f"{server}/model/info", timeout=5)
        model_info = r.json()
        print(f"Model: {model_info['num_classes']} classes, {model_info['val_accuracy']}% accuracy")
    except Exception:
        pass

    # MediaPipe
    print("Loading MediaPipe...")
    extractor = LandmarkExtractor(args.mediapipe_dir)

    # Camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        time.sleep(1)
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("ERROR: camera failed — close other apps using the camera and retry")
        extractor.close()
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    print("Camera warming up...")
    for _ in range(10):
        cap.read()

    print("\n  READY — show your hands and sign!\n")
    print("  Q = Quit  |  C = Clear  |  B = Backspace\n")

    # State
    hand_buffer = collections.deque(maxlen=60)
    cur_sign = None
    cur_conf = 0.0
    cur_top5 = []
    sentence = []
    last_added_sign = None
    sign_confirmed = False
    sign_hold_count = 0
    hands_gone_count = 0
    fps = 0.0
    fps_t = time.time()
    fps_c = 0
    frame_idx = 0
    predict_interval = 3  # every 3 frames

    while True:
        ret, bgr = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        fps_c += 1
        now = time.time()
        if now - fps_t >= 1.0:
            fps = fps_c / (now - fps_t)
            fps_c = 0
            fps_t = now

        lm, face_ok = extractor.extract(rgb)
        hands_visible = np.any(lm[40:82] != 0)

        if hands_visible:
            hand_buffer.append(lm.copy())
            hands_gone_count = 0
            if cur_sign:
                sign_hold_count += 1
                if sign_hold_count >= 8:
                    sign_confirmed = True
        else:
            hands_gone_count += 1
            if hands_gone_count == 10 and sign_confirmed and cur_sign:
                if cur_sign != last_added_sign or len(sentence) == 0:
                    sentence.append(cur_sign)
                    last_added_sign = cur_sign
                    print(f"\n  + Added: {cur_sign.upper()}  ->  Sentence: {' '.join(sentence)}")
                sign_confirmed = False
                sign_hold_count = 0
            if hands_gone_count > 20:
                hand_buffer.clear()
                cur_sign = None
                cur_conf = 0.0
                cur_top5 = []
                sign_hold_count = 0

        # Call server every N frames when we have enough data
        if frame_idx % predict_interval == 0 and len(hand_buffer) >= 5:
            result = call_server(server, list(hand_buffer))
            if result:
                cur_sign = result["sign"]
                cur_conf = result["confidence"]
                cur_top5 = [(p["sign"], p["confidence"]) for p in result["top_k"]]
                t3 = " | ".join(f"{s}:{c:.0%}" for s, c in cur_top5[:3])
                print(f"\r  >> {cur_sign.upper():20s} {cur_conf:5.0%}  [{t3}]", end="", flush=True)

        # Display
        display = cv2.flip(bgr, 1)
        display_lm = flip_lm(lm)
        draw_landmarks(display, display_lm)

        h, w = display.shape[:2]

        # Top bar
        ov = display.copy()
        cv2.rectangle(ov, (0, 0), (w, 50), (0, 0, 0), -1)
        cv2.addWeighted(ov, 0.7, display, 0.3, 0, display)
        cv2.putText(display, "SIGNFLOW", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(display, f"FPS:{fps:.0f}  Buf:{len(hand_buffer)}", (w - 150, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        cv2.putText(display, f"Server: {server}", (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100, 200, 255), 1)

        # Prediction bar
        if cur_sign and cur_conf > 0.05:
            ov2 = display.copy()
            cv2.rectangle(ov2, (0, h - 100), (w, h), (0, 0, 0), -1)
            cv2.addWeighted(ov2, 0.7, display, 0.3, 0, display)
            color = (0, 255, 100) if cur_conf > 0.4 else (0, 220, 255) if cur_conf > 0.2 else (150, 200, 255)
            cv2.putText(display, cur_sign.upper(), (12, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3)
            cv2.putText(display, f"{cur_conf:.0%}", (w - 75, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            for i, (s, c) in enumerate(cur_top5):
                y = h - 50 + i * 12
                bw = max(1, int(c * (w - 20)))
                cv2.rectangle(display, (8, y), (8 + bw, y + 8), color if i == 0 else (50, 50, 50), -1)
                cv2.putText(display, f"{s} {c:.0%}", (12, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

        # Sentence bar
        if sentence:
            ov3 = display.copy()
            cv2.rectangle(ov3, (0, 50), (w, 80), (40, 40, 40), -1)
            cv2.addWeighted(ov3, 0.8, display, 0.2, 0, display)
            cv2.putText(display, " ".join(sentence), (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 150), 2)

        cv2.putText(display, "Q:Quit  C:Clear  B:Back", (8, h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (80, 80, 80), 1)

        cv2.imshow("SIGNFLOW", display)
        frame_idx += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            break
        elif key == ord('c') or key == ord('C'):
            hand_buffer.clear()
            cur_sign = None
            cur_conf = 0.0
            cur_top5 = []
            sentence.clear()
            last_added_sign = None
            sign_confirmed = False
            sign_hold_count = 0
            print("\r  [Cleared]" + " " * 60, end="", flush=True)
        elif key == ord('b') or key == ord('B'):
            if sentence:
                removed = sentence.pop()
                last_added_sign = sentence[-1] if sentence else None
                print(f"\r  <- Removed: {removed}  ->  {' '.join(sentence)}" + " " * 20, end="", flush=True)

    print()
    cap.release()
    cv2.destroyAllWindows()
    extractor.close()
    print("Done.")


if __name__ == "__main__":
    main()
