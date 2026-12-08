"""Sample an MP4 across its running time and measure visible facial landmarks."""

import math

import cv2
import mediapipe as mp
import numpy as np


def analyze_posture(video_path, max_frames=60):
    capture = cv2.VideoCapture(str(video_path))
    total = 0
    tilts = []
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= 0:
            return {"frames_sampled": 0, "facing_camera_ratio": None, "avg_head_tilt_deg": None}
        positions = np.linspace(0, count - 1, min(count, max_frames), dtype=int)
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1) as mesh:
            for position in positions:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
                ok, frame = capture.read()
                if not ok:
                    continue
                height, width = frame.shape[:2]
                if width > 640:
                    frame = cv2.resize(frame, (640, max(1, round(height * 640 / width))))
                result = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                total += 1
                if result.multi_face_landmarks:
                    landmarks = result.multi_face_landmarks[0].landmark
                    left, right = landmarks[33], landmarks[263]
                    dy = (right.y - left.y) * height
                    dx = (right.x - left.x) * width
                    tilts.append(math.degrees(math.atan2(abs(dy), abs(dx))))
    except cv2.error as exc:
        raise ValueError("Could not read the video frames.") from exc
    finally:
        capture.release()
    return {
        "frames_sampled": total,
        "facing_camera_ratio": len(tilts) / total if total else None,
        "avg_head_tilt_deg": round(sum(tilts) / len(tilts), 1) if tilts else None,
    }
