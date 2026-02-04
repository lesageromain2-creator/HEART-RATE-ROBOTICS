"""
Run the heart-rate pipeline on a pre-recorded video file (e.g. video.mkv).
Output: BPM per window and optional plot, same logic as heart_rate_webcam.py.
"""
import argparse
import cv2
import numpy as np
from collections import deque
from hr_pipeline import process_buffer_to_bpm

BUFFER_DURATION_S = 30.0
BUFFER_SHIFT_S = 1.0
ROI_WIDTH_FRAC = 0.6
ROI_WIDTH_OFFSET_FRAC = 0.2


def get_face_detector():
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(path)


def detect_face(frame, detector):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray, scaleFactor=1.05, minNeighbors=5, minSize=(80, 80), flags=cv2.CASCADE_SCALE_IMAGE
    )
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    return (int(x), int(y), int(w), int(h))


def roi_from_face(x, y, w, h):
    x0 = x + int(ROI_WIDTH_OFFSET_FRAC * w)
    w0 = int(ROI_WIDTH_FRAC * w)
    return (x0, y, w0, h)


def spatial_average_bgr(frame, x, y, w, h):
    roi = frame[y : y + h, x : x + w, :]
    if roi.size == 0:
        return 0.0, 0.0, 0.0
    r = float(np.mean(roi[:, :, 2]))
    g = float(np.mean(roi[:, :, 1]))
    b = float(np.mean(roi[:, :, 0]))
    return r, g, b


def run(video_path: str, buffer_duration: float = BUFFER_DURATION_S, buffer_shift: float = BUFFER_SHIFT_S, use_green_only: bool = False):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    n_buffer = int(buffer_duration * fps)
    n_shift = int(buffer_shift * fps)
    detector = get_face_detector()
    rgb_buffer = deque(maxlen=n_buffer)
    last_face = None
    last_bpm = None
    hr_list = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        face = detect_face(frame, detector)
        if face is None:
            face = last_face
        else:
            last_face = face
        if face is not None:
            x, y, w, h = face
            rx, ry, rw, rh = roi_from_face(x, y, w, h)
            r, g, b = spatial_average_bgr(frame, rx, ry, rw, rh)
            rgb_buffer.append([r, g, b])
        if len(rgb_buffer) >= n_buffer:
            rgb = np.array(rgb_buffer, dtype=np.float64)
            bpm = process_buffer_to_bpm(rgb, fps, prev_bpm=last_bpm, use_green_only=use_green_only)
            if bpm > 0:
                last_bpm = bpm
            hr_list.append(bpm)
            for _ in range(min(n_shift, len(rgb_buffer))):
                if rgb_buffer:
                    rgb_buffer.popleft()
        frame_idx += 1
    cap.release()
    return hr_list, fps


def main():
    parser = argparse.ArgumentParser(description="Heart rate from pre-recorded video file.")
    parser.add_argument("video", help="Path to video file (e.g. video.mkv)")
    parser.add_argument("--buffer", type=float, default=BUFFER_DURATION_S)
    parser.add_argument("--shift", type=float, default=BUFFER_SHIFT_S)
    parser.add_argument("--green-only", action="store_true")
    parser.add_argument("--plot", action="store_true", help="Plot HR over time")
    args = parser.parse_args()
    hr_list, fps = run(args.video, args.buffer, args.shift, args.green_only)
    if not hr_list:
        print("No heart rate estimates (need at least one full buffer).")
        return
    for i, bpm in enumerate(hr_list):
        t_s = i * args.shift
        print(f"t = {t_s:.1f} s  ->  HR = {bpm:.0f} bpm")
    print(f"\nMean HR = {np.mean(hr_list):.1f} bpm, std = {np.std(hr_list):.1f} bpm")
    if args.plot:
        try:
            import matplotlib.pyplot as plt
            t = np.arange(len(hr_list)) * args.shift
            plt.figure()
            plt.plot(t, hr_list, "o-")
            plt.xlabel("Time (s)")
            plt.ylabel("Heart rate (bpm)")
            plt.title("Heart rate from video")
            plt.grid(True)
            plt.show()
        except ImportError:
            print("Install matplotlib for --plot.")


if __name__ == "__main__":
    main()
