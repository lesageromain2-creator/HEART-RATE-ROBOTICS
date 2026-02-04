"""
Non-contact heart rate from laptop webcam.
Pipeline: Video -> Face detection -> Crop ROI (center 60% width, full height) ->
Spatial average R,G,B -> Normalize -> ICA -> Spectral peak -> BPM.
Based on Poh et al. (MIT) and ECAM LaSalle diagram.
"""
import argparse
import time
import cv2
import numpy as np
from collections import deque
from hr_pipeline import process_buffer_to_bpm

# Pipeline parameters (paper)
BUFFER_DURATION_S = 30.0   # moving window (paper: 30 s)
BUFFER_SHIFT_S = 1.0       # shift between estimates (paper: 1 s, 96.7% overlap)
FPS_TARGET = 15             # paper: 15 fps
HR_FREQ_RANGE = (0.75, 4.0) # Hz -> [45, 240] BPM

# ROI: use center 60% width and full height of face box (paper)
ROI_WIDTH_FRAC = 0.6
ROI_WIDTH_OFFSET_FRAC = 0.2  # start at 20% from left -> center 60%


def get_face_detector():
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(path)


def detect_face(frame: np.ndarray, detector) -> tuple[int, int, int, int] | None:
    """Returns (x, y, width, height) of face box or None. Uses previous if no face (caller keeps state)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=5,
        minSize=(80, 80),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    if len(faces) == 0:
        return None
    # Single subject: take largest; multiple: take first (caller can track closest to previous)
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    return (int(x), int(y), int(w), int(h))


def roi_from_face(x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    """Center 60% width, full height (paper)."""
    x0 = x + int(ROI_WIDTH_OFFSET_FRAC * w)
    w0 = int(ROI_WIDTH_FRAC * w)
    return (x0, y, w0, h)


def spatial_average_bgr(frame: np.ndarray, x: int, y: int, w: int, h: int) -> tuple[float, float, float]:
    """BGR spatial mean over ROI (OpenCV uses BGR). Returns (b, g, r) for pipeline (we store as R,G,B)."""
    roi = frame[y : y + h, x : x + w, :]
    if roi.size == 0:
        return 0.0, 0.0, 0.0
    b = float(np.mean(roi[:, :, 0]))
    g = float(np.mean(roi[:, :, 1]))
    r = float(np.mean(roi[:, :, 2]))
    return r, g, b  # pipeline expects R, G, B


def run(
    camera_id: int = 0,
    fps: float = FPS_TARGET,
    buffer_duration: float = BUFFER_DURATION_S,
    buffer_shift: float = BUFFER_SHIFT_S,
    use_green_only: bool = False,
    record_path: str | None = None,
):
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, fps)
    actual_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    if actual_fps < 1:
        actual_fps = fps

    detector = get_face_detector()
    n_buffer = int(buffer_duration * actual_fps)
    n_shift = int(buffer_shift * actual_fps)
    rgb_buffer: deque = deque(maxlen=n_buffer)
    last_face: tuple[int, int, int, int] | None = None
    last_bpm: float | None = None
    last_process_time = 0.0
    writer = None
    if record_path:
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(record_path, fourcc, actual_fps, (640, 480))

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if record_path and writer is not None:
                writer.write(frame)

            # Face detection; reuse last if no face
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
                # Draw face box (full) and ROI (center 60%)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), (0, 255, 255), 1)

            # Process every buffer_shift seconds when we have enough samples
            t = time.perf_counter()
            if len(rgb_buffer) >= n_buffer and (t - last_process_time) >= buffer_shift:
                last_process_time = t
                rgb = np.array(rgb_buffer, dtype=np.float64)
                bpm = process_buffer_to_bpm(rgb, actual_fps, prev_bpm=last_bpm, use_green_only=use_green_only)
                if bpm > 0:
                    last_bpm = bpm
                # Drop oldest n_shift to implement sliding window
                for _ in range(min(n_shift, len(rgb_buffer))):
                    if rgb_buffer:
                        rgb_buffer.popleft()

            # Display
            if last_bpm is not None:
                cv2.putText(
                    frame,
                    f"HR: {last_bpm:.0f} bpm",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 0, 255),
                    2,
                )
            cv2.putText(
                frame,
                f"Buffer: {len(rgb_buffer)}/{n_buffer}",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 200, 200),
                1,
            )
            cv2.imshow("Heart rate (face ROI)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Non-contact heart rate from webcam (Poh et al. / ECAM pipeline)."
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--fps", type=float, default=FPS_TARGET, help="Target FPS")
    parser.add_argument("--buffer", type=float, default=BUFFER_DURATION_S, help="Window duration (s)")
    parser.add_argument("--shift", type=float, default=BUFFER_SHIFT_S, help="Shift between estimates (s)")
    parser.add_argument("--green-only", action="store_true", help="Use green channel only (no ICA)")
    parser.add_argument("--record", type=str, default=None, metavar="FILE", help="Record video to file")
    args = parser.parse_args()
    run(
        camera_id=args.camera,
        fps=args.fps,
        buffer_duration=args.buffer,
        buffer_shift=args.shift,
        use_green_only=args.green_only,
        record_path=args.record,
    )


if __name__ == "__main__":
    main()
