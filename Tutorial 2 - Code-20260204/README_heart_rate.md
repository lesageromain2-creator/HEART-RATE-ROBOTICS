# Non-contact heart rate from webcam

System to **record the user's face** with the laptop camera and **estimate heart rate (BPM)** using **non-contact, automated cardiac pulse measurement** based on:

- **Video imaging** of the face (ROI)
- **Blind source separation (ICA)** on RGB traces from the face region

Pipeline follows the ECAM LaSalle diagram and the methodology from:

- **Poh, M.-Z., McDuff, D. J., Picard, R. W.** (2010). *Non-contact, automated cardiac pulse measurements using video imaging and blind source separation.* Optics Express 18(10), 10762–10774.

## Pipeline (4 phases)

1. **Acquisition**  
   Video → Grab frames → Detect face (Haar cascade) → Crop ROI (center 60% width, full height of face box).

2. **Signal extraction**  
   Compute **spatial average** of R, G, B over the face ROI for each frame → store temporal series.

3. **Signal processing**  
   Compute temporal mean/std → **Normalize** → **ICA** (FastICA, 3 components) → Select component with strongest power in HR band (or use green channel only).

4. **Spectral analysis**  
   **FFT** → find **peak** in [0.75, 4] Hz (45–240 BPM) → **Heart rate (BPM)**. Optional artifact rejection: reject large jumps (>12 BPM) between successive estimates.

## Setup

```bash
pip install -r requirements.txt
```

Requires: `opencv-python`, `numpy`, `scipy`, `scikit-learn`.

## Usage

**Live webcam (default camera):**

```bash
python heart_rate_webcam.py
```

- First **30 s** of data fill the buffer; then BPM is updated every **1 s** (sliding window).
- Green box = detected face; yellow = ROI used for RGB average.
- Press **q** to quit.

**Options:**

```text
--camera 0          Camera index (default 0)
--fps 15            Target FPS (default 15, as in paper)
--buffer 30         Window duration in seconds (default 30)
--shift 1           Shift between estimates in seconds (default 1)
--green-only        Use green channel only (no ICA), faster but less robust
--record FILE       Record webcam video to FILE (e.g. output.avi)
```

**Example with recording:**

```bash
python heart_rate_webcam.py --record video_recorded.avi
```

## Files

| File | Role |
|------|------|
| `heart_rate_webcam.py` | Live webcam capture, face detection, ROI, spatial average, buffer, display and optional recording |
| `hr_pipeline.py` | Core pipeline: normalize → ICA → FFT → peak → BPM (and green-only path) |
| `requirements.txt` | Python dependencies |
| Existing `.m` files | Original MATLAB implementation (images from pre-extracted frames) |

## Notes

- **Lighting**: Better results with stable, sufficient ambient light (as in the paper).
- **Motion**: ICA improves robustness to small head movements; large motion can still corrupt estimates.
- **Clinical use**: This is a prototype for teaching/research. Do not use as sole basis for medical decisions.
