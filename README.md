# AI Webcam ASCII Studio

Real-time webcam → AI-segmented, AI-filtered ASCII art desktop app, built with OpenCV, MediaPipe Selfie Segmentation, NumPy-vectorized ASCII conversion, and a multithreaded Tkinter GUI.

## Features
- **AI Segmentation** (MediaPipe Selfie Segmentation): Full Frame / Person Only / Background Removed / Cyber Mask
- **AI Filters**: Normal / Cartoon (bilateral + adaptive threshold edges) / Edge (Canny) / Cyberpunk (saturation+glow blend)
- **Vectorized ASCII Engine** with live density slider and locked aspect ratio
- **Haar Cascade Face Tracking** with live highlight box
- **Save current ASCII frame** to `.txt`
- **Dark / Light theme toggle**
- **Live FPS counter**, multithreaded so the GUI never blocks on webcam/AI inference

## Run

```bash
pip install -r requirements.txt
python ascii_studio.py
```

## Architecture

A background `CaptureWorker` thread owns the webcam and the full AI/CV pipeline
(filters → segmentation → face tracking → ASCII conversion), writing results into
a lock-protected `SharedResult`. The Tkinter main thread polls that result every
~33ms via `root.after()` and only performs cheap widget updates — keeping the UI
responsive regardless of inference time. GUI controls write into a lock-protected
`Settings` object that the worker reads live, so changes apply without restarting
the capture loop.
