# Kando Air Gestures

Control [Kando](https://github.com/kando-menu/kando) pie menus with webcam air gestures using **OpenCV** and **MediaPipe Tasks**.

## How It Works

- **Idle (hand open / not pinched)** → Your mouse cursor stays still.
- **Pinch (thumb + index)** → Opens Kando in the **center of your screen** and hides the cursor (macOS best-effort).
- **Pinch + drag** → Smoothly drags into Kando's slices and submenus with live animations.
- **Release pinch** → Launches the highlighted app and dismisses Kando's menu overlay.
- **Closed fist** → Ignored when idle; cancels Kando mid-pinch without launching anything.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> On the first run, `main.py` automatically downloads `hand_landmarker.task` from Google's MediaPipe model storage.

## macOS Permissions

Grant these permissions to **Terminal** / **VS Code** in **System Settings → Privacy & Security**:
- **Camera** — for webcam hand tracking
- **Accessibility** — for controlling drag gestures and sending Kando's hotkey

## Configure Kando

Make sure your Kando menu shortcut matches `KANDO_HOTKEY` in [main.py](main.py) (default: `ctrl` + `space`).

## Run

```bash
python main.py
```

Press `q` in the preview window to quit.

## Tuning

All sensitivity and smoothing constants are at the top of [main.py](main.py):
- `PINCH_DOWN_THRESHOLD` / `PINCH_UP_THRESHOLD` — pinch hysteresis band
- `PINCH_DOWN_FRAMES` / `PINCH_UP_FRAMES` — debounce frame counts
- `SMOOTHING_SLOW` / `SMOOTHING_FAST` / `DEADZONE_PX` — adaptive drag smoothing
- `DRAG_SENSITIVITY` — how far hand movement drags inside Kando
- `EDGE_MARGIN_PX` — keeps the dragged cursor away from screen corners
