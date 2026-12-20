import os
import time
import urllib.request
import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

try:
    import Quartz
    _HAS_QUARTZ = True
except ImportError:
    _HAS_QUARTZ = False

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Must match the hotkey configured in Kando to open your pie menu.
KANDO_HOTKEY = ("ctrl", "space")

# Pinch thresholds (normalized distance between thumb tip and index tip).
# Wider hysteresis prevents Kando from flickering open/closed.
PINCH_DOWN_THRESHOLD = 0.042
PINCH_UP_THRESHOLD = 0.085

# Consecutive frames required to confirm state changes (debounce)
PINCH_DOWN_FRAMES = 3
PINCH_UP_FRAMES = 5
FIST_CANCEL_FRAMES = 4

# Adaptive smoothing for silky drag animations (0 = raw, 1 = frozen).
# Slow movements get heavier smoothing to remove jitter; fast moves stay snappy.
SMOOTHING_SLOW = 0.82
SMOOTHING_FAST = 0.35
SMOOTHING_SPEED_PX = 80.0
DEADZONE_PX = 2.0

# Keep dragged cursor away from screen corners so PyAutoGUI's failsafe never triggers
EDGE_MARGIN_PX = 20

# How strongly hand drag distance translates to cursor movement inside Kando.
DRAG_SENSITIVITY = 1.6

# Camera settings
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# MediaPipe Tasks hand landmarker model (auto-downloaded on first run)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# Landmark indices for thumb tip and index finger tip
THUMB_TIP = 4
INDEX_FINGER_TIP = 8

# Other fingers (tip, pip) used to ignore closed-fist poses
MIDDLE_TIP, MIDDLE_PIP = 12, 10
RING_TIP, RING_PIP = 16, 14
PINKY_TIP, PINKY_PIP = 20, 18

# Hand skeleton connections for drawing the preview overlay
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

SCREEN_W, SCREEN_H = pyautogui.size()


def ensure_model():
    """Download the MediaPipe hand landmarker model if it is not present."""
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading hand landmarker model to {MODEL_PATH}...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete.")


def create_landmarker() -> vision.HandLandmarker:
    ensure_model()
    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    return vision.HandLandmarker.create_from_options(options)


def draw_hand_landmarks(frame, landmarks):
    h, w, _ = frame.shape
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (255, 255, 255), 2)
    for x, y in points:
        cv2.circle(frame, (x, y), 4, (0, 200, 255), -1)


def trigger_kando():
    """Send the configured hotkey to open Kando's pie menu."""
    pyautogui.hotkey(*KANDO_HOTKEY)


def hide_cursor():
    """Best-effort hide of the macOS system cursor while dragging in Kando."""
    if _HAS_QUARTZ:
        try:
            Quartz.CGDisplayHideCursor(Quartz.CGMainDisplayID())
        except Exception:
            pass


def show_cursor():
    """Restore the macOS system cursor."""
    if _HAS_QUARTZ:
        try:
            Quartz.CGDisplayShowCursor(Quartz.CGMainDisplayID())
        except Exception:
            pass


def landmark_distance(lm1, lm2) -> float:
    return float(np.hypot(lm1.x - lm2.x, lm1.y - lm2.y))


def is_fist(landmarks) -> bool:
    """Return True when middle, ring, and pinky fingers are all curled."""
    curled_middle = landmarks[MIDDLE_TIP].y > landmarks[MIDDLE_PIP].y
    curled_ring = landmarks[RING_TIP].y > landmarks[RING_PIP].y
    curled_pinky = landmarks[PINKY_TIP].y > landmarks[PINKY_PIP].y
    return curled_middle and curled_ring and curled_pinky


def map_to_screen(x_norm: float, y_norm: float) -> tuple[float, float]:
    """Map normalized webcam coordinates (0..1) to screen pixels."""
    sx = np.clip(x_norm * SCREEN_W, 0, SCREEN_W - 1)
    sy = np.clip(y_norm * SCREEN_H, 0, SCREEN_H - 1)
    return float(sx), float(sy)


def main():
    landmarker = create_landmarker()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        landmarker.close()
        raise RuntimeError(
            "Could not open webcam. Check Camera permissions in System Settings."
        )

    is_pinching = False
    pinch_down_count = 0
    pinch_up_count = 0
    fist_count = 0
    anchor_hand_x, anchor_hand_y = 0.0, 0.0
    anchor_cursor_x, anchor_cursor_y = SCREEN_W / 2, SCREEN_H / 2
    smooth_x, smooth_y = SCREEN_W / 2, SCREEN_H / 2
    prev_time = time.time()
    start_time = prev_time

    print("Kando Air Gestures running.")
    print(f"Pinch to open Kando ({' + '.join(KANDO_HOTKEY)}), drag to aim, release to launch.")
    print("Press 'q' in the preview window to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            # Mirror horizontally so movement matches what you see
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - start_time) * 1000)

            results = landmarker.detect_for_video(mp_image, timestamp_ms)

            status = "No hand"
            status_color = (180, 180, 180)
            pinch_dist = 0.0

            if results.hand_landmarks:
                hand_landmarks = results.hand_landmarks[0]
                draw_hand_landmarks(frame, hand_landmarks)

                thumb_tip = hand_landmarks[THUMB_TIP]
                index_tip = hand_landmarks[INDEX_FINGER_TIP]

                pinch_dist = landmark_distance(thumb_tip, index_tip)

                # Midpoint between thumb and index tip (normalized 0..1)
                mid_x = (thumb_tip.x + index_tip.x) / 2
                mid_y = (thumb_tip.y + index_tip.y) / 2

                # Ignore closed-fist poses so curling all fingers doesn't trigger a pinch
                fist = is_fist(hand_landmarks)
                if fist:
                    fist_count += 1
                else:
                    fist_count = 0

                if not is_pinching:
                    if not fist and pinch_dist < PINCH_DOWN_THRESHOLD:
                        pinch_down_count += 1
                    else:
                        pinch_down_count = 0
                    pinch_up_count = 0
                else:
                    if pinch_dist > PINCH_UP_THRESHOLD:
                        pinch_up_count += 1
                    else:
                        pinch_up_count = 0
                    pinch_down_count = 0

                # Pinch state machine with hysteresis + frame debouncing:
                # Only move the cursor while pinched (relative drag from pinch start).
                if fist_count >= FIST_CANCEL_FRAMES:
                    if is_pinching:
                        is_pinching = False
                        pyautogui.press("escape")
                        pyautogui.mouseUp(button="left")
                        show_cursor()
                    status = "Fist ignored (open fingers to pinch)"
                    status_color = (180, 180, 180)
                elif not is_pinching and pinch_down_count >= PINCH_DOWN_FRAMES:
                    is_pinching = True
                    pinch_down_count = 0
                    anchor_hand_x, anchor_hand_y = mid_x, mid_y
                    # Always open Kando in the center of the screen
                    anchor_cursor_x, anchor_cursor_y = SCREEN_W / 2, SCREEN_H / 2
                    smooth_x, smooth_y = anchor_cursor_x, anchor_cursor_y
                    hide_cursor()
                    pyautogui.moveTo(anchor_cursor_x, anchor_cursor_y)
                    # 1. Pinch starts -> open Kando and hold left mouse button for drag animations
                    trigger_kando()
                    time.sleep(0.08)
                    pyautogui.mouseDown(button="left")
                    status = "PINCH: Kando opened (drag to select)"
                    status_color = (0, 255, 0)
                elif is_pinching and pinch_up_count >= PINCH_UP_FRAMES:
                    is_pinching = False
                    pinch_up_count = 0
                    # 2. Pinch released -> release drag to launch the highlighted app
                    pyautogui.mouseUp(button="left")
                    time.sleep(0.05)
                    # Dismiss Kando's menu overlay (keeps Kando running in the background)
                    pyautogui.press("escape")
                    show_cursor()
                    status = "RELEASE: Launched app & closed menu"
                    status_color = (0, 200, 255)
                elif is_pinching:
                    dx = (mid_x - anchor_hand_x) * SCREEN_W * DRAG_SENSITIVITY
                    dy = (mid_y - anchor_hand_y) * SCREEN_H * DRAG_SENSITIVITY
                    target_x = float(np.clip(anchor_cursor_x + dx, EDGE_MARGIN_PX, SCREEN_W - 1 - EDGE_MARGIN_PX))
                    target_y = float(np.clip(anchor_cursor_y + dy, EDGE_MARGIN_PX, SCREEN_H - 1 - EDGE_MARGIN_PX))

                    move_dist = float(np.hypot(target_x - smooth_x, target_y - smooth_y))
                    if move_dist > DEADZONE_PX:
                        # Blend smoothing based on hand speed for fluid, lag-free drag
                        t = min(move_dist / SMOOTHING_SPEED_PX, 1.0)
                        alpha = SMOOTHING_SLOW + (SMOOTHING_FAST - SMOOTHING_SLOW) * t
                        smooth_x = alpha * smooth_x + (1.0 - alpha) * target_x
                        smooth_y = alpha * smooth_y + (1.0 - alpha) * target_y
                        pyautogui.moveTo(smooth_x, smooth_y)
                    status = "DRAGGING in Kando..."
                    status_color = (0, 255, 0)
                else:
                    status = "Idle (pinch to open Kando)"
                    status_color = (255, 255, 255)

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            cv2.putText(
                frame,
                status,
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                status_color,
                2,
            )
            cv2.putText(
                frame,
                f"Pinch dist: {pinch_dist:.3f} | FPS: {fps:.0f}",
                (12, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (220, 220, 220),
                1,
            )

            cv2.imshow("Kando Air Gestures", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        show_cursor()
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()
