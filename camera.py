import sys
import cv2
import config


def open_camera(index=0):
    """Webcam kholta hai. Original code mein index 4 tha (sirf author ke PC par chalta tha); default ab 0 hai."""
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        raise SystemExit(
            f"\n[ERROR] Camera index {index} nahi khula.\n"
            "  - Dusra index try karo:  --camera 1  (ya 2)\n"
            "  - Koi aur app (Zoom/Meet) camera use kar rahi ho to band karo\n"
            "  - Mac: System Settings > Privacy > Camera me Terminal/VS Code ko allow karo\n")
    return cap


def center_crop(frame, size=config.CROP_SIZE):
    """Frame ke beech se size x size crop (chhota frame ho to square crop + resize)."""
    h, w = frame.shape[:2]
    if h < size or w < size:
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        return cv2.resize(frame[y0:y0 + side, x0:x0 + side], (size, size))
    y0, x0 = (h - size) // 2, (w - size) // 2
    return frame[y0:y0 + size, x0:x0 + size]


GUI_HINT = (
    "\n[ERROR] OpenCV window nahi khol paya. Sabse common reason: 'opencv-python-headless' installed hai.\n"
    "Fix:\n  pip uninstall -y opencv-python-headless opencv-contrib-python\n"
    "  pip install --force-reinstall opencv-python\n")
