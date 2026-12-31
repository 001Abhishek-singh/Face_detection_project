"""STEP 4: Live webcam verification.

    python verify_live.py
Keys:  v = verify (photo lekar check karega)     q = quit
"""
import argparse
import random
import shutil
import time

import cv2
import numpy as np

import config
import data
from camera import open_camera, center_crop, GUI_HINT


def prepare_verification_images(n):
    """Original me tum 50 positive photos manually verification_images me copy karte the. Ab auto."""
    existing = config.list_images(config.VERIF_DIR)
    if existing:
        return existing
    pos = config.list_images(config.POS_DIR)
    if not pos:
        raise SystemExit("[ERROR] application_data/verification_images khali hai aur data/positive me bhi photos nahi hain.\n"
                         "Pehle collect_images.py chalao.")
    for p in random.Random(0).sample(pos, min(n, len(pos))):
        shutil.copy(p, config.VERIF_DIR / p.name)
    print(f"{min(n, len(pos))} positive photos verification_images me copy ho gayi.")
    return config.list_images(config.VERIF_DIR)


def verify(model, ver_array, detection_threshold, verification_threshold):
    inp = data.load_image(str(config.INPUT_IMG_PATH)).numpy()
    batch = {"input_img": np.repeat(inp[None], len(ver_array), axis=0),
             "validation_img": ver_array}
    preds = model.predict(batch, batch_size=32, verbose=0).reshape(-1)     # ek hi baar me sab predict
    detection = int(np.sum(preds > detection_threshold))
    ratio = detection / len(ver_array)
    return ratio > verification_threshold, detection, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--detection-threshold", type=float, default=0.5,
                    help="ek image ko 'match' manne ke liye min score")
    ap.add_argument("--verification-threshold", type=float, default=0.5,
                    help="kitne % verification images match honi chahiye")
    ap.add_argument("--num-verification", type=int, default=50)
    args = ap.parse_args()

    if not config.MODEL_PATH.exists():
        raise SystemExit(f"[ERROR] Trained model nahi mila: {config.MODEL_PATH}\nPehle chalao:  python train.py")

    from model import load_trained_model          # TensorFlow yahin load hoga
    config.make_dirs()
    ver_paths = prepare_verification_images(args.num_verification)
    ver_array = data.load_images_array(ver_paths)
    model = load_trained_model()
    cap = open_camera(args.camera)
    print("Camera chalu. 'v' dabao verify ke liye, 'q' quit.")

    text, color, until = "", (255, 255, 255), 0.0
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        crop = center_crop(frame)
        key = cv2.waitKey(10) & 0xFF
        if key == ord("v"):
            cv2.imwrite(str(config.INPUT_IMG_PATH), crop)
            ok, hits, preds = verify(model, ver_array, args.detection_threshold, args.verification_threshold)
            text = f"{'VERIFIED' if ok else 'UNVERIFIED'} ({hits}/{len(ver_array)})"
            color = (0, 200, 0) if ok else (0, 0, 255)
            until = time.time() + 3
            print(text, "| avg score:", round(float(preds.mean()), 3))
        elif key == ord("q"):
            break

        shown = crop.copy()
        if time.time() < until:
            cv2.putText(shown, text, (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imshow("Verification  (v / q)", shown)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except cv2.error:
        raise SystemExit(GUI_HINT)
