"""STEP 2: webcam se apni photos lo.

    python collect_images.py            # camera 0
    python collect_images.py --camera 1

Keys:   a = anchor photo save     p = positive photo save     q = quit
(Key dabaye rakhoge to lagatar photos save hongi.)
Kam se kam 200-300 anchor aur 200-300 positive lo. Thoda angle / light / expression badalte raho.
"""
import argparse
import uuid
import cv2

import config
from camera import open_camera, center_crop, GUI_HINT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    config.make_dirs()
    cap = open_camera(args.camera)
    n_anc = len(config.list_images(config.ANC_DIR))
    n_pos = len(config.list_images(config.POS_DIR))
    fails = 0
    print("Camera chalu. a=anchor, p=positive, q=quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            fails += 1
            if fails > 100:
                raise SystemExit("[ERROR] Camera se frame nahi aa raha.")
            continue
        fails = 0
        crop = center_crop(frame)

        # Fix: original me har loop me 3 baar waitKey() tha, isse keys miss ho jaati thi. Ab sirf ek baar.
        key = cv2.waitKey(1) & 0xFF
        if key == ord("a"):
            cv2.imwrite(str(config.ANC_DIR / f"{uuid.uuid1()}.jpg"), crop)
            n_anc += 1
        elif key == ord("p"):
            cv2.imwrite(str(config.POS_DIR / f"{uuid.uuid1()}.jpg"), crop)
            n_pos += 1
        elif key == ord("q"):
            break

        shown = crop.copy()
        cv2.putText(shown, f"anchor:{n_anc} positive:{n_pos}", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imshow("Image Collection  (a / p / q)", shown)

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved -> anchor: {n_anc}, positive: {n_pos}")
    print("Agla step:  python train.py")


if __name__ == "__main__":
    try:
        main()
    except cv2.error:
        raise SystemExit(GUI_HINT)
