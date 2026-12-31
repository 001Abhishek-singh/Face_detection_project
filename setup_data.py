"""STEP 1: folders banata hai aur LFW dataset (dusre logon ki photos = negatives) tayyar karta hai.

    python setup_data.py                      # lfw.tgz khud download karega
    python setup_data.py --lfw-tgz path/to/lfw.tgz   # agar tumne manually download kiya ho
"""
import argparse
import random
import tarfile
import urllib.request
from pathlib import Path

import config


def download(url, dest):
    def hook(blocks, block_size, total):
        if total > 0:
            print(f"\r  downloading... {min(100, blocks * block_size * 100 / total):5.1f}%", end="", flush=True)
    urllib.request.urlretrieve(url, str(dest), hook)
    print()


def extract_negatives(tgz, n, seed):
    rng = random.Random(seed)
    is_img = lambda m: (m.isfile() and m.name.lower().endswith((".jpg", ".jpeg"))
                        and not Path(m.name).name.startswith("."))
    with tarfile.open(tgz, "r:*") as tar:
        names = [m.name for m in tar.getmembers() if is_img(m)]
    if not names:
        raise SystemExit("[ERROR] Is tgz me koi jpg image nahi mili. Sahi lfw.tgz hai?")
    rng.shuffle(names)
    chosen = set(names[:n])
    saved = 0
    with tarfile.open(tgz, "r:*") as tar:           # ek hi pass me sirf chuni hui images nikalo
        for m in tar:
            if m.name in chosen and is_img(m):
                f = tar.extractfile(m)
                if f is not None:
                    (config.NEG_DIR / Path(m.name).name).write_bytes(f.read())
                    saved += 1
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw-tgz", default=None, help="lfw.tgz ka path (optional)")
    ap.add_argument("--max-negatives", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="negatives dobara banao")
    args = ap.parse_args()

    config.make_dirs()
    print("Folders ready:", config.DATA_DIR, "|", config.APP_DIR, "|", config.MODELS_DIR)

    existing = len(config.list_images(config.NEG_DIR))
    if existing >= args.max_negatives and not args.force:
        print(f"Negatives already maujood hain ({existing}). Skip.")
        return

    tgz = Path(args.lfw_tgz) if args.lfw_tgz else config.ROOT / "lfw.tgz"
    if not tgz.exists():
        print(f"lfw.tgz download ho raha hai (~110 MB): {config.LFW_URL}")
        try:
            download(config.LFW_URL, tgz)
        except Exception as e:
            if tgz.exists():
                tgz.unlink()
            raise SystemExit(
                f"\n[ERROR] Download fail: {e}\n"
                f"Manually download karo: {config.LFW_URL}\n"
                f"File ko is folder me rakho: {config.ROOT}  (naam: lfw.tgz)\n"
                "phir dobara chalao:  python setup_data.py")
    print("Images nikal rahe hain (1-2 minute lag sakte hain)...")
    saved = extract_negatives(tgz, args.max_negatives, args.seed)
    print(f"Done: {saved} negative images -> {config.NEG_DIR}")
    print("\nAgla step:  python collect_images.py")


if __name__ == "__main__":
    main()
