"""STEP 3: Siamese model train karo.

    python train.py
    python train.py --epochs 30 --pairs-per-class 1500
"""
import argparse
import matplotlib
matplotlib.use("Agg")          # bina GUI ke plot save ho sake
import matplotlib.pyplot as plt
import tensorflow as tf

import config
import data
from model import make_siamese_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--pairs-per-class", type=int, default=1000)
    ap.add_argument("--train-split", type=float, default=0.7)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    for gpu in tf.config.list_physical_devices("GPU"):       # GPU OOM se bachne ke liye
        tf.config.experimental.set_memory_growth(gpu, True)

    config.make_dirs()
    anchors = config.list_images(config.ANC_DIR)
    positives = config.list_images(config.POS_DIR)
    negatives = config.list_images(config.NEG_DIR)
    print(f"anchor={len(anchors)}  positive={len(positives)}  negative={len(negatives)}")

    problems = []
    if len(negatives) < 10:
        problems.append("negatives nahi hain  ->  python setup_data.py")
    if len(anchors) < 10:
        problems.append("anchor photos kam hain  ->  python collect_images.py  (key 'a')")
    if len(positives) < 10:
        problems.append("positive photos kam hain  ->  python collect_images.py  (key 'p')")
    if problems:
        raise SystemExit("\n[ERROR] Training se pehle:\n  - " + "\n  - ".join(problems))
    if min(len(anchors), len(positives)) < 100:
        print("[WARN] 100 se kam photos hain; accuracy kharab aa sakti hai. 200-300 lo.")

    train_pairs, test_pairs = data.build_train_test_pairs(
        anchors, positives, negatives, args.pairs_per_class, args.train_split, args.seed)
    train_ds = data.make_dataset(train_pairs, args.batch_size, training=True)
    test_ds = data.make_dataset(test_pairs, args.batch_size, training=False)
    print(f"train pairs={len(train_pairs)}  test pairs={len(test_pairs)}")

    model = make_siamese_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(args.lr),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")])
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(config.MODEL_PATH), monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ]
    history = model.fit(train_ds, validation_data=test_ds, epochs=args.epochs, callbacks=callbacks)

    model.save(str(config.MODEL_PATH))
    print("\nFinal test metrics:")
    res = model.evaluate(test_ds, return_dict=True, verbose=0)
    print({k: round(float(v), 4) for k, v in res.items()})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ("loss", "accuracy")):
        ax.plot(history.history.get(key, []), label="train")
        ax.plot(history.history.get("val_" + key, []), label="test")
        ax.set_title(key)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(str(config.HISTORY_PLOT))
    print(f"Model saved: {config.MODEL_PATH}\nPlot saved: {config.HISTORY_PLOT}")
    print("Agla step:  python verify_live.py")


if __name__ == "__main__":
    main()
