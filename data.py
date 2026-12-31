"""Dataset banana: pairs (anchor, image, label). Label 1 = same person, 0 = different."""
import random
import numpy as np
import config


# ---------- pure python (TensorFlow ki zaroorat nahi) ----------
def split_list(items, train_ratio, rng):
    items = list(items)
    rng.shuffle(items)
    k = max(1, min(len(items) - 1, round(len(items) * train_ratio)))
    return items[:k], items[k:]


def sample_n(items, n, rng):
    """n items; kam hon to repeat karta hai (augmentation har baar alag banata hai)."""
    items = list(items)
    return rng.sample(items, n) if len(items) >= n else rng.choices(items, k=n)


def make_pairs(anchors, positives, negatives, n_per_class, rng):
    pairs = []
    for a, p in zip(sample_n(anchors, n_per_class, rng), sample_n(positives, n_per_class, rng)):
        pairs.append((a, p, 1.0))
    for a, n in zip(sample_n(anchors, n_per_class, rng), sample_n(negatives, n_per_class, rng)):
        pairs.append((a, n, 0.0))
    rng.shuffle(pairs)
    return pairs


def build_train_test_pairs(anchors, positives, negatives, pairs_per_class=1000,
                           train_ratio=0.7, seed=42):
    """Fix: original me shuffle() har epoch dobara hota tha, to train/test data mix ho jata tha (leakage).
    Ab pehle IMAGES ko train/test me baantte hain, phir pairs banate hain."""
    rng = random.Random(seed)
    a_tr, a_te = split_list(anchors, train_ratio, rng)
    p_tr, p_te = split_list(positives, train_ratio, rng)
    n_tr, n_te = split_list(negatives, train_ratio, rng)
    n_train = max(1, round(pairs_per_class * train_ratio))
    n_test = max(1, pairs_per_class - n_train)
    return (make_pairs(a_tr, p_tr, n_tr, n_train, rng),
            make_pairs(a_te, p_te, n_te, n_test, rng))


# ---------- TensorFlow part ----------
def load_image(path):
    import tensorflow as tf
    data = tf.io.read_file(path)
    img = tf.io.decode_image(data, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, (config.IMG_SIZE, config.IMG_SIZE))
    return img / 255.0


def load_images_array(paths):
    return np.stack([load_image(str(p)).numpy() for p in paths])


def _augment(img):
    import tensorflow as tf
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, 0.1)
    img = tf.image.random_contrast(img, 0.8, 1.2)
    img = tf.image.random_saturation(img, 0.8, 1.2)
    return tf.clip_by_value(img, 0.0, 1.0)


def make_dataset(pairs, batch_size=16, training=False):
    import tensorflow as tf
    a = [str(p[0]) for p in pairs]
    v = [str(p[1]) for p in pairs]
    y = np.array([[p[2]] for p in pairs], dtype="float32")     # shape (N,1) => model output se match
    ds = tf.data.Dataset.from_tensor_slices((a, v, y))
    if training:
        ds = ds.shuffle(len(pairs), reshuffle_each_iteration=True)

    def _map(a_path, v_path, label):
        ia, iv = load_image(a_path), load_image(v_path)
        if training:
            ia, iv = _augment(ia), _augment(iv)
        return {"input_img": ia, "validation_img": iv}, label

    return ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)
