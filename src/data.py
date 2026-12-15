import random
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def split_files(root, seed=42):
    def collect(split):
        paths, labels = [], []
        for i, name in enumerate(CLASSES):
            files = sorted(p for p in (Path(root) / split / name).glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if not files:
                raise ValueError(f"No images in {split}/{name}")
            paths.extend(str(p) for p in files)
            labels.extend([i] * len(files))
        return paths, labels
    paths, labels = collect("train")
    train_x, val_x, train_y, val_y = train_test_split(paths, labels, test_size=0.2,
                                                     random_state=seed, stratify=labels)
    test_x, test_y = collect("test")
    return {"train": (train_x, train_y), "val": (val_x, val_y), "test": (test_x, test_y)}


def make_datasets(root, seed=42, batch_size=32, augment=False, transfer=False, print_counts=False):
    splits = split_files(root, seed)
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal", seed=seed),
        tf.keras.layers.RandomRotation(0.1, seed=seed+1),
        tf.keras.layers.RandomZoom(0.1, seed=seed+2)])

    def read(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=1, expand_animations=False)
        image = tf.image.resize(image, (48, 48)) / 255.0
        return image, tf.one_hot(label, len(CLASSES))

    datasets = {}
    for name, (paths, labels) in splits.items():
        if print_counts:
            print(name, dict(zip(CLASSES, np.bincount(labels, minlength=7))), "total:", len(labels))
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE)
        if name == "train":
            ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
        ds = ds.batch(batch_size)
        if augment and name == "train":
            ds = ds.map(lambda x, y: (augmentation(x, training=True), y))
        if transfer:
            # MobileNet expects RGB images scaled to [-1, 1].
            ds = ds.map(lambda x, y: (tf.image.resize(tf.image.grayscale_to_rgb(x), (224, 224)) * 2 - 1, y),
                        num_parallel_calls=tf.data.AUTOTUNE)
        else:
            ds = ds.map(lambda x, y: (tf.map_fn(tf.image.per_image_standardization, x), y),
                        num_parallel_calls=tf.data.AUTOTUNE)
        datasets[name] = ds.prefetch(tf.data.AUTOTUNE)
    return datasets
