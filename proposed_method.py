"""
proposed_method.py

Minimal implementation of the proposed U-Net-based virtual phase contrast
conversion method for urinary sediment microscopy.

Expected paired filenames:
    xxx_b.png = brightfield input
    xxx_p.png = true phase contrast reference

Commands:
    train       Train proposed U-Net model
    evaluate    Evaluate on held-out test images
    predict     Convert a folder of brightfield images
    app         Launch Gradio demo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras import Model, layers
from tensorflow.keras.callbacks import Callback, EarlyStopping, ReduceLROnPlateau

BRIGHT_SUFFIX = "_b.png"
PHASE_SUFFIX = "_p.png"
PRED_SUFFIX = "_pred.png"


# -----------------------------
# Data utilities
# -----------------------------

def list_pairs(data_dir: str | Path) -> List[Tuple[Path, Path]]:
    data_dir = Path(data_dir)
    bright_paths = sorted(data_dir.rglob(f"*{BRIGHT_SUFFIX}"))
    pairs = []
    missing = 0

    for b in bright_paths:
        p = Path(str(b)[:-len(BRIGHT_SUFFIX)] + PHASE_SUFFIX)
        if p.exists():
            pairs.append((b, p))
        else:
            missing += 1

    if not pairs:
        raise RuntimeError(f"No paired images found in {data_dir}")

    print(f"Brightfield images: {len(bright_paths)}")
    print(f"Complete pairs: {len(pairs)}")
    print(f"Missing pairs: {missing}")
    return pairs


def split_pairs(pairs, test_ratio=0.10, val_ratio=0.10, seed=42):
    train, test = train_test_split(pairs, test_size=test_ratio, random_state=seed, shuffle=True)
    train, val = train_test_split(train, test_size=val_ratio / (1 - test_ratio), random_state=seed, shuffle=True)
    return list(train), list(val), list(test)


def load_rgb(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0


def save_rgb(arr: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(arr, 0, 1)
    Image.fromarray((arr * 255).astype(np.uint8)).save(path)


def resize_array(arr: np.ndarray, size_hw=(256, 256)) -> np.ndarray:
    h, w = size_hw
    img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
    img = img.resize((w, h), Image.BILINEAR)
    return np.asarray(img).astype(np.float32) / 255.0


def pad_to_minimum(img: np.ndarray, min_size=256):
    h, w, _ = img.shape
    pad_h = max(0, min_size - h)
    pad_w = max(0, min_size - w)
    if pad_h == 0 and pad_w == 0:
        return img, h, w
    padded = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    return padded, h, w


def pred_name(bright_path: str | Path) -> str:
    name = Path(bright_path).name
    return name[:-len(BRIGHT_SUFFIX)] + PRED_SUFFIX if name.endswith(BRIGHT_SUFFIX) else Path(name).stem + PRED_SUFFIX


# -----------------------------
# Patch extraction and augmentation
# -----------------------------

def sample_patches(bright, phase, patch_size=256, patches_per_image=4, rng=None):
    rng = rng or np.random.default_rng(42)
    bright, _, _ = pad_to_minimum(bright, patch_size)
    phase, _, _ = pad_to_minimum(phase, patch_size)

    h, w, _ = bright.shape
    max_y = h - patch_size
    max_x = w - patch_size
    xs, ys = [], []

    for _ in range(patches_per_image):
        y = 0 if max_y == 0 else int(rng.integers(0, max_y + 1))
        x = 0 if max_x == 0 else int(rng.integers(0, max_x + 1))
        xs.append(bright[y:y + patch_size, x:x + patch_size, :])
        ys.append(phase[y:y + patch_size, x:x + patch_size, :])

    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def build_patch_dataset(pairs, patch_size=256, patches_per_image=4, seed=42):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for b_path, p_path in pairs:
        x, y = sample_patches(load_rgb(b_path), load_rgb(p_path), patch_size, patches_per_image, rng)
        xs.append(x)
        ys.append(y)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def augment_paired(x, y, seed=42):
    rng = np.random.default_rng(seed)
    xa, ya = np.empty_like(x), np.empty_like(y)
    for i in range(len(x)):
        xi, yi = x[i].copy(), y[i].copy()
        if rng.random() < 0.5:
            xi, yi = np.flip(xi, 1), np.flip(yi, 1)
        if rng.random() < 0.5:
            xi, yi = np.flip(xi, 0), np.flip(yi, 0)
        k = int(rng.integers(0, 4))
        xa[i], ya[i] = np.rot90(xi, k), np.rot90(yi, k)
    return xa, ya


# -----------------------------
# Proposed U-Net model
# -----------------------------

def conv_block(x, filters, dropout=0.0):
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    if dropout > 0:
        x = layers.Dropout(dropout)(x)
    return x


def build_unet(input_shape=(256, 256, 3)) -> Model:
    inp = layers.Input(shape=input_shape)

    c1 = conv_block(inp, 32);  p1 = layers.MaxPooling2D()(c1)
    c2 = conv_block(p1, 64);   p2 = layers.MaxPooling2D()(c2)
    c3 = conv_block(p2, 128);  p3 = layers.MaxPooling2D()(c3)
    c4 = conv_block(p3, 256, dropout=0.1); p4 = layers.MaxPooling2D()(c4)

    b = conv_block(p4, 512, dropout=0.2)

    u4 = layers.UpSampling2D(interpolation="bilinear")(b)
    d4 = conv_block(layers.Concatenate()([u4, c4]), 256)
    u3 = layers.UpSampling2D(interpolation="bilinear")(d4)
    d3 = conv_block(layers.Concatenate()([u3, c3]), 128)
    u2 = layers.UpSampling2D(interpolation="bilinear")(d3)
    d2 = conv_block(layers.Concatenate()([u2, c2]), 64)
    u1 = layers.UpSampling2D(interpolation="bilinear")(d2)
    d1 = conv_block(layers.Concatenate()([u1, c1]), 32)

    out = layers.Conv2D(3, 1, activation="sigmoid")(d1)
    return Model(inp, out, name="proposed_unet_virtual_phase_contrast")


# -----------------------------
# Composite loss
# -----------------------------

def mae_loss(y_true, y_pred):
    return tf.reduce_mean(tf.abs(y_true - y_pred))


def ssim_loss(y_true, y_pred):
    return 1.0 - tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))


def gradient_loss(y_true, y_pred):
    true_dx, true_dy = tf.image.image_gradients(y_true)
    pred_dx, pred_dy = tf.image.image_gradients(y_pred)
    return tf.reduce_mean(tf.abs(true_dx - pred_dx)) + tf.reduce_mean(tf.abs(true_dy - pred_dy))


def composite_loss(y_true, y_pred):
    return 0.70 * mae_loss(y_true, y_pred) + 0.25 * ssim_loss(y_true, y_pred) + 0.05 * gradient_loss(y_true, y_pred)


def psnr_metric(y_true, y_pred):
    return tf.reduce_mean(tf.image.psnr(y_true, y_pred, max_val=1.0))


def ssim_metric(y_true, y_pred):
    return tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))


class BestSSIMCheckpoint(Callback):
    def __init__(self, val_data, save_path):
        super().__init__()
        self.x_val, self.y_val = val_data
        self.save_path = Path(save_path)
        self.best = -np.inf

    def on_epoch_end(self, epoch, logs=None):
        pred = self.model.predict(self.x_val, verbose=0)
        val_ssim = float(np.mean(tf.image.ssim(self.y_val, pred, max_val=1.0).numpy()))
        print(f"\nEpoch {epoch + 1}: validation SSIM = {val_ssim:.4f}")
        if val_ssim > self.best:
            self.best = val_ssim
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(self.save_path)
            print(f"Saved best model: {self.save_path}")


# -----------------------------
# Full-image inference
# -----------------------------

def positions(length, patch_size=256, stride=192):
    if length <= patch_size:
        return [0]
    pos = list(range(0, length - patch_size + 1, stride))
    if pos[-1] != length - patch_size:
        pos.append(length - patch_size)
    return pos


def blending_window(patch_size=256):
    w = np.hanning(patch_size).astype(np.float32)
    win = np.outer(w, w).astype(np.float32)
    return np.maximum(win, 0.05)[..., None]


def predict_full_image(model, bright, patch_size=256, stride=192, batch_size=8):
    img, orig_h, orig_w = pad_to_minimum(bright, patch_size)
    h, w, _ = img.shape
    ys = positions(h, patch_size, stride)
    xs = positions(w, patch_size, stride)

    patches, coords = [], []
    for y in ys:
        for x in xs:
            patches.append(img[y:y + patch_size, x:x + patch_size, :])
            coords.append((y, x))

    patches = np.asarray(patches, dtype=np.float32)
    pred_patches = model.predict(patches, batch_size=batch_size, verbose=0)

    out = np.zeros_like(img, dtype=np.float32)
    weight = np.zeros_like(img, dtype=np.float32)
    win = blending_window(patch_size)

    for p, (y, x) in zip(pred_patches, coords):
        out[y:y + patch_size, x:x + patch_size, :] += p * win
        weight[y:y + patch_size, x:x + patch_size, :] += win

    out = out / np.maximum(weight, 1e-8)
    return np.clip(out[:orig_h, :orig_w, :], 0, 1)


# -----------------------------
# Metrics
# -----------------------------

def align_eval(y_true, y_pred, mode="resize256"):
    if mode == "resize256":
        return resize_array(y_true), resize_array(y_pred)
    if mode == "native":
        if y_true.shape != y_pred.shape:
            y_pred = resize_array(y_pred, (y_true.shape[0], y_true.shape[1]))
        return y_true, y_pred
    raise ValueError("eval_mode must be resize256 or native")


def histogram_cosine_angle(y_true, y_pred, bins=256):
    h1, _ = np.histogram(y_true.ravel(), bins=bins, range=(0, 1), density=True)
    h2, _ = np.histogram(y_pred.ravel(), bins=bins, range=(0, 1), density=True)
    denom = np.linalg.norm(h1) * np.linalg.norm(h2)
    if denom == 0:
        return float("nan")
    cos_sim = np.clip(np.dot(h1, h2) / denom, -1, 1)
    return float(np.degrees(np.arccos(cos_sim)))


def compute_metrics(y_true, y_pred, mode="resize256"):
    y_true, y_pred = align_eval(y_true, y_pred, mode)
    return {
        "RMSE_percent": float(np.sqrt(np.mean((y_true - y_pred) ** 2)) * 100.0),
        "MAE": float(np.mean(np.abs(y_true - y_pred))),
        "PSNR_dB": float(tf.image.psnr(y_true[None], y_pred[None], max_val=1.0).numpy()[0]),
        "SSIM": float(tf.image.ssim(y_true[None], y_pred[None], max_val=1.0).numpy()[0]),
        "Histogram_cosine_angle_deg": histogram_cosine_angle(y_true, y_pred),
    }


# -----------------------------
# Commands
# -----------------------------

def load_model(model_path):
    return tf.keras.models.load_model(
        model_path,
        custom_objects={
            "composite_loss": composite_loss,
            "psnr_metric": psnr_metric,
            "ssim_metric": ssim_metric,
        },
        compile=False,
    )


def cmd_train(args):
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pairs = list_pairs(args.data_dir)
    train_pairs, val_pairs, test_pairs = split_pairs(pairs, args.test_ratio, args.val_ratio, args.seed)
    print(f"Train: {len(train_pairs)} | Validation: {len(val_pairs)} | Test: {len(test_pairs)}")

    pd.DataFrame({
        "brightfield_path": [str(x[0]) for x in test_pairs],
        "phase_reference_path": [str(x[1]) for x in test_pairs],
    }).to_csv(out / "heldout_test_image_list.csv", index=False)

    x_train, y_train = build_patch_dataset(train_pairs, args.patch_size, args.train_patches_per_image, args.seed)
    x_val, y_val = build_patch_dataset(val_pairs, args.patch_size, args.val_patches_per_image, args.seed + 1)

    if args.augment:
        xa, ya = augment_paired(x_train, y_train, args.seed)
        x_train = np.concatenate([x_train, xa], axis=0)
        y_train = np.concatenate([y_train, ya], axis=0)

    print("Training patches:", x_train.shape)
    print("Validation patches:", x_val.shape)

    model = build_unet((args.patch_size, args.patch_size, 3))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(args.learning_rate),
        loss=composite_loss,
        metrics=[tf.keras.metrics.MeanAbsoluteError(name="MAE"), psnr_metric, ssim_metric],
    )

    callbacks = [
        BestSSIMCheckpoint((x_val, y_val), out / "best_model.keras"),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1),
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
    ]

    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(out / "last_model.keras")
    pd.DataFrame(history.history).to_csv(out / "training_history.csv", index=False)
    print("Saved:", out / "best_model.keras")


def cmd_evaluate(args):
    out = Path(args.output_dir)
    pred_dir = out / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    pairs = list_pairs(args.data_dir)
    train_pairs, val_pairs, test_pairs = split_pairs(pairs, args.test_ratio, args.val_ratio, args.seed)
    print(f"Train: {len(train_pairs)} | Validation: {len(val_pairs)} | Test: {len(test_pairs)}")

    model = load_model(args.model_path)
    rows, fig_rows = [], []

    for i, (b_path, p_path) in enumerate(test_pairs, start=1):
        bright = load_rgb(b_path)
        true_phase = load_rgb(p_path)
        pred = predict_full_image(model, bright, args.patch_size, args.stride, args.batch_size)

        pred_path = pred_dir / pred_name(b_path)
        save_rgb(pred, pred_path)

        row = {
            "image_id": b_path.name.replace(BRIGHT_SUFFIX, ""),
            "brightfield_path": str(b_path),
            "phase_reference_path": str(p_path),
            "prediction_path": str(pred_path),
            "evaluation_mode": args.eval_mode,
        }
        row.update(compute_metrics(true_phase, pred, args.eval_mode))
        rows.append(row)
        fig_rows.append((b_path, p_path, pred_path))

        if i % 20 == 0 or i == len(test_pairs):
            print(f"Evaluated {i}/{len(test_pairs)}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "evaluation_per_image.csv", index=False)

    metric_cols = ["RMSE_percent", "MAE", "PSNR_dB", "SSIM", "Histogram_cosine_angle_deg"]
    summary = df[metric_cols].agg(["mean", "std", "median", "min", "max"]).T
    summary.to_csv(out / "evaluation_summary.csv")

    pd.DataFrame({
        "brightfield_path": [str(x[0]) for x in test_pairs],
        "phase_reference_path": [str(x[1]) for x in test_pairs],
    }).to_csv(out / "test_image_list.csv", index=False)

    save_example_figure(fig_rows, out / "example_predictions.png", args.num_examples)

    with open(out / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "model_path": str(args.model_path),
            "data_dir": str(args.data_dir),
            "eval_mode": args.eval_mode,
            "training_pairs": len(train_pairs),
            "validation_pairs": len(val_pairs),
            "heldout_test_pairs": len(test_pairs),
        }, f, indent=2)

    print("\nSummary")
    print(summary)
    print("\nSaved evaluation outputs to:", out)


def save_example_figure(rows, output_path, n=8):
    rows = rows[:min(n, len(rows))]
    if not rows:
        return

    plt.figure(figsize=(12, 4 * len(rows)))
    titles = ["Brightfield input", "True phase contrast", "Generated virtual phase contrast"]

    for i, (b_path, p_path, pred_path) in enumerate(rows):
        imgs = [load_rgb(b_path), load_rgb(p_path), load_rgb(pred_path)]
        for j, (img, title) in enumerate(zip(imgs, titles)):
            plt.subplot(len(rows), 3, i * 3 + j + 1)
            plt.imshow(np.clip(img, 0, 1))
            plt.title(title)
            plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def cmd_predict(args):
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(Path(args.input_dir).rglob(f"*{BRIGHT_SUFFIX}"))
    if not paths:
        raise RuntimeError(f"No {BRIGHT_SUFFIX} files found in {args.input_dir}")

    model = load_model(args.model_path)
    for i, b_path in enumerate(paths, start=1):
        pred = predict_full_image(model, load_rgb(b_path), args.patch_size, args.stride, args.batch_size)
        save_rgb(pred, out / pred_name(b_path))
        if i % 20 == 0 or i == len(paths):
            print(f"Predicted {i}/{len(paths)}")
    print("Saved predictions to:", out)


def cmd_app(args):
    import gradio as gr

    model = load_model(args.model_path)

    def convert(image):
        if image is None:
            return None
        img = image.astype(np.float32) / 255.0
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        if img.shape[-1] == 4:
            img = img[..., :3]
        pred = predict_full_image(model, img, args.patch_size, args.stride, args.batch_size)
        return (np.clip(pred, 0, 1) * 255).astype(np.uint8)

    gr.Interface(
        fn=convert,
        inputs=gr.Image(type="numpy", label="Brightfield image"),
        outputs=gr.Image(type="numpy", label="Virtual phase contrast image"),
        title="Virtual Phase Contrast Conversion",
        description="Research and educational use only.",
    ).launch(share=args.share)


def build_parser():
    parser = argparse.ArgumentParser(description="Proposed U-Net virtual phase contrast conversion method")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train")
    train.add_argument("--data_dir", required=True)
    train.add_argument("--output_dir", default="output_unet")
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--batch_size", type=int, default=8)
    train.add_argument("--patch_size", type=int, default=256)
    train.add_argument("--train_patches_per_image", type=int, default=4)
    train.add_argument("--val_patches_per_image", type=int, default=2)
    train.add_argument("--test_ratio", type=float, default=0.10)
    train.add_argument("--val_ratio", type=float, default=0.10)
    train.add_argument("--learning_rate", type=float, default=1e-3)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--augment", action="store_true")
    train.set_defaults(func=cmd_train)

    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--data_dir", required=True)
    evaluate.add_argument("--model_path", required=True)
    evaluate.add_argument("--output_dir", default="output_eval")
    evaluate.add_argument("--test_ratio", type=float, default=0.10)
    evaluate.add_argument("--val_ratio", type=float, default=0.10)
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--patch_size", type=int, default=256)
    evaluate.add_argument("--stride", type=int, default=192)
    evaluate.add_argument("--batch_size", type=int, default=8)
    evaluate.add_argument("--eval_mode", choices=["resize256", "native"], default="resize256")
    evaluate.add_argument("--num_examples", type=int, default=8)
    evaluate.set_defaults(func=cmd_evaluate)

    predict = sub.add_parser("predict")
    predict.add_argument("--input_dir", required=True)
    predict.add_argument("--model_path", required=True)
    predict.add_argument("--output_dir", default="output_predictions")
    predict.add_argument("--patch_size", type=int, default=256)
    predict.add_argument("--stride", type=int, default=192)
    predict.add_argument("--batch_size", type=int, default=8)
    predict.set_defaults(func=cmd_predict)

    app = sub.add_parser("app")
    app.add_argument("--model_path", required=True)
    app.add_argument("--patch_size", type=int, default=256)
    app.add_argument("--stride", type=int, default=192)
    app.add_argument("--batch_size", type=int, default=8)
    app.add_argument("--share", action="store_true")
    app.set_defaults(func=cmd_app)

    return parser


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
