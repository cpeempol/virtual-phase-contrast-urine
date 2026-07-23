# Virtual Phase Contrast Conversion for Urinary Sediment

Simple GitHub-ready code for the proposed U-Net-based virtual phase contrast conversion model.

This minimal repository contains only the proposed method:

- load paired brightfield and true phase contrast images
- split image pairs into training, validation, and held-out test sets
- extract 256 × 256 paired patches
- train the proposed U-Net model
- use composite loss: MAE + SSIM loss + gradient loss
- generate full-size virtual phase contrast images using sliding-window inference
- evaluate using RMSE%, MAE, PSNR, SSIM, and histogram cosine angle
- optional Gradio demo

## Expected image naming

Place paired PNG images in one folder:

```text
sample001_b.png   # brightfield input
sample001_p.png   # true phase contrast reference
sample002_b.png
sample002_p.png
```

The research image dataset is not included because public sharing is restricted by ethics approval conditions.

## Installation

```bash
pip install -r requirements.txt
```

## Train the proposed U-Net model

```bash
python proposed_method.py train --data_dir data/VS3 --output_dir output_unet --augment
```

Default settings:

- patch size: 256 × 256
- split: 80% training, 10% validation, 10% held-out test
- batch size: 8
- epochs: 20
- optimizer: Adam, learning rate 1e-3
- best checkpoint: highest validation SSIM

## Evaluate on held-out test set

```bash
python proposed_method.py evaluate \
  --data_dir data/VS3 \
  --model_path output_unet/best_model.keras \
  --output_dir output_eval
```

## Predict a folder of brightfield images

```bash
python proposed_method.py predict \
  --input_dir data/brightfield_examples \
  --model_path output_unet/best_model.keras \
  --output_dir output_predictions
```

Input files for prediction should end with `_b.png`.

## Run Gradio demo

```bash
python proposed_method.py app --model_path output_unet/best_model.keras
```

This demo is for research and educational purposes only.
