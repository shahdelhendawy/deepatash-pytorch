# MNIST Classification Ablation Study & DEEPATASH Misbehaviour Testing

A structured PyTorch experimental pipeline evaluating architectural, optimization, and regularization choices on the **MNIST** handwritten digit dataset, coupled with **DEEPATASH**-inspired targeted test generation and confidence margin analysis to uncover and address model misbehaviours.

---
## Table of Contents

* [Overview](#overview)
* [Dataset & Preprocessing](#dataset--preprocessing)
* [Model Architectures](#model-architectures)
* [Experimental Methodology](#experimental-methodology)
* [Summary of Experimental Results](#summary-of-experimental-results)
* [Final Model Evaluation & Error Analysis](#final-model-evaluation--error-analysis)
* [DEEPATASH Focused Misbehaviour Testing](#deepatash-focused-misbehaviour-testing)
* [Project Structure](#project-structure)
* [How to Run](#how-to-run)

## Overview

High aggregate test accuracy on MNIST can conceal systematic weaknesses on specific writing styles, stroke thicknesses, or character orientations. This notebook addresses the problem in two stages:

1. **Controlled Ablation Studies (6 Experiments):** Systematically varies one hyperparameter or design component at a time across multiple random seeds (`SEEDS = [42, 7, 123]`) to measure validation accuracy, generalization gap, and training efficiency.

2. **Targeted Misbehaviour Discovery (`DEEPATASH`):** Analyzes prediction confidence margins on target digits and performs multi-objective search (`distance to target feature cell`, `misbehaviour margin`, and `archive sparseness`) to generate valid failure-inducing test cases and fine-tune the classifier.

## Dataset & Preprocessing

The MNIST dataset (`70,000` grayscale `28 × 28` images across classes `0–9`) is partitioned into three strict splits:

| Split | Images | Tensor Shape | Purpose | 
| ----- | ----- | ----- | ----- | 
| **Train** | 54,000 | `(54000, 1, 28, 28)` | Model parameter optimization | 
| **Validation** | 6,000 | `(6000, 1, 28, 28)` | Hyperparameter & architecture selection (last 10% of training split) | 
| **Test** | 10,000 | `(10000, 1, 28, 28)` | Final untouched evaluation & `DEEPATASH` seed pool | 

* **Pixel Scaling:** Pixel intensities are scaled to `[0.0, 1.0]` by dividing by `255.0` without mean/std standardization so inputs remain directly compatible with `DEEPATASH` feature extractors and contour perturbations.

* **Exploratory Findings:** `80.88%` of training pixels are `0` (dark background), with a pixel mean of `0.1307` and standard deviation of `0.3082`. Class counts are balanced across all digits (`~4,872–6,112` per class in train; `~892–1,135` in test).

## Model Architectures

* **`FlexCNN` (Default Baseline):** Matches the reference classifier (`1,218,634` trainable parameters) with two `3 × 3` convolutional layers (`64 → 64` filters), `2 × 2` max-pooling, dropout (`p = 0.5`), and a `128`-unit dense hidden layer followed by `10` output logits. Supports swappable activations, channel widths, dropout rates, and `BatchNorm2d`.

* **`MLP`:** A two-hidden-layer fully connected network (`256 → 128`, `235,146` parameters) used to contrast spatial feature extraction against flattened inputs.

## Experimental Methodology

Every ablation follows a **one-factor-at-a-time** protocol (`5` epochs per run, averaged over `3` seeds `[42, 7, 123]`) while tracking:

* `val_acc_best` / `val_acc_final` & `val_acc_std`

* `val_loss_final` & `train_acc_final`

* `overfit_gap` (`train_acc_final - val_acc_final`)

* `time_s` (wall-clock training time on GPU)

> **GPU Memory Handling for Full-Batch `GD`:** Passing all `54,000` training samples through `FlexCNN` in a single forward pass exceeds standard GPU VRAM (`>8.7 GiB` activation memory). Full-batch `GD` is executed via gradient accumulation (`loss / n_batches`) across micro-batches with a single `optimizer.step()` per epoch, preserving exact full-batch gradient updates without `CUDA OutOfMemoryError`.

## Summary of Experimental Results

### Baseline Reference (`12` Epochs, `ReLU`, `Adam lr=1e-3`, `batch_size=128`)

* **Validation Accuracy:** `0.9922` (`val_loss = 0.0312`)

* **Training Accuracy:** `0.9884` (`train_loss = 0.0364`, training time `~40.3–46.4s` on CUDA)

### Best Configuration per Experiment (`5` Epochs, Multi-Seed)

| Experiment | Best Configuration | Parameters | Best Val Acc | Final Val Loss | Overfit Gap | Time (s) | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Exp 1: Activation** | `relu` (`leaky_relu` tied) | 1,218,634 | **0.9909** | 0.0367 | \-0.0106 | 16.45 | 
| **Exp 2: Learning Rate** | `lr=0.001` (`lr=0.003` tied) | 1,218,634 | **0.9901** | 0.0370 | \-0.0098 | 17.85 | 
| **Exp 3: Optimizer** | `adam (lr=0.001)` | 1,218,634 | **0.9899** | 0.0363 | \-0.0093 | 17.79 | 
| **Exp 4: Regularization** | `dropout=0.25` | 1,218,634 | **0.9909** | 0.0352 | \-0.0008 | 17.89 | 
| **Exp 5: Architecture** | `CNN deeper [32,64,128]` | 2,076,554 | **0.9916** | 0.0320 | \-0.0075 | 33.13 | 
| **Exp 6: Batch Size** | `batch=32` | 1,218,634 | **0.9916** | 0.0343 | \-0.0099 | 25.54 | 

### Key Takeaways

* **Activations:** Non-saturating activations (`ReLU`, `LeakyReLU`, `GELU` at `~0.9907–0.9909`) outperform `Tanh` (`0.9859`) and `Sigmoid` (`0.9688`) due to healthier gradient propagation.

* **Learning Rate:** `1e-3` and `3e-3` converge cleanly (`0.9901`), whereas `1e-2` destabilizes training (`0.6909`, `std = 0.4143`).

* **Optimizers:** Adaptive and momentum-based optimizers (`Adam`: `0.9899`, `RMSprop`: `0.9894`, `SGD+Momentum`: `0.9885`, `Adagrad`: `0.9872`) substantially outpace vanilla `SGD` (`0.9601`) within 5 epochs.

* **Architecture:** All convolutional variants (`0.9894–0.9916`) outperform the `MLP` baseline (`0.9792`) by preserving 2D spatial structure.

## Final Model Evaluation & Error Analysis

Evaluated once on the held-out `10,000`-image test set after `12` epochs:

| Model | Parameters | Test Loss | Test Accuracy | Misclassified Samples | 
| ----- | ----- | ----- | ----- | ----- | 
| **Baseline** | 1,218,634 | 0.0268 | **0.9924** | 76 / 10,000 | 
| **Final** | 1,218,634 | **0.0246** | **0.9932** | **68 / 10,000** | 

## DEEPATASH Focused Misbehaviour Testing

To inspect failure modes beyond aggregate accuracy, the notebook analyzes target class **`5`** (`892` test images) using the confidence margin:

$$
\text{Confidence} = P(5) - \max_{c \neq 5} P(c)
$$

* **Original Test Set (`digit = 5`):** `7` misbehaviours (`confidence < 0`) and `6` borderline predictions (`0 <= confidence < 0.5`).

* **Guided Test Generation:** Starting from valid digit-`5` seeds, `DEEPATASH` mutates active stroke contours within validity bounds (`0 < normalized_distance < 2`) and guides candidates toward a target behavioral feature cell (`luminosity` in `[60, 120]`, `orientation` slope in `[-1.5, -0.3]`), maintaining a diverse archive (`dist <= 1`) of failure-inducing test cases (`TC` and `TT`) for downstream fine-tuning.

## Project Structure

```
├── data/                        # Downloaded MNIST dataset
├── models/
│   └── mnist_best.pt            # Saved weights of the final trained model
├── results/
│   ├── exp1_activation.csv
│   ├── exp2_learning_rate.csv
│   ├── exp3_optimizer.csv
│   ├── exp4_regularization.csv
│   ├── exp5_architecture.csv
│   ├── exp6_batch_size.csv
│   ├── all_experiments_combined.csv
│   └── final_test_summary.csv
├── figures/                     # Saved training curves, bar charts, confusion matrix & histograms
├── project_outputs.zip          # Bundled CSV results
└── project_figures.zip          # Bundled visualization plots

```

## How to Run

1. **Dependencies:** Python `3.10+`, `torch`, `torchvision`, `numpy`, `pandas`, and `matplotlib`.

2. **Quick Verification Mode:** Set `QUICK_TEST = True` in Cell 1 to run a 1-epoch smoke test across all cells.

3. **Full Reproduction:** Set `QUICK_TEST = False` (`EPOCHS_BASELINE = 12`, `EPOCHS_EXP = 5`, `SEEDS = [42, 7, 123]`) and run all cells sequentially. GPU (`CUDA`) is detected automatically.
---

## Implemented by **Team Pika**:
* **Amira Mohamed**
* **Eman Abdelrahman**
* **Hagar Mahmoud**
* **Shahd Alhindawy**
