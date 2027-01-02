# Automated Rooftop Solar PV Mapping & Capacity Estimation

**Course:** Computer Vision (AI447) — First Semester 2026/2027  
**Institution:** Jordan University of Science and Technology (JUST), Artificial Intelligence Department  
**Instructor:** Dr. Abdullah Al-Amaren  
**Team Members:**
- Hamza Mohammed Alkaabneh (`170985`)
- Sulieman Jum'ah Alwardat (`170096`)
- Shihab Ramadan Albattah (`168257`)

---

## Overview

This repository contains the complete training, evaluation, and interactive deployment pipeline for **pixel-level rooftop solar photovoltaic (PV) semantic segmentation** and **physical surface area ($\text{m}^2$) / peak capacity ($\text{kWp}$) estimation** on the public [BDAPPV](https://huggingface.co/datasets/gabrielkasmi/bdappv) satellite and aerial dataset.

We compare two parameter-matched segmentation paradigms—**DeepLabV3+ (ResNet-50, 26.68M params)** and **SegFormer (MiT-B2, 24.72M params)**—across **three distinct experimental tracks**, plus an interactive **Streamlit web application** for single-image and batch inference with uncertainty heatmaps.

### Summary of the Three Project Versions (Tracks)

| Version / Track | Drive / Repo Location | Training Data Used | Loss Function | Checkpoint Suffix | Best Google Test IoU (SegFormer) |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **1. Masked-Only** | `AI447_Solar_PV/` (root) | Positive tiles only (`has_mask == True`: 9,741 train / 1,627 val) | Unweighted `BCE + Dice` | `*_best.pth` | *0.8904 Val IoU (S3, positive tiles)* |
| **2. FULL (Unweighted)** | `AI447_Solar_PV/full/` | Full dataset incl. empty tiles (20,707 train / 3,817 val) | Unweighted `BCE + Dice` | `*_best(FULL).pth` | **0.8484** (S2) / 0.8230 (D2) |
| **3. Balanced (Primary)** | `AI447_Solar_PV/AI447_Solar_PV_Balanced/` | Full dataset incl. empty tiles (20,707 train / 3,817 val) | Weighted `BCE(pos_weight=5.0) + Tversky(Dice)` | `*_best(Balanced).pth` | **0.8860** (S3) / 0.8466 (D2) |

---

## Repository Structure


```text
Directory structure:
└── sulieman25-rooftop-solar-pv/
    ├── app/
    │   └── app.py
    ├── checkpoints/
    │   ├── Balanced/
    │   │   ├── D2_deeplab_adamw_3e4_cos_best(Balanced).pth
    │   │   └── S3_segformer_adamw_2e4_cos_bs32_best(Balanced).pth
    │   ├── FULL/
    │   │   ├── D2_deeplab_adamw_3e4_cos_best(FULL).pth
    │   │   └── S2_segformer_adamw_6e5_cos_best(FULL).pth
    │   └── masked/
    │       ├── D2_deeplab_adamw_3e4_cos_best.pth
    │       └── S3_segformer_adamw_2e4_cos_bs32_best.pth
    ├── logs/
    │   ├── balanced/
    │   │   ├── D1_deeplab_adamw_1e3_history(Balanced).csv
    │   │   ├── D2_deeplab_adamw_3e4_cos_history(Balanced).csv
    │   │   ├── D3_deeplab_sgd_1e2_cos_bs32_history(Balanced).csv
    │   │   ├── D_scale_25pct_history(Balanced).csv
    │   │   ├── D_scale_50pct_history(Balanced).csv
    │   │   ├── phase2_tuning_summary(Balanced).csv
    │   │   ├── phase3_capacity_benchmark(Balanced).csv
    │   │   ├── phase3_test_summary(Balanced).csv
    │   │   ├── S1_segformer_adamw_1e4_history(Balanced).csv
    │   │   ├── S2_segformer_adamw_6e5_cos_history(Balanced).csv
    │   │   ├── S3_segformer_adamw_2e4_cos_bs32_history(Balanced).csv
    │   │   ├── S_scale_25pct_history(Balanced).csv
    │   │   ├── S_scale_50pct_history(Balanced).csv
    │   │   └── Scale_S2_25_history(Balanced).csv
    │   ├── full/
    │   │   ├── D1_deeplab_adamw_1e3_history(FULL).csv
    │   │   ├── D2_deeplab_adamw_3e4_cos_history(FULL).csv
    │   │   ├── D2_deeplab_adamw_3e4_cos_history.csv
    │   │   ├── D3_deeplab_sgd_1e2_cos_bs32_history(FULL).csv
    │   │   ├── D_scale_25pct_history(FULL).csv
    │   │   ├── D_scale_50pct_history(FULL).csv
    │   │   ├── phase2_tuning_summary(FULL).csv
    │   │   ├── phase3_capacity_benchmark(FULL).csv
    │   │   ├── phase3_test_summary(FULL).csv
    │   │   ├── S1_segformer_adamw_1e4_history(FULL).csv
    │   │   ├── S2_segformer_adamw_6e5_cos_history(FULL).csv
    │   │   ├── S3_segformer_adamw_2e4_cos_bs32_history(FULL).csv
    │   │   ├── S_scale_25pct_history(FULL).csv
    │   │   └── S_scale_50pct_history(FULL).csv
    │   └── masked/
    │       ├── D1_deeplab_adamw_1e3_history.csv
    │       ├── D2_deeplab_adamw_3e4_cos_history.csv
    │       ├── D3_deeplab_sgd_1e2_cos_bs32_history.csv
    │       ├── D_scale_25pct_history.csv
    │       ├── D_scale_50pct_history.csv
    │       ├── phase2_tuning_summary.csv
    │       ├── S1_segformer_adamw_1e4_history.csv
    │       ├── S2_segformer_adamw_6e5_cos_history.csv
    │       ├── S3_segformer_adamw_2e4_cos_bs32_history.csv
    │       ├── S_scale_25pct_history.csv
    │       └── S_scale_50pct_history.csv
    └── src/
        ├── __init__.py
        ├── dataset.py
        ├── dataset_Balanced.py
        ├── dataset_FULL.py
        ├── inference.py
        ├── metrics.py
        ├── models.py
        ├── trainer.py
        └── trainer_Balanced.py
```


---

## 1. Environment Setup

### Hardware Requirements
- **Training:** NVIDIA GPU with $\ge$ 8 GB VRAM (tested on local **RTX 5060 8 GB** with PyTorch `2.11.0+cu128` and **Kaggle Tesla T4 15 GB**). All training notebooks use FP16 Automatic Mixed Precision (`torch.amp.autocast`).
- **Interactive Streamlit App:** Runs cleanly on **CPU** (no GPU required; `src/inference.py` defaults to `cpu`).

### Installation

Create a Python 3.10 or 3.11 virtual environment (or Conda environment), install PyTorch matching your CUDA version, and install the project dependencies:

```bash
# 1. Create and activate environment
conda create -n solar_pv python=3.11 -y
conda activate solar_pv

# 2. Install PyTorch (GPU example — adjust CUDA index for your driver, or install CPU-only for the app)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Install core training, evaluation, and app dependencies
pip install datasets segmentation-models-pytorch albumentations opencv-python \
            matplotlib pandas numpy pillow tqdm jupyter \
            streamlit huggingface_hub
```

> **Note:** Datasets (`gabrielkasmi/bdappv`) are streamed/downloaded automatically from Hugging Face on first run (`token=False`). Setting an optional `HF_TOKEN` environment variable avoids Hugging Face rate-limit warnings.

---

## 2. Running the Interactive Streamlit App (Fastest Start)

You do **not** need to train models from scratch to run the interactive web interface. `full/app/app.py` automatically downloads missing checkpoints from Hugging Face Hub (`sulieman25/rooftop-solar-pv`) into `full/checkpoints/`.

```bash
cd AI447_Solar_PV/full
streamlit run app/app.py
```

### App Features
- **Model Selector:** Switch between `DeepLabV3+ (ResNet-50)`, `SegFormer (MiT-B2)` (Masked-Only), `DeepLabV3+ (ResNet-50)-FULL`, and `SegFormer (MiT-B2)-FULL`.
- **Resolution (GSD) Modes:** `Google (0.10 m/px)`, `IGN (0.20 m/px)`, `Zoom + Latitude` (auto-computes GSD from web-mercator formula), `Custom GSD`, or `Unknown (pixels only)`.
- **Instant Threshold Tuning:** Raw probability maps are cached (`@st.cache_data`), so dragging the confidence threshold slider (`0.10`–`0.90`) updates masks, areas, and capacities immediately without re-running the neural network.
- **Uncertainty Heatmap & Human Review Flag:** Highlights uncertain pixels ($0.30 \le p \le 0.70$) using `COLORMAP_INFERNO` and flags high-uncertainty tiles for human inspection.
- **Single & Batch Processing:** Upload one or multiple `.png`/`.jpg`/`.jpeg` tiles to get per-image overlays and an aggregated batch summary table (total $\text{m}^2$, total $\text{kWp}$, average uncertainty, and inference time).

---

## 3. Running the Training & Evaluation Pipelines

Each track runs in strict numerical order (`01` → `02` → `03` → `04`). Every training run supports **automatic checkpoint resumption** (`resume=True` via `*_last*.pth`), so interrupted runs continue from the last completed epoch.

### Before Running Any Local Notebook: Check `PROJECT_DIR`
In Cell 1 of each notebook, verify that `PROJECT_DIR` points to the folder containing your `src/`, `checkpoints/`, `logs/`, and `figures/` subdirectories:
- **Balanced notebooks default:** `PROJECT_DIR = os.path.expanduser("~/rooftop-solar-pv-balanced")`
- **FULL notebooks default:** `PROJECT_DIR = os.path.expanduser("~/rooftop-solar-pv")`

If you cloned or downloaded the Google Drive structure directly, update `PROJECT_DIR` in Cell 1 to the absolute path of `AI447_Solar_PV/AI447_Solar_PV_Balanced` (for Balanced) or `AI447_Solar_PV/full` (for FULL).

---

### Track A: Primary — Full Dataset with Class-Balanced Loss (`Balanced`)

Uses all 20,707 training tiles (positive + negative) with `BCEWithLogitsLoss(pos_weight=5.0) + TverskyLoss(alpha=0.5, beta=0.5)`.

1. **`01_eda-Balanced.ipynb`**
   - Audits Google Train/Val/Test and IGN Test splits, pixel balance, metadata ranges, mask alignment (`01_eda_samples(Balanced).png`), negative tiles (`01_no_mask_audit(Balanced).png`), and runs a forward-pass smoke test for both models.
2. **`02_train_baseline-Balanced.ipynb`**
   - Writes `src/dataset_FULL.py`, `src/metrics.py`, and `src/models.py`.
   - Trains baselines **D1** (`DeepLabV3+`, AdamW `1e-3`, Constant) and **S1** (`SegFormer`, AdamW `1e-4`, Constant) for 25 epochs.
   - Generates baseline learning curves (`02_baseline_curves(Balanced).png`) and validation predictions (`02_baseline_val_preds(Balanced).png`).
3. **`03_tuning_and_scaling-Balanced.ipynb`**
   - Writes `src/trainer_Balanced.py`.
   - Runs hyperparameter tuning: **D2** (AdamW `3e-4`, Cosine), **D3** (SGD `1e-2`, Cosine, Eff BS 32), **S2** (AdamW `6e-5`, Cosine), and **S3** (AdamW `2e-4`, Cosine, Eff BS 32).
   - Runs dataset-size scaling on 25% and 50% training fractions (`D_scale_25pct`, `D_scale_50pct`, `S_scale_25pct`, `S_scale_50pct`).
   - Saves `logs/phase2_tuning_summary(Balanced).csv`, `figures/03_tuning_comparison(Balanced).png`, and `figures/03_dataset_scaling(Balanced).png`.
4. **`04_eval_and_capacity-Balanced.ipynb`**
   - Evaluates finalists **DeepLabV3+ (D2)** and **SegFormer (S3)** on **Google Test** (`0.10 m/px`, 3,884 tiles) and **IGN Test** (`0.20 m/px`, 2,593 tiles), both raw and with `< 1.7 m²` connected-component filtering.
   - Runs physical surface area ($\text{m}^2$) and peak capacity ($\text{kWp}$) regression against mask ground truth and BDPV metadata.
   - Saves `phase3_test_summary(Balanced).csv`, `phase3_capacity_benchmark(Balanced).csv`, `04_capacity_benchmark(Balanced).png`, `04_error_maps_google(Balanced).png`, and `04_ign_domain_shift(Balanced).png`.

---

### Track B: Ablation — Full Dataset with Unweighted Loss (`FULL`)

Located in `AI447_Solar_PV/full/notebooks/`. Uses all 20,707 training tiles with standard unweighted `BCEWithLogitsLoss + DiceLoss`.

Run in exact order:
1. `full/notebooks/01_eda-FULL.ipynb`
2. `full/notebooks/02_train_baseline-FULL.ipynb`
3. `full/notebooks/03_tuning_and_scaling-FULL.ipynb`
4. `full/notebooks/04_eval_and_capacity-FULL.ipynb` *(evaluates finalists **D2** and **S2** on Google Test and IGN Test)*

---

### Track C: Ablation — Masked-Only Positive Tiles (`Kaggle Phase 2`)

Uses only tiles with `has_mask == True` (9,741 train / 1,627 val) via `src/dataset.py` (`get_masked_split`).

- **On Kaggle:** Upload `ai447-solar-pv-phase2.ipynb`, enable **Settings → Accelerator → GPU T4 x2** and **Internet On**, then run all cells.
  - Writes `src/dataset.py`, `src/metrics.py`, `src/models.py`, and `src/trainer.py` under `/kaggle/working/AI447_Solar_PV/`.
  - Trains **D3**, **S2**, **S3** (25 epochs each) and 25%/50% scaling jobs (15 epochs, patience 5).
  - Packages all outputs into `/kaggle/working/phase2_kaggle_outputs.zip`.
- **Locally:** Pre-trained Masked-Only checkpoints (`D1`–`D3`, `S1`–`S3`, and scaling checkpoints) and source files are already stored directly under `AI447_Solar_PV/checkpoints/` and `AI447_Solar_PV/src/`.

---