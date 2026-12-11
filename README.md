# 2D and 3D MRI Masked Reconstruction Experiments

A collection of research experiments exploring how deep-learning models can reconstruct deliberately hidden regions of MRI images and volumes. The repository contains a 2D slice-based diffusion model, two different 3D diffusion approaches, a 3D masked autoencoder, and an ANTs-based MRI registration utility.

These are separate experiments rather than one end-to-end application. The alignment utility may be useful when preparing 3D data, but each model has its own input format, preprocessing steps, configuration and output structure.

> **Scope:** The models are trained to reconstruct artificial masked regions from surrounding image context. They are not complete-MRI synthesis systems, lesion detectors, segmentation models or clinically validated diagnostic tools. Reconstruction metrics describe performance on the artificial masks used by each experiment; they do not establish clinical performance.

## Repository contents

| File | Experiment | Input | Main purpose |
|---|---|---|---|
| `MRI_ANTS.py` | MRI registration | 3D `.nii` volumes | Registers moving scans to a reference template using ANTs SyN registration. |
| `MB_Diffusion_test_extended_GREY_sig_V2.py` | 2D masked diffusion | Grayscale `.jpg`, `.jpeg` or `.png` slices | Learns to reconstruct masked regions in individual 2D images using reverse diffusion. |
| `MRI_DF_MODEL.py` | 3D masked diffusion (earlier model) | 3D NIfTI scans named `aligned_norm.nii.gz` | Uses a recurrent residual 3D U-Net to reconstruct cuboid regions with DDIM sampling. |
| `MRI_R2UPP_RESIDUAL_DIFFUSION_V2.py` | 3D R2U++ residual diffusion (V2) | Neurite-OASIS-style dataset containing 414 `aligned_norm.nii.gz` scans | Uses a multiscale coarse prior and residual diffusion to reconstruct masked 3D blocks. |
| `mri_masked_autoencoder.py` | 3D masked autoencoder | 3D `.nii` or `.nii.gz` scans | Predicts a missing cuboid in one forward pass, without a diffusion process. |

## How masked reconstruction works

A training sample contains an image or 3D volume, a selected region to hide, and a binary mask describing which values are available to the model. In the 3D experiments, the model normally receives a smaller block cropped from the full scan, with a cuboid-shaped hole inside it.

For the 3D models and the 2D diffusion model, the mask convention is:

- `1` = known / observed pixels or voxels.
- `0` = missing region to reconstruct.

The loss is calculated over the missing region so that the model is trained to predict the hidden content rather than simply copy the visible input. During reconstruction, known values are retained from the original input. The diffusion models progressively denoise the missing area; the autoencoder predicts it directly.

## Choosing an experiment

- **2D slice experiment:** use `MB_Diffusion_test_extended_GREY_sig_V2.py` when working with exported 2D image slices and wanting to study masked reconstruction in a 2D setting.
- **Earlier 3D diffusion experiment:** use `MRI_DF_MODEL.py` for the original 3D diffusion pipeline and its recurrent residual U-Net.
- **Newer 3D diffusion experiment:** use `MRI_R2UPP_RESIDUAL_DIFFUSION_V2.py` for the R2U++ residual-diffusion approach, multiscale prior, throughput benchmark, checkpoint resume and configurable DDIM evaluation.
- **Non-diffusion 3D baseline:** use `mri_masked_autoencoder.py` to compare direct one-pass reconstruction against diffusion-based reconstruction. It also provides a separate inference command for a supplied scan and cuboid mask.
- **Registration:** use `MRI_ANTS.py` only when you need to register source scans to a reference template. It is not a model-training script.

## Environment setup

Use a Python environment with a PyTorch build compatible with the GPU and driver stack on the machine. Install PyTorch and, where required, `torchvision` using the instructions for the relevant CUDA or ROCm platform. The scripts use PyTorch's `torch.cuda` API; ROCm-enabled PyTorch builds also expose their GPU through this API.

A broad set of the additional packages used across the repository can be installed with:

```bash
python -m pip install numpy pandas matplotlib pillow scipy scikit-learn tqdm timm nibabel antspyx monai torchmetrics
```

Install only the packages needed by the experiment you intend to run if you prefer a smaller environment:

| Script | Additional packages used |
|---|---|
| `MRI_ANTS.py` | `antspyx`, `tqdm` |
| `MB_Diffusion_test_extended_GREY_sig_V2.py` | `numpy`, `pandas`, `matplotlib`, `pillow`, `scipy`, `scikit-learn`, `tqdm`, `timm`, `torchvision` |
| `MRI_DF_MODEL.py` | `numpy`, `pandas`, `matplotlib`, `scipy`, `scikit-learn`, `tqdm`, `timm`, `nibabel`, `antspyx`, `monai`, `torchmetrics`, `torchvision` |
| `MRI_R2UPP_RESIDUAL_DIFFUSION_V2.py` | `numpy`, `scikit-learn`, `nibabel`, `monai`, `matplotlib` |
| `mri_masked_autoencoder.py` | `numpy`, `nibabel`, `monai`, `tqdm`, `matplotlib` |

The 2D diffusion and earlier 3D diffusion scripts explicitly stop if `torch.cuda.is_available()` is false. For those scripts, verify that PyTorch can see the GPU before starting a long run:

```bash
python -c "import torch; print(torch.__version__); print('GPU available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU detected')"
```

The R2U++ experiment includes a CPU synthetic self-test and a CPU option for debugging, but full 3D training is intended for a suitable GPU. The autoencoder can run on CPU, although GPU training is recommended.

---

## 1. MRI registration — `MRI_ANTS.py`

### What it does

This script registers a collection of 3D MRI scans to a selected reference image using ANTsPy. The reference is treated as the fixed image and each dataset scan as a moving image. ANTs performs SyN (symmetric normalisation) registration and the script saves the warped moving image to the output directory.

This is a spatial-registration utility: it does not train a reconstruction model, create masks or normalise scan intensities.

### Data requirements and configuration

Edit the three paths near the top of `MRI_ANTS.py` before running:

```python
input_dir = "/path/to/source_scans"
output_dir = "/path/to/registered_scans"
template_path = "/path/to/reference_template.nii"
```

The script recursively searches `input_dir` for files ending in **`.nii`**. It currently does not include `.nii.gz` files. Each registered image is written to `output_dir` using the original filename. Existing output files are skipped, so delete an output file before rerunning registration for that scan.

The output directory is flat rather than preserving the source folder structure. Keep source filenames unique; otherwise, scans with identical basenames can map to the same output filename.

### Run

```bash
python MRI_ANTS.py
```

### Output and compatibility notes

Registered volumes are written directly into the configured output directory. The script does not rename them to `aligned_norm.nii.gz`, perform intensity normalisation, or create the folder structure expected by the R2U++ and earlier 3D diffusion scripts. Additional preparation or renaming may therefore be required before using these registered files with those experiments.

---

## 2. 2D masked diffusion — `MB_Diffusion_test_extended_GREY_sig_V2.py`

### What it does

This experiment operates on individual grayscale 2D images rather than complete 3D volumes. Images are loaded from a directory tree, converted to grayscale, resized to `192 × 256`, centre-cropped to `128 × 128`, converted to tensors and normalised to `[-1, 1]`.

A local square region is hidden using the mask-location metadata associated with each sample. Its position and dimensions are derived from the sample's dot coordinates, patch size and block size; the current mask-generation function does not use the `masking_percentage` argument to determine the final region. The diffusion process adds Gaussian noise only to the hidden region while retaining the known pixels. A 2D U-Net-style denoiser receives the noisy image, diffusion timestep and mask. Its architecture includes residual processing, attention and encoder-decoder skip connections.

During training, the network predicts the noise in the masked region and the loss is restricted to that region. At reconstruction time, the script starts the masked region from a highly noised state and iteratively applies reverse diffusion steps. The visible region is preserved during sampling.

### Data requirements and configuration

The data directory must contain image files with one of these extensions: `.jpg`, `.jpeg` or `.png`. The loader searches recursively through subdirectories and uses the containing directory as the group for the train/validation/test split.

Edit `Training_data_folder` near the beginning of the script:

```python
Training_data_folder = "/path/to/exported_2d_mri_slices"
```

The main settings are also defined near the start of the file:

```python
patch_size = 7
block_size = 1
masking_percentage = 0.20
img_size = (192, 256)
number_of_epochs = 1801
lr_option = 4e-5
CPU_num_workers = 1
GPU_batch_size = 35
T = 1000
```

These are source-code settings rather than command-line arguments. The defaults are computationally demanding, particularly the batch size and 1,000-step diffusion process. Adjust them in the script to suit the available GPU memory and the size of the dataset.

### Run

After setting the data path and reviewing the settings:

```bash
python MB_Diffusion_test_extended_GREY_sig_V2.py
```

### Outputs

The script writes model weights and plots to the current working directory. The final weights include:

- `MB_GREY_SIG_V2_raw_final.pt`
- `MB_GREY_SIG_V2_EMA_final.pt`

It also saves PSNR plots, including `PSNR_EMA_MODEL_Testing_data.png`, and training/validation visualisations. Run it from a dedicated experiment directory if you want to keep the generated files separate from the source code.

---

## 3. Earlier 3D masked diffusion — `MRI_DF_MODEL.py`

### What it does

This is the earlier 3D masked-diffusion experiment. It loads a full MRI volume, samples a 3D block and places a cuboid-shaped missing region inside that block. The model is conditioned on the noisy block, the known context, the mask, the diffusion timestep and spatial information describing the block and mask locations in the original volume.

The denoiser is a recurrent residual 3D U-Net with attention and skip connections. During training, Gaussian noise is added at a sampled diffusion timestep while known voxels are retained. The network predicts the diffusion target and the loss focuses on the hidden voxels, with optional additional loss terms controlled by environment variables.

For evaluation, the script uses DDIM sampling to reconstruct the hidden region. It reports masked-region PSNR and 3D SSIM and saves reconstructed NIfTI examples and metric plots.

### Data requirements

The dataset root is currently assigned directly in the script:

```python
Training_data_folder = "/home/blayne/Desktop/MRI/Neurite-OASIS"
```

Change this path to the location of your dataset. The data-discovery code recursively looks for files named exactly **`aligned_norm.nii.gz`**. It groups scans by their containing directory and creates a subject-level train/validation/test split (70% / 20% / 10%, with seed 42).

The model reads NIfTI data and applies per-volume min-max intensity scaling. The input data should already be spatially consistent and prepared as the expected aligned/normalised volumes.

### Run

The script does not define a command-line parser. Configure the dataset path in the source file, then set optional run parameters through environment variables:

```bash
export MRI_EXP_NAME="df_model_experiment"
export MRI_BLOCK_SIZE=48
export MRI_BATCH_SIZE=4
export MRI_EPOCHS=51
export MRI_NUM_WORKERS=4
export MRI_AMP=auto

python MRI_DF_MODEL.py
```

Useful environment variables include:

| Variable | Default | Description |
|---|---:|---|
| `MRI_EXP_NAME` | `speed_tuned_mask_guided` | Name of the experiment subdirectory under `runs/`. |
| `MRI_BLOCK_SIZE` | `48` | Edge length of the cubic 3D training block. |
| `MRI_BATCH_SIZE` | `4` | Training/evaluation batch size. |
| `MRI_EPOCHS` | `51` | Number of training epochs. |
| `MRI_NUM_WORKERS` | `4` | Data-loader worker count; must be at least 1 in the current script. |
| `MRI_AMP` | `auto` | Mixed precision mode: `auto`, `bf16`, `fp16` or `off`. |
| `MRI_PATCHES_PER_SUBJECT` | `1` | Number of training patches sampled per subject per epoch. |
| `MRI_MIN_MASK_BORDER` | `4` | Minimum margin between the cuboid mask and block edge. |
| `MRI_USE_INTERP_PRIOR` | `0` | Enables the optional interpolation prior when set to `1`. |
| `MRI_HIGH_NOISE_FRACTION` | `0` | Fraction of training examples drawn from the configured high-noise range. |
| `MRI_HIGH_NOISE_START` | `75` | Start timestep for high-noise sampling. |
| `MRI_GRAD_LOSS_WEIGHT` | `0` | Optional gradient-consistency loss weight. |

The script also contains independent architecture switches for mask-guided skips and recurrent input injection. Their settings are read from the source near the other `MRI_...` environment variables.

### Outputs

Runs are written to:

```text
runs/<MRI_EXP_NAME>/
```

Typical outputs include `mri_last.pt`, `raw_final.pt`, `ema_final.pt`, loss/PSNR/SSIM plots and a `recon_outputs/` directory containing reconstructed test examples. The run directory is created automatically.

---

## 4. R2U++ residual diffusion V2 — `MRI_R2UPP_RESIDUAL_DIFFUSION_V2.py`

### What it does

This is the newer 3D diffusion experiment. It works on 3D MRI blocks and uses an R2U++-style recurrent residual U-Net with attention and dense skip connections. Its main distinction from the earlier 3D diffusion model is the use of a **coarse reconstruction prior** and residual diffusion: rather than asking the denoiser to generate the entire missing signal directly, the model learns a residual correction to a preliminary estimate.

The default multiscale prior is built from observed voxels only. It combines information from several smoothing scales to create a coarse estimate inside the missing cuboid, while retaining the observed voxels exactly. The denoiser is conditioned on the noisy diffusion state, visible context, binary mask, timestep, normalised global location and mask size. During reconstruction, DDIM sampling progressively refines the missing region around the prior.

Training uses a velocity-prediction objective together with clean-image MSE and L1 reconstruction terms. An optional gradient term can also be enabled. The experiment maintains an exponential moving average (EMA) model and selects its best checkpoint using validation DDIM PSNR.

### Data requirements

By default, the script looks for the dataset at:

```text
~/Desktop/MRI/Neurite-OASIS
```

Override this with `MRI_DATA_DIR`. It recursively searches for files named exactly **`aligned_norm.nii.gz`**. The current split function expects exactly 414 scan files in 414 distinct subject folders and checks that the resulting split is 289 training, 83 validation and 42 test subjects. This is a dataset-specific check, not a general-purpose loader for arbitrary NIfTI collections.

The script uses a fixed seed (`42`) for the subject split. Training and validation operate on sampled 3D patches; the test subjects are held out by the split. **The current training/evaluation flow reports validation metrics and does not run a final evaluation on the reserved test split.** Do not interpret the validation score as a held-out test result.

### Run a synthetic self-test

The self-test uses synthetic tensors and can run on CPU. It checks tensor shapes, finite outputs, preservation of known voxels, prior behaviour and gradient flow. It does not load real MRI data or verify GPU/ROCm performance.

```bash
python MRI_R2UPP_RESIDUAL_DIFFUSION_V2.py --self-test
```

### Run a real-data benchmark

The benchmark performs a specified number of training updates against the real training data, reports throughput and GPU memory use, and does not write model checkpoints:

```bash
export MRI_DATA_DIR="$HOME/Desktop/MRI/Neurite-OASIS"
export MRI_BLOCK_SIZE=32
export MRI_BATCH_SIZE=4
export MRI_AMP=bf16

python MRI_R2UPP_RESIDUAL_DIFFUSION_V2.py --benchmark 3
```

### Train the model

A representative command using the current local-style defaults is:

```bash
export MRI_DATA_DIR="$HOME/Desktop/MRI/Neurite-OASIS"
export MRI_RUNS_DIR="$PWD/runs_v2"
export MRI_EXP_NAME="v2_local_32"

export MRI_BLOCK_SIZE=32
export MRI_BASE_CHANNELS=24
export MRI_BATCH_SIZE=4
export MRI_EPOCHS=25
export MRI_LR=8e-5
export MRI_AMP=bf16
export MRI_NUM_WORKERS=2

export MRI_USE_RESIDUAL_DIFFUSION=1
export MRI_PRIOR_MODE=multiscale
export MRI_RESIDUAL_SCALE=0.25
export MRI_MASK_MIN_SIZE=7
export MRI_MASK_MAX_SIZE=11
export MRI_MIN_MASK_BORDER=4
export MRI_ATTENTION_MODE=window
export MRI_ATTENTION_WINDOW_SIZE=4
export MRI_RECURRENT_STEPS=2
export MRI_SKIP_DEPTH=3
export MRI_CHANNELS_LAST=1

python MRI_R2UPP_RESIDUAL_DIFFUSION_V2.py
```

The script uses environment variables prefixed with `MRI_` for configuration. Important options include:

| Variable | Default | Description |
|---|---:|---|
| `MRI_DATA_DIR` | `~/Desktop/MRI/Neurite-OASIS` | Root directory containing the 414 expected subject scans. |
| `MRI_RUNS_DIR` | `./runs_v2` | Parent directory for experiment outputs. |
| `MRI_EXP_NAME` | `v2_local_32` | Run directory name; use a simple folder name without path separators. |
| `MRI_BLOCK_SIZE` | `32` | Cubic block edge length. Supported sizes: 24, 32, 36, 40 and 48. |
| `MRI_BASE_CHANNELS` | `24` | Base channel width of the network. |
| `MRI_BATCH_SIZE` | `4` | Number of 3D blocks per batch. |
| `MRI_EPOCHS` | `25` | Maximum number of training epochs. |
| `MRI_LR` | `8e-5` | AdamW learning rate. |
| `MRI_AMP` | `bf16` | `bf16` or `off` for this experiment. BF16 requires device support. |
| `MRI_NUM_WORKERS` | `2` | Data-loader worker count. |
| `MRI_MASK_MIN_SIZE` / `MRI_MASK_MAX_SIZE` | `7` / `11` | Minimum and maximum cuboid edge lengths. |
| `MRI_PRIOR_MODE` | `multiscale` | Coarse-prior mode: `multiscale`, `fixed` or `none`. |
| `MRI_RESIDUAL_SCALE` | `0.25` | Scale applied to the predicted residual when residual diffusion is enabled. |
| `MRI_DDIM_TIMESTEPS` | `99,10,0` | Descending DDIM evaluation schedule; it must start at 99 and end at 0. |
| `MRI_VAL_SAMPLES` | `8` | Number of fixed validation cases. |
| `MRI_DDIM_VAL_EVERY` | `5` | Interval between full DDIM validation evaluations. |
| `MRI_GRAD_ACCUM_STEPS` | `1` | Number of batches accumulated before an optimiser update. |
| `MRI_GRAD_CHECKPOINT` | `0` | Enables gradient checkpointing when set to `1`. |

### Resume a run

Use the same run name, dataset, configuration and validation cases as the interrupted run:

```bash
python MRI_R2UPP_RESIDUAL_DIFFUSION_V2.py --resume
```

The script checks the saved experiment configuration and data manifests before resuming from the last completed epoch. Changing the configuration or the dataset split will cause the resume check to fail. Choose a new `MRI_EXP_NAME` to start an independent experiment.

### Re-evaluate a trained checkpoint

The evaluation-only mode loads the saved EMA weights and evaluates the recorded validation cases. For example, to use a longer DDIM schedule:

```bash
export MRI_DDIM_TIMESTEPS="99,40,20,10,5,0"
python MRI_R2UPP_RESIDUAL_DIFFUSION_V2.py --evaluate-only --weights best
```

Use `--weights final` to evaluate the final EMA weights instead of the best EMA checkpoint. Add `--trace` to save the free-running versus teacher-forced timestep trace. Evaluation results are saved in a new `eval_.../` subdirectory under the run folder.

### Outputs

The default output directory is:

```text
runs_v2/<MRI_EXP_NAME>/
```

Key files include:

- `experiment_config.json`, `split_manifest.json` and `validation_manifest.json` — experiment settings and reproducibility manifests.
- `mri_last.pt` — resumable training checkpoint.
- `ema_best.pt` and `ema_final.pt` — best and final EMA model weights.
- `epoch_history.csv` and `eval_summary.json` — training history and final validation summary.
- `loss_curve.png`, `PSNR_curve.png` and `SSIM_curve.png` — learning and validation plots.
- `validation_epoch_*/` — detailed validation metrics from full DDIM evaluations.

---

## 5. 3D masked autoencoder — `mri_masked_autoencoder.py`

### What it does

This experiment provides a non-diffusion comparison for 3D masked reconstruction. It samples a 3D block and a cuboid-shaped hole, then supplies the model with the partially observed block, a keep mask and the hole's spatial information.

The model is an encoder-decoder. The default `recurrent` architecture uses recurrent residual blocks and attention; the alternative `simple` architecture uses simpler residual blocks. Skip connections carry spatial detail from the encoder to the decoder. The final layer predicts voxel intensities directly, so reconstruction happens in one forward pass rather than through iterative denoising.

The training loss is L1 error inside the missing cuboid only. An EMA copy of the network is used for validation and checkpoint selection. Training selects the best checkpoint using validation masked MAE, then evaluates that checkpoint on held-out test subjects. Reported metrics include masked MAE, masked MSE, masked PSNR and 3D SSIM calculated inside the hole.

At inference, observed voxels are copied directly from the input into the result. The model prediction is used only in the missing region.

### Data requirements

The script recursively searches the configured data directory for `.nii` and `.nii.gz` files. It groups scans by subject using a regular expression and creates a subject-level 70% / 20% / 10% train/validation/test split.

The default data path is an earlier HPC location. Pass `--data-dir` to point to a local aligned NIfTI directory. By default, the subject-ID pattern recognises IDs such as `IXI123` or `sub-ABC123`. If your filenames or parent folders use a different ID format, provide an appropriate `--subject-regex`. All scans must use a consistent NIfTI grid/geometry; the script checks the image shape and affine.

### Run the synthetic smoke test

This test does not require MRI data or a GPU. It checks synthetic reconstruction inputs, masking, metrics, NIfTI geometry handling and checkpoint loading. Passing it does not demonstrate reconstruction accuracy on real scans.

```bash
python mri_masked_autoencoder.py smoke-test
```

### Train

A typical training command is:

```bash
python mri_masked_autoencoder.py train \
  --data-dir /path/to/aligned_mri \
  --output ./mri_autoencoder_run \
  --device auto
```

The default configuration uses 48³ blocks, a 21³ mask, the recurrent architecture, 501 epochs, batch size 4 and mixed precision when supported. The main options can be viewed with:

```bash
python mri_masked_autoencoder.py train --help
```

For example, to select the simpler architecture and enable variable mask dimensions:

```bash
python mri_masked_autoencoder.py train \
  --data-dir /path/to/aligned_mri \
  --output ./mri_autoencoder_simple \
  --architecture simple \
  --variable-masks \
  --mask-min 11 11 11 \
  --mask-max 25 25 25 \
  --device auto
```

Training output directories must be new or empty. The script saves the configuration, split and evaluation-case manifests so that the run can be reproduced.

### Re-test a trained model

To re-evaluate the saved best checkpoint on the fixed test cases from a training run:

```bash
python mri_masked_autoencoder.py test \
  --run ./mri_autoencoder_run \
  --device auto
```

### Run inference on one incomplete scan

The inference command requires a trained checkpoint, an input NIfTI scan, a full-volume binary keep-mask NIfTI and a separate output path:

```bash
python mri_masked_autoencoder.py infer \
  --checkpoint ./mri_autoencoder_run/best.pt \
  --input /path/to/incomplete_scan.nii.gz \
  --mask /path/to/keep_mask.nii.gz \
  --output ./reconstructed_scan.nii.gz \
  --device auto
```

The keep mask must use `1` for observed voxels and `0` for missing voxels. The current inference implementation supports one solid cuboid-shaped hole, not multiple disconnected holes or arbitrary-shaped missing regions. The input scan and mask must match the geometry recorded in the checkpoint. Choose an output filename that does not already exist and does not overwrite the input, mask or checkpoint.

### Outputs

A training run saves files such as:

- `best.pt` — best EMA checkpoint selected on validation data.
- `last.pt` — periodic checkpoint with training state.
- `config.json`, `splits.json`, `val_cases.json` and `test_cases.json` — configuration and data manifests.
- `history.csv` and `learning_curves.png` — training history and plots.
- `test_summary.json`, `test_cases.csv` and `test_subjects.csv` — held-out test metrics at case and subject level.
- `test_outputs/` — selected NIfTI reconstruction examples, masks, error volumes and slice visualisations.
- `best_validation_summary.json` and related validation CSV files — validation results for the selected checkpoint.

---

## Data compatibility summary

The scripts do not currently share one universal input format. Check the expected filenames and directory structure before switching between experiments.

| Experiment | Accepted input | Important constraint |
|---|---|---|
| ANTs registration | `.nii` only | Recursively finds `.nii`; writes flat output using source basenames. Does not normalise intensities or create `aligned_norm.nii.gz`. |
| 2D diffusion | `.jpg`, `.jpeg`, `.png` | Requires exported 2D grayscale images; uses parent folders as split groups. |
| Earlier 3D diffusion | `aligned_norm.nii.gz` | Recursively searches the dataset root for this exact filename. |
| R2U++ residual diffusion V2 | `aligned_norm.nii.gz` | Expects exactly 414 files in 414 subject folders and a 289/83/42 split. |
| 3D autoencoder | `.nii`, `.nii.gz` | Requires subject IDs matching `--subject-regex` and consistent scan geometry. |

In particular, the output of `MRI_ANTS.py` is not automatically in the naming/layout expected by `MRI_DF_MODEL.py` or `MRI_R2UPP_RESIDUAL_DIFFUSION_V2.py`. Confirm that volumes are registered, consistently oriented and normalised, and placed in the appropriate subject-folder structure before training.

## Reproducibility and practical notes

1. Keep each experiment's output directory separate. The 2D script writes several files into the current working directory, while the 3D experiments create their own run folders.
2. Record the data version, subject split, block size, mask size, precision mode and diffusion schedule when comparing experiments.
3. Do not compare PSNR or SSIM values across scripts without checking their normalisation, masking and metric implementations. The scripts use different preprocessing and evaluation pipelines.
4. For the R2U++ V2 script, the fixed dataset-size assertion is intentional in the current version. Modify the data-splitting logic before applying it to a different-sized dataset.
5. Synthetic smoke tests validate selected software behaviours; they do not measure real-world MRI reconstruction performance.

## Research use and disclaimer

This repository contains experimental research code. It is intended for development and evaluation of masked image reconstruction methods. It has not been validated for clinical use, diagnosis, treatment planning or patient-management decisions.
