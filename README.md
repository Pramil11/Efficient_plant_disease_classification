# Efficient Plant Disease Classification: ResNet-18 vs. LoRA Fine-Tuned Vision Transformer

## Project Overview

This research investigates the trade-off between classification performance and computational efficiency in plant disease classification by comparing a fully fine-tuned ResNet-18 with a parameter-efficient Vision Transformer using Low-Rank Adaptation (LoRA).

The objective is to determine whether LoRA fine-tuning can achieve competitive classification performance while substantially reducing trainable parameters and model storage requirements.

## Research Objectives

- Compare CNN-based and transformer-based plant disease classification.
- Evaluate parameter-efficient fine-tuning using LoRA.
- Measure classification accuracy, macro F1 and per-class performance.
- Compare model size, training time, GPU memory and inference latency.
- Quantify statistical uncertainty using paired bootstrap confidence intervals.
- Reduce potential data leakage through duplicate-aware dataset splitting.

## Dataset

The project uses the Plant Leaf Diseases Dataset without Augmentation from Mendeley Data.

Dataset source:
https://data.mendeley.com/datasets/tywbtsjrjv/1

| Dataset characteristic | Value |
|---|---:|
| Original images | 55,448 |
| Background images excluded | 1,143 |
| Final usable images | 54,305 |
| Classification categories | 38 |
| Training images | 38,391 |
| Validation images | 8,127 |
| Testing images | 7,787 |
| Image resolution | 224 x 224 |
| Detected image groups | 53,077 |

## Data Preparation

The preprocessing pipeline includes:

1. Dataset download and SHA-256 verification.
2. Image integrity validation.
3. Background category removal.
4. Exact duplicate detection using SHA-256.
5. Perceptual duplicate screening using perceptual hashing.
6. Group-aware stratified dataset splitting.
7. RGB conversion and image resizing.
8. ImageNet normalization.
9. Training-only random rotation and color augmentation.

Detected duplicate groups were kept within the same dataset partition to reduce potential data leakage.

## Model Architectures

### ResNet-18

- ImageNet-pretrained convolutional neural network.
- Fully fine-tuned backbone.
- Classification head with 38 output classes.
- Total parameters: 11,196,006.
- Trainable parameters: 11,196,006.

### ViT-Tiny + LoRA

- Pretrained Vision Transformer with 16 x 16 patches.
- Frozen pretrained backbone.
- LoRA applied to attention QKV and output projection layers.
- Trainable classification head.
- Total parameters: 5,649,676.
- Trainable parameters: 117,926.

### LoRA Configuration

| Parameter | Value |
|---|---|
| Rank | 8 |
| Alpha | 16 |
| Dropout | 0.05 |
| Target modules | attn.qkv, attn.proj |
| Trainable classification head | Yes |

## Experimental Configuration

| Configuration | Value |
|---|---|
| Training epochs | 5 |
| Batch size | 64 |
| Optimizer | AdamW |
| Loss function | Cross-entropy |
| Learning rate scheduler | Cosine annealing |
| ResNet-18 learning rate | 0.0001 |
| ViT-LoRA learning rate | 0.001 |
| Weight decay | 0.01 |
| Random seeds | 42, 123 |
| Total training experiments | 4 |
| Training GPU | NVIDIA Tesla T4 |
| Mixed precision | FP16 |
| Checkpoint selection | Validation macro F1 |
| Bootstrap iterations | 1,000 |
| Confidence level | 95% |

## Final Experimental Results

Results are averaged across two independent training seeds.

| Metric | ResNet-18 | ViT-Tiny + LoRA |
|---|---:|---:|
| Test accuracy | 99.7496% | 99.5377% |
| Test macro F1 | 99.6013% | 99.3688% |
| Total parameters | 11,196,006 | 5,649,676 |
| Trainable parameters | 11,196,006 | 117,926 |
| Trainable parameter percentage | 100% | 2.0873% |
| Full model size | 44.87 MB | 22.70 MB |
| Adapter-only storage | N/A | 0.484 MB |
| Mean training time | 20.57 min | 23.07 min |
| Peak allocated GPU memory | 1.003 GiB | 0.979 GiB |
| Mean inference latency | 3.55 ms | 13.19 ms |

Adapter-only storage requires the pretrained backbone to reconstruct the complete model.

## Research Findings

- ViT-LoRA reduced trainable parameters by 98.95%.
- ViT-LoRA reduced full-model storage by approximately 49.39%.
- The mean test accuracy difference was approximately 0.212 percentage points.
- ResNet-18 achieved slightly higher accuracy and macro F1.
- ViT-LoRA demonstrated approximately 3.72 times higher inference latency.
- Corn gray leaf spot was the most challenging classification category for both architectures.

The results demonstrate that parameter-efficient fine-tuning can achieve competitive classification performance without necessarily improving inference speed or every computational efficiency metric.

## Statistical Analysis

Paired bootstrap resampling was performed using identical test-image indices for both architectures.

The following confidence intervals represent ResNet-18 minus ViT-LoRA performance differences in percentage points.

| Metric | Seed | 95% Confidence Interval |
|---|---:|---|
| Accuracy | 42 | 0.0385 to 0.3596 |
| Accuracy | 123 | 0.0642 to 0.3727 |
| Macro F1 | 42 | 0.0076 to 0.4688 |
| Macro F1 | 123 | -0.0458 to 0.4889 |

ResNet-18 demonstrated a statistically detectable accuracy advantage for both seeds under the image-level bootstrap procedure.

The macro F1 difference was inconclusive for seed 123. These results do not establish statistical equivalence.

## Research Visualizations

### Test Accuracy

![Test Accuracy](outputs/figures/test_accuracy_comparison.png)

### Macro F1

![Macro F1](outputs/figures/test_macro_f1_comparison.png)

### Trainable Parameters

![Trainable Parameters](outputs/figures/trainable_parameters_comparison.png)

### Model Size

![Model Size](outputs/figures/model_size_mb_comparison.png)

### Inference Latency

![Inference Latency](outputs/figures/mean_inference_latency_ms_comparison.png)

### Validation Learning Curve

![Validation Learning Curve](outputs/figures/val_macro_f1_learning_curve.png)

Additional figures, confusion matrices and learning curves are available in `outputs/figures/`.

Comparison error bars represent sample standard deviations across two training seeds.

## Repository Structure

```text
Efficient_plant_disease_classification/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
│   └── complete_research_pipeline.ipynb
├── outputs/
│   ├── experiments/
│   ├── figures/
│   └── metrics/
├── scripts/
│   ├── download_dataset.py
│   ├── test_connection.py
│   ├── verify_models.py
│   └── verify_results.py
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── resnet.py
│   ├── vit_lora.py
│   ├── train.py
│   ├── evaluate.py
│   └── metrics.py
├── check_setup.py
├── requirements.txt
├── requirements-colab.txt
├── .gitignore
└── README.md
```

The raw dataset and trained model weights are maintained separately and excluded from Git tracking.

## Installation

Clone the repository:

```bash
git clone https://github.com/Pramil11/Efficient_plant_disease_classification.git
cd Efficient_plant_disease_classification
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

PyTorch and Torchvision installations should be selected according to the available hardware and CUDA environment.

The recorded Google Colab package versions are available in `requirements-colab.txt`. These versions document the experimental environment and are not guaranteed to install unchanged on every platform.

## Dataset Download

```bash
python -m scripts.download_dataset
```

Extract the downloaded dataset:

```bash
python -c "import zipfile; from src.config import ZIP_PATH, EXTRACT_DIR; EXTRACT_DIR.mkdir(parents=True, exist_ok=True); zipfile.ZipFile(ZIP_PATH).extractall(EXTRACT_DIR)"
```

## Running the Experiments

The original experimental workflow is available in:

```text
notebooks/complete_research_pipeline.ipynb
```

The notebook contains the complete data preparation, training, evaluation, statistical analysis and visualization pipeline.

It was developed using Google Colab with GPU acceleration and Google Drive storage. Dataset and storage paths must be configured before execution.

Reusable Python modules are available in `src/`.

## Verification

Verify the exported statistical results:

```bash
python -m scripts.verify_results
```

Verify trained model checkpoint compatibility:

```bash
python -m scripts.verify_models
```

Checkpoint verification requires the four trained model files to be placed in their corresponding local model directories.

The following components have been verified locally:

- Dataset split counts.
- Sample image loading and preprocessing.
- Model architecture parameter counts.
- All four trained model checkpoints.
- Model forward passes.
- Prediction alignment.
- Aggregate statistical results.
- Paired bootstrap confidence intervals.

Full end-to-end retraining has not been independently reproduced outside the original experimental environment.

## Research Limitations

- Only two independent training seeds were evaluated.
- Training was limited to five epochs per model.
- Only one learning rate was evaluated for each architecture.
- DataLoader worker configurations differed in the initial experiments, limiting direct training-time comparisons.
- Perceptual duplicate screening may not identify every related image.
- Perceptual matches were not individually verified through manual inspection.
- Image-level bootstrap intervals may underestimate uncertainty when related images are correlated.
- Bootstrap confidence intervals measure test-set sampling uncertainty rather than training-seed variability.
- Results are based on a single dataset and may not generalize to real-world agricultural environments.
- Inference latency excludes image preprocessing and data transfer.
- The comparison evaluates two different architectures and therefore does not isolate the effect of LoRA alone.

## Future Work

- Evaluate additional independent training seeds.
- Conduct systematic hyperparameter optimization.
- Compare different LoRA ranks and target modules.
- Compare LoRA against full fine-tuning of the same Vision Transformer.
- Evaluate performance on real-world agricultural images.
- Investigate class imbalance and visually similar diseases.
- Explore merged LoRA adapters and inference optimization.
- Evaluate deployment on mobile and edge devices.

## Conclusion

ViT-Tiny with LoRA achieved competitive plant disease classification performance while substantially reducing trainable parameters and model storage requirements.

ResNet-18 retained advantages in predictive performance and inference latency.

The findings highlight the importance of evaluating multiple efficiency dimensions rather than relying exclusively on classification accuracy or trainable parameter counts.

## Technologies Used

Python, PyTorch, Torchvision, TIMM, PEFT, NumPy, Pandas,
Scikit-learn, Matplotlib, Seaborn, Google Colab and GitHub.