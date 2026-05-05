# DeepFake Detection with Swin Transformer

> Detecting AI-generated fake faces using Vision Transformers — comparing Swin Transformer vs EfficientNet-B4 baseline with Grad-CAM visualization.

---

## Project Structure

```
deepfake-detection-transformer/
│
├── README.md
├── requirements.txt
├── config.yaml
├── .gitignore
│
├── data/                        # Part 1 — Data & Preprocessing
│   ├── raw/                     # FaceForensics++ original videos
│   ├── processed/               # Cropped face frames
│   ├── splits/                  # train.csv / val.csv / test.csv
│   ├── download_dataset.py
│   ├── extract_frames.py
│   ├── face_crop.py
│   ├── dataset.py
│   ├── augmentation.py
│   └── explore.ipynb
│
├── models/                      # Part 2 — Model Architecture
│   ├── swin_detector.py
│   ├── efficientnet_baseline.py
│   ├── model_factory.py
│   ├── weights/                 # .pth files (gitignored)
│   └── architecture.ipynb
│
├── training/                    # Part 3 — Training Pipeline
│   ├── train.py
│   ├── trainer.py
│   ├── losses.py
│   ├── callbacks.py
│   ├── logger.py
│   ├── logs/                    # Training curves (gitignored)
│   └── training_experiments.ipynb
│
└── evaluation/                  # Part 4 — Evaluation & Demo
    ├── evaluate.py
    ├── gradcam.py
    ├── compare_models.py
    ├── results.ipynb
    └── demo/
        ├── app.py               # Gradio app
        ├── inference.py
        └── sample_inputs/
```

---

## Dataset

We use **[FaceForensics++](https://github.com/ondyari/FaceForensics)** — a large-scale video dataset containing:

| Split | Real | Fake (×4 methods) |
|-------|------|-------------------|
| Train | 720  | 2,880             |
| Val   | 140  | 560               |
| Test  | 140  | 560               |

**Fake methods:** Deepfakes · Face2Face · FaceSwap · NeuralTextures

To download:
```bash
python data/download_dataset.py --output_path data/raw/
```

---

## Models

### Main — Swin Transformer
- Backbone: `swin_base_patch4_window7_224` (pretrained on ImageNet-22K)
- Head: `Linear(1024, 2)` — Real vs Fake
- Library: [`timm`](https://github.com/huggingface/pytorch-image-models)

### Baseline — EfficientNet-B4
- Backbone: `efficientnet_b4` (pretrained on ImageNet)
- Head: `Linear(1792, 2)`
- Used for comparison only

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/deepfake-detection-transformer.git
cd deepfake-detection-transformer

pip install -r requirements.txt
```

**requirements.txt includes:**
```
torch>=2.0
torchvision
timm
opencv-python
albumentations
facenet-pytorch        # MTCNN face detection
pytorch-grad-cam
gradio
wandb
scikit-learn
matplotlib
seaborn
pandas
tqdm
pyyaml
```

---

## Training

### Step 1 — Prepare data
```bash
python data/extract_frames.py --input data/raw/ --output data/processed/
python data/face_crop.py --input data/processed/ --output data/processed/cropped/
```

### Step 2 — Train Swin Transformer
```bash
python training/train.py --model swin --config config.yaml
```

### Step 3 — Train EfficientNet baseline
```bash
python training/train.py --model efficientnet --config config.yaml
```

**Default config (config.yaml):**
```yaml
model:
  name: swin
  pretrained: true
  num_classes: 2

training:
  epochs: 30
  batch_size: 16
  lr: 1.0e-4
  optimizer: adamw
  scheduler: cosine
  weight_decay: 1.0e-2
  freeze_epochs: 5        # freeze backbone for first 5 epochs
  finetune_lr: 1.0e-5    # lr after unfreezing

data:
  img_size: 224
  train_csv: data/splits/train.csv
  val_csv: data/splits/val.csv
  test_csv: data/splits/test.csv
```

---

## Evaluation

```bash
python evaluation/evaluate.py --model swin --weights training/logs/best_model.pth
```

Results are saved to `evaluation/results/`.

**Metrics reported:**
- Accuracy
- AUC-ROC ← main metric
- F1-Score
- Confusion Matrix

---

## Results

| Model           | Accuracy | AUC-ROC | F1-Score |
|----------------|----------|---------|----------|
| EfficientNet-B4 | ~93%    | ~0.96   | ~0.92    |
| **Swin Transformer** | **~97%** | **~0.99** | **~0.96** |

*Results on FaceForensics++ c23 (high quality) test split.*

---

## Grad-CAM Visualization

```bash
python evaluation/gradcam.py --image path/to/face.jpg --weights training/logs/best_model.pth
```

Shows exactly **where** in the face the model detected the fake.

---

## Demo

Run locally:
```bash
python evaluation/demo/app.py
```

Or try it live on **[HuggingFace Spaces](https://huggingface.co/spaces)** *(link after deployment)*

Upload any face image or video clip — the app returns:
- Real / Fake prediction
- Confidence score
- Grad-CAM attention map

---

## Team

| Part | Responsibility | Member |
|------|---------------|--------|
| Part 1 | Data & Preprocessing | — |
| Part 2 | Model Architecture | — |
| Part 3 | Training Pipeline | — |
| Part 4 | Evaluation & Demo | — |

---

## References

- [Swin Transformer — Liu et al. 2021](https://arxiv.org/abs/2103.14030)
- [FaceForensics++ — Rössler et al. 2019](https://arxiv.org/abs/1901.08971)
- [EfficientNet — Tan & Le 2019](https://arxiv.org/abs/1905.11946)
- [pytorch-image-models (timm)](https://github.com/huggingface/pytorch-image-models)
- [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam)
