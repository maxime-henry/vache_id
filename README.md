# 🐄 Cow Re-Identification with Computer Vision

A PyTorch-based framework for **individual cow re-identification** from handheld mobile photos,
developed as part of a practical course at TU Munich — Grünschwaige Research Farm.

---

## 📁 Project Structure

```
cow_reid/
├── data/                    # Place your dataset here
│   └── raw/                 # Organized by cow ID (see Data Setup below)
├── models/
│   ├── resnet_reid.py       # ResNet50 + Triplet Loss backbone
│   └── vit_reid.py          # Vision Transformer backbone
├── utils/
│   ├── dataset.py           # Dataset class & data loading
│   ├── losses.py            # Triplet loss implementation
│   ├── metrics.py           # CMC & mAP evaluation
│   └── transforms.py        # Image augmentations
├── configs/
│   └── default.yaml         # All hyperparameters in one place
├── scripts/
│   ├── prepare_dataset.py   # Split data into train/query/gallery
│   └── visualize_results.py # Visualize CMC curve and ranked results
├── train.py                 # Training entry point
├── evaluate.py              # Evaluation entry point
├── requirements.txt
└── README.md
```

---

## 🐄 Data Setup — Grünschwaige Barn

### Step 1: Collect Images
- Take **handheld mobile photos/videos** of each cow at the barn
- Aim for **at least 10–20 images per cow or 2-min clip**, from **different viewpoints and lighting**
- Each cow must have a **unique ID** (use ear tag number)

### Step 2: Organize Your Data
Place images in the `data/raw/` folder, one subfolder per cow ID:

```
data/raw/
├── cow_001/
│   ├── img_001.jpg
│   ├── img_002.jpg
│   └── ...
├── cow_002/
│   ├── img_001.jpg
│   └── ...
└── cow_003/
    └── ...
```

Or, if you take videos the folder structure can be as BELOW. You should write a python scrip yourself to extract the images from the videos and create a folder structure as ABOVE. Then, the rest of the codes in this repo can work as it is now. 

```
data/raw/
├── cow_001_18_04_2026.mov
├── cow_002_18_04_2026.mov
└── cow_003_18_04_2026.mov
└── ...
```


### Step 3: Prepare the Dataset Split
```bash
python scripts/prepare_dataset.py --data_dir data/raw --output_dir data/processed
```

This will automatically create `train/`, `query/`, and `gallery/` splits.

---

## ⚙️ Installation

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/cow-reid.git
cd cow-reid

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Training

### Train with ResNet50 backbone:
```bash
python train.py --backbone resnet --config configs/default.yaml
```

### Train with Vision Transformer (ViT) backbone:
```bash
python train.py --backbone vit --config configs/default.yaml
```

### Key training arguments:
| Argument | Default | Description |
|---|---|---|
| `--backbone` | `resnet` | Model backbone: `resnet` or `vit` |
| `--epochs` | `50` | Number of training epochs |
| `--batch_size` | `32` | Batch size |
| `--lr` | `0.0003` | Learning rate |
| `--embed_dim` | `512` | Embedding dimension |
| `--margin` | `0.3` | Triplet loss margin |

---

## 📊 Evaluation

```bash
python evaluate.py --backbone resnet --checkpoint results/best_model_resnet.pth
python evaluate.py --backbone vit    --checkpoint results/best_model_vit.pth
```

Outputs:
- **Rank-1, Rank-5 accuracy** (CMC curve)
- **mAP** (mean Average Precision)
- Saved CMC curve plot in `results/`

---

## 📈 Visualize Results

```bash
python scripts/visualize_results.py --checkpoint results/best_model_resnet.pth --backbone resnet
```

---

## 📝 Notes:

- Start with **ResNet** — it trains faster and is easier to debug
- Then try **ViT** and compare results in your Poster
- Pay attention to **data quality**: blurry or overexposed photos hurt performance significantly
- Try changing the **triplet margin** and **embedding dimension** and observe the effect
- Document your data collection process — how many cows, how many images, lighting conditions

---

## 📚 References

- Hermans et al. (2017). *In Defense of the Triplet Loss for Person Re-Identification.*
- Dosovitskiy et al. (2020). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.*
- He et al. (2016). *Deep Residual Learning for Image Recognition.*
