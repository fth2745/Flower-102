# 🌸 EfficientNet-B4 Flower Classifier

**97.45% Validation Accuracy** | **94.49% Test Accuracy** | **102 Flower Species**

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

---

## 📝 Abstract

This project presents a state-of-the-art deep learning model capable of classifying **102 different flower species** with high accuracy on the Oxford Flowers-102 dataset. The model is built upon the **EfficientNet-B4** backbone developed by Google Research, equipped with a custom classifier head specifically designed for fine-grained flower classification.

### 🎯 Key Innovations

Unlike conventional single-phase training approaches, this work implements a novel **6-Phase Progressive Training** strategy. This strategy enables the model to progressively advance from low resolution (280×280 px) to high resolution (400×400 px) in a gradual manner. Each phase incorporates data augmentation techniques at increasing difficulty levels: spanning from basic training to MixUp, CutMix, and finally Hybrid augmentation that combines both techniques for maximum regularization effect.

### 🔬 Methodology

The training pipeline employs a two-layer data augmentation strategy consisting of **8-step image-level preprocessing** (Resize, RandomCrop, HorizontalFlip, RandomRotation, RandomAffine, ColorJitter, ToTensor, Normalize) applied to each image, followed by phase-specific **batch-level augmentation** (MixUp/CutMix). Additionally, a **Smart Dropout** mechanism (dynamically responding to overfitting/underfitting signals) and a **Two-Layer Early Stopping** system (operating at both phase-level and global-level) are integrated to optimize the training process.

### 📊 Results

The model achieves **97.45% Top-1 accuracy** on the validation set and **94.49% Top-1 accuracy** on the test set. For Top-5 accuracy, remarkable results of 99.31% on validation and 98.49% on test set were obtained. These metrics demonstrate that the model is highly suitable for various industrial and academic use cases, including botanical gardens, mobile flower identification applications, e-commerce platforms, and educational tools.

### 🌟 Key Features

- **Progressive Resolution Training:** Gradual resolution increase from 280px → 320px → 380px → 400px
- **Hybrid Augmentation:** MixUp + CutMix combination for maximum generalization capacity
- **Adaptive Regularization:** Dynamic dropout adjustment to prevent overfitting
- **Phase-Aware Early Stopping:** Two-layer early stopping mechanism
- **HuggingFace Compatible:** Standard model format for easy deployment

---


## 📋 Executive Summary

| Metric | Value |
|--------|-------|
| **Best Validation Accuracy** | 97.45% |
| **Test Accuracy** | 94.49% |
| **Model Architecture** | EfficientNet-B4 |
| **Number of Classes** | 102 |
| **Training Epochs** | 40 (6-phase) |
| **Final Image Size** | 400×400 px |

> **💡 Business Value:** This model can correctly identify 94+ out of 100 flower images, making it suitable for botanical education apps, plant identification services, and horticultural automation systems.

---

## 📊 Performance Metrics

### Accuracy Breakdown

| Metric | Test Set | Validation Set |
|--------|----------|----------------|
| 🎯 **Top-1 Accuracy** | 94.49% | 97.16% |
| 🎯 **Top-3 Accuracy** | 97.61% | 98.82% |
| 🎯 **Top-5 Accuracy** | 98.49% | 99.31% |
| 📈 **Macro Precision** | 94.31% | 97.37% |
| 📈 **Macro Recall** | 95.68% | 97.16% |
| 📈 **Macro F1-Score** | 94.75% | 97.13% |
| 📊 **Test Samples** | 6,149 | 1,020 |

> **💡 Key Insight:** Top-5 accuracy of 98.49% means the correct flower species is almost always within the top 5 predictions.

---

## 🏗️ Model Architecture

### High-Level Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    📷 INPUT LAYER                           │
│  Flower Image (400×400 px RGB) → Normalization (ImageNet)   │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│              🔬 BACKBONE: EfficientNet-B4                   │
│  Stem Block → MBConv Blocks ×7 → Head Conv → Global AvgPool │
│                    (1792 features)                          │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│              🎯 CUSTOM CLASSIFIER HEAD                      │
│  BatchNorm → Dropout → Linear(1792→512) → GELU             │
│  → BatchNorm → Dropout → Linear(512→102)                    │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                    🌸 OUTPUT                                │
│         Softmax → 102 Flower Class Probabilities            │
└─────────────────────────────────────────────────────────────┘
```

### Why EfficientNet-B4?

| Feature | EfficientNet-B4 | ResNet-50 | VGG-16 |
|---------|-----------------|-----------|--------|
| **Parameters** | 19M | 25M | 138M |
| **ImageNet Accuracy** | 82.9% | 76.1% | 71.5% |
| **Inference Speed** | Medium | Fast | Slow |
| **Memory Usage** | Low | Medium | High |

---

## 🎯 6-Phase Progressive Training

```
Phase 1 ──→ Phase 2 ──→ Phase 3 ──→ Phase 4 ──→ Phase 5 ──→ Phase 6
 280px      320px       320px       380px       380px       400px
  None      MixUp       MixUp      CutMix      CutMix      Hybrid
           α=0.2       α=0.4       α=0.2       α=0.5      MixUp+Cut
```

### Phase Details

| Phase | Epochs | Resolution | Technique | Alpha | Dropout | Purpose |
|-------|--------|------------|-----------|-------|---------|---------|
| 1️⃣ **Basic** | 1-5 | 280×280 | None | - | 0.4 | Learn fundamental features |
| 2️⃣ **MixUp Soft** | 6-10 | 320×320 | MixUp | 0.2 | 0.2 | Gentle texture blending |
| 3️⃣ **MixUp Hard** | 11-15 | 320×320 | MixUp | 0.4 | 0.2 | Strong texture mixing |
| 4️⃣ **CutMix Soft** | 16-20 | 380×380 | CutMix | 0.2 | 0.2 | Learn partial structures |
| 5️⃣ **CutMix Hard** | 21-30 | 380×380 | CutMix | 0.5 | 0.2 | Handle occlusions |
| 6️⃣ **Grand Finale** | 31-40 | 400×400 | Hybrid | 0.1-0.3 | 0.2 | Final polish with both |

> **💡 Why Progressive Training?** Starting with low resolution helps the model learn general shapes first. Gradual augmentation increase builds robustness incrementally.

---

## 🖼️ Preprocessing Pipeline (All Phases)

> **⚠️ Not:** This proccessing steps use on "ALL PHASES" , only `img_size` change for phase.

### Complete Training Flow

```
┌─────────────────────────────────────────────────────────────┐
│              📷 RAW IMAGE INPUT                             │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│     🔄 STEP 1: IMAGE-LEVEL PREPROCESSING (Her görsel için)  │
├─────────────────────────────────────────────────────────────┤
│  1️⃣ Resize         │ (img_size + 32) × (img_size + 32)     │
│  2️⃣ RandomCrop     │ img_size × img_size                   │
│  3️⃣ HorizontalFlip │ p=0.5                                 │
│  4️⃣ RandomRotation │ ±20°                                  │
│  5️⃣ RandomAffine   │ scale=(0.8, 1.2)                      │
│  6️⃣ ColorJitter    │ brightness, contrast, saturation=0.2  │
│  7️⃣ ToTensor       │ [0-255] → [0.0-1.0]                   │
│  8️⃣ Normalize      │ ImageNet mean/std                     │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│        🎲 STEP 2: BATCH-LEVEL AUGMENTATION (Faza özgü)      │
├─────────────────────────────────────────────────────────────┤
│  Phase 1: None (Sadece preprocessing)                       │
│  Phase 2-3: MixUp (λ×ImageA + (1-λ)×ImageB)                 │
│  Phase 4-5: CutMix (Patch swap between images)              │
│  Phase 6: Hybrid (MixUp + CutMix combined)                  │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│              🎯 READY FOR MODEL TRAINING                    │
└─────────────────────────────────────────────────────────────┘
```

### Phase-Specific Image Sizes

| Phase | img_size | Resize To | RandomCrop To |
|-------|----------|-----------|---------------|
| 1️⃣ Basic | 280 | 312×312 | 280×280 |
| 2️⃣ MixUp Soft | 320 | 352×352 | 320×320 |
| 3️⃣ MixUp Hard | 320 | 352×352 | 320×320 |
| 4️⃣ CutMix Soft | 380 | 412×412 | 380×380 |
| 5️⃣ CutMix Hard | 380 | 412×412 | 380×380 |
| 6️⃣ Grand Finale | 400 | 432×432 | 400×400 |

### Preprocessing Details (All Phases)

| Step | Transform | Parameters | Purpose |
|------|-----------|------------|---------|
| 1️⃣ | **Resize** | (size+32, size+32) | Prepare for random crop |
| 2️⃣ | **RandomCrop** | (size, size) | Random position augmentation |
| 3️⃣ | **RandomHorizontalFlip** | p=0.5 | Left-right invariance |
| 4️⃣ | **RandomRotation** | degrees=20 | Rotation invariance |
| 5️⃣ | **RandomAffine** | scale=(0.8, 1.2) | Scale variation |
| 6️⃣ | **ColorJitter** | (0.2, 0.2, 0.2) | Brightness/Contrast/Saturation |
| 7️⃣ | **ToTensor** | - | Convert to PyTorch tensor |
| 8️⃣ | **Normalize** | mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225] | ImageNet normalization |

### Test/Validation Preprocessing

| Step | Transform | Parameters |
|------|-----------|------------|
| 1️⃣ | **Resize** | (size, size) |
| 2️⃣ | **ToTensor** | - |
| 3️⃣ | **Normalize** | ImageNet mean/std |

> **💡 Key Insight:** Preprocessing (8 steps) was applied visually at each stage. MixUp/CutMix is ​​applied **AFTER** preprocessing as an additional batch-level enhancement.

---

## 🔀 Batch-Level Augmentation Techniques (Phase-Specific)


### MixUp
```
Image A (Rose) + Image B (Sunflower) 
    ↓
λ = Beta(α, α)  →  New Image = λ×A + (1-λ)×B
    ↓
Blended Image (70% Rose + 30% Sunflower features)
```

**Benefits:** ✅ Smoother decision boundaries ✅ Reduces overconfidence ✅ Better generalization

### CutMix
```
Image A (Rose) + Random BBox from Image B (Sunflower)
    ↓
Paste B's region onto A
    ↓
Composite Image (Rose background + Sunflower patch)
```

**Benefits:** ✅ Object completion ability ✅ Occlusion robustness ✅ Localization skills

### Hybrid (Grand Finale)
1. Apply MixUp (blend two images)
2. Apply CutMix (cut on blended image)
3. Result: Maximum augmentation challenge

---

## 🛡️ Smart Training Features

### Two-Layer Early Stopping

| Layer | Condition | Patience | Action |
|-------|-----------|----------|--------|
| **Phase-level** | Train↓ + Val↑ (Overfitting) | 2 epochs | Skip to next phase |
| **Global** | Val loss not improving | 8 epochs | Stop training |

### Smart Dropout Mechanism

| Signal | Condition | Action |
|--------|-----------|--------|
| ⚠️ **Overfitting** | Train↓ + Val↑ | Dropout += 0.05 |
| 🚑 **Underfitting** | Train↑ + Val↑ | Dropout -= 0.05 |
| ✅ **Normal** | Train↓ + Val↓ | No change |

**Bounds:** min=0.10, max=0.50

---


## 🏆 Potential Use Cases

| Application | Description |
|-------------|-------------|
| 🌿 **Botanical Gardens** | Visitor flower identification app |
| 📱 **Mobile Apps** | Plant identification from photos |
| 🏥 **Allergy Warning** | Detect allergenic flower species |
| 🎓 **Education** | Botany learning tool |
| 🛒 **E-commerce** | Automatic flower tagging for shops |

---

## 📜 License

This project is licensed under the MIT License.

---

## 🙏 Acknowledgments

- **Oxford Flowers-102 Dataset** - Visual Geometry Group, University of Oxford
- **EfficientNet** - Google Research / Google Brain Team
- **PyTorch** - Facebook AI Research

---

**Model Version:** Mix V4 Ultimate | **Best Accuracy:** 97.45% (Validation)

*Last Updated: December 29, 2024*
