[Uploading plantvillage_mobilenetv2_readme.md…]()
# Plant-disease-prediction# PlantVillage Disease Classification: Advanced MobileNetV2 Pipeline

**Production-Ready Deep Learning Crop Leaf Classifier with Two-Stage Fine-Tuning & Evaluation**

This repository implements an end-to-end computer vision pipeline in TensorFlow/Keras to classify **38 crop leaf disease and healthy categories** across 54,305 images from the **PlantVillage** dataset using **MobileNetV2** transfer learning.

---

## Key Features & Enhancements

* **High-Resolution Feature Preservation ($224 \times 224$):** Captures fine-grained visual lesions, spots, and discoloration patterns on crop leaves.
* **Real-World Data Augmentation:** Applies random rotations ($\pm 30^\circ$), spatial shifts ($15\%$), shear transformations ($15\%$), zoom ($20\%$), brightness jitter ($[0.8, 1.2]$), and horizontal flips via `ImageDataGenerator`.
* **Class-Balanced Training:** Automatically computes balanced class weights (`sklearn.utils.class_weight`) to mitigate severe class imbalances across crop species (ranging from 152 to 5,507 images per class).
* **Two-Stage Transfer Learning:**
  1. **Stage 1 (Feature Extraction / Linear Probing):** Freezes the ImageNet-pretrained `MobileNetV2` backbone and trains a regularized custom classification head (`GlobalAveragePooling2D` $\rightarrow$ `BatchNormalization` $\rightarrow$ `Dense(256, l2=0.001)` $\rightarrow$ `Dropout(0.5)` $\rightarrow$ `Softmax`).
  2. **Stage 2 (Backbone Fine-Tuning):** Unfreezes the top 30 layers of `MobileNetV2` and fine-tunes at a low learning rate ($1 \times 10^{-5}$) with `EarlyStopping`, `ReduceLROnPlateau`, and `ModelCheckpoint`.
* **Comprehensive Evaluation & Inference:** Generates training/validation learning curves, full 38-class precision/recall/F1 reports, a $38 \times 38$ confusion matrix heatmap, and single-image Top-3 confidence predictions.

---

## Dataset Overview

The pipeline automatically fetches and extracts the raw color image archive from the official [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset):

| Metric | Details |
| :--- | :--- |
| **Total Images** | **54,305** RGB leaf images |
| **Training Split (80%)** | **43,456** images |
| **Validation Split (20%)** | **10,849** images |
| **Number of Classes** | **38** (14 crop species: Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato) |
| **Input Resolution** | $224 \times 224 \times 3$ (MobileNetV2 `[-1, 1]` scaling) |

---

## Training Progression & Architecture

### Model Architecture
```text
Input (224x224x3)
  └── MobileNetV2 Backbone (ImageNet weights, top 30 layers unfrozen in Stage 2)
        └── GlobalAveragePooling2D
              └── BatchNormalization
                    └── Dense(256, ReLU, L2=0.001)
                          └── Dropout(0.5)
                                └── Dense(38, Softmax)
```

### Stage 1 Highlights (Frozen Backbone, $\text{lr} = 10^{-3}$)
* **Epoch 1:** Train Accuracy `75.67%` | Validation Accuracy `90.87%` (`val_loss: 0.7241`)
* **Epoch 3:** Train Accuracy `85.47%` | Validation Accuracy `91.77%` (`val_loss: 0.6573`)
* **Stage 2 Fine-Tuning ($\text{lr} = 10^{-5}$):** Unfreezes the final 30 convolutional layers for up to 12 epochs, saving the best checkpoint to `best_plant_disease_model.keras`.

---

## Repository Structure

```text
PlantVillage-MobileNetV2/
├── plantvillage_mobilenetv2.ipynb    # Complete training, evaluation, and inference notebook
├── best_plant_disease_model.keras    # Saved best fine-tuned Keras model checkpoint (excluded if >100MB)
└── README.md                         # Project documentation
```

---

## Getting Started

### Prerequisites & Installation
Clone the repository and install the required dependencies:
```bash
git clone https://github.com/jasmineghalyan-beep/PlantVillage-MobileNetV2.git
cd PlantVillage-MobileNetV2
pip install tensorflow numpy matplotlib seaborn scikit-learn pillow jupyter
```

### Running the Pipeline
1. Open the notebook in **Google Colab** (recommended with GPU runtime enabled) or local Jupyter:
   ```bash
   jupyter notebook plantvillage_mobilenetv2.ipynb
   ```
2. Run **Cell 1** to automatically download, extract, and organize the 38 PlantVillage classes into `/content/PlantVillage_clean` (or update `data_path` for local execution).
3. Execute the remaining cells sequentially to train Stage 1 and Stage 2, inspect the confusion matrix, and run `predict_single_image()` for Top-3 disease diagnostics.

---

## License

This project is licensed under the [MIT License](https://opensource.org/licenses/MIT).
