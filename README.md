````markdown
# CNN Image Classification, Interpretability, and Transfer Learning

This project implements a complete deep learning pipeline for image classification using Convolutional Neural Networks (CNNs), model regularization, interpretability methods, and transfer learning.

The implementation is provided in:

```text
main.ipynb
````

The project is based on three datasets:

1. Animal Skin Pattern Dataset
2. Skin Cancer Dataset
3. EuroSAT Satellite Image Dataset

The notebook includes multiple phases:

* Dataset loading and exploratory data analysis
* Custom CNN design under the 1 million parameter constraint
* Intentional overfitting experiment
* Overfitting reduction using regularization and augmentation
* Full evaluation using classification metrics
* CNN interpretability using filters, feature maps, and SHAP
* Transfer learning using the custom CNN
* Fine-tuning pretrained ResNet50 and MobileNetV2 models
* Final model comparison and result export

---

## Project Objectives

The main goals of this project are:

* Design a custom CNN model with fewer than 1,000,000 parameters.
* Train the model first without overfitting prevention to observe overfitting behavior.
* Improve the model using data augmentation, dropout, batch normalization, weight decay, label smoothing, learning-rate scheduling, and early stopping.
* Evaluate all models using complete classification metrics.
* Interpret the trained CNN using convolutional filter visualization, feature-map visualization, and SHAP.
* Reuse the best custom CNN model for transfer learning on new datasets.
* Fine-tune pretrained ResNet50 and MobileNetV2 models on the second and third datasets.
* Compare all models and select the best-performing configurations.

---

## Datasets

### Dataset 1: Animal Skin Pattern Dataset

This dataset contains images of animal skin patterns from 10 different classes.

Dataset link:

```text
https://drive.google.com/drive/folders/1LSNSlaMrkreWNuNWzM09gGa36JsQyZ8f?usp=sharing
```

Expected directory structure:

```text
Animals/
├── Train/
│   ├── class_1/
│   ├── class_2/
│   ├── ...
│   └── class_10/
├── Test/
│   ├── class_1/
│   ├── class_2/
│   ├── ...
│   └── class_10/
└── Unseen/
    ├── image_1.jpg
    ├── image_2.jpg
    └── ...
```

The notebook splits the `Train/` folder into:

* 80% training
* 20% validation

The `Test/` folder is used only for final evaluation.

The `Unseen/` folder contains unlabeled images. The final Phase 2 model predicts labels for these images and exports them to a CSV file.

---

### Dataset 2: Skin Cancer Dataset

This dataset contains skin cancer images from 9 classes.

Dataset link:

```text
https://www.kaggle.com/datasets/nodoubttome/skin-cancer9-classesisic
```

Expected directory structure:

```text
Skincancer/
└── Train/
    ├── class_1/
    ├── class_2/
    ├── ...
    └── class_9/
```

For this dataset, the notebook applies a stratified split:

* 70% training
* 10% validation
* 20% testing

---

### Dataset 3: EuroSAT Satellite Dataset

This dataset contains satellite images from 10 classes.

Dataset link:

```text
https://www.kaggle.com/datasets/apollo2506/eurosat-dataset
```

Expected directory structure:

```text
Satellite/
└── EuroSat/
    ├── class_1/
    ├── class_2/
    ├── ...
    └── class_10/
```

For this dataset, the notebook applies a stratified split:

* 70% training
* 10% validation
* 20% testing

---

## Project Structure

Recommended project structure:

```text
project/
├── main.ipynb
├── README.md
├── Animals/
│   ├── Train/
│   ├── Test/
│   └── Unseen/
├── Skincancer/
│   └── Train/
├── Satellite/
│   └── EuroSat/
├── outputs/
│   ├── phase1/
│   ├── phase2/
│   └── phase4/
└── docs/
    └── screenshots/
```

The `outputs/` directory is created automatically by the notebook.

The `docs/screenshots/` directory is recommended for storing screenshots that should be shown in this README.

---

## Environment Setup

The notebook is implemented with PyTorch and TorchVision.

Recommended Python version:

```text
Python 3.10+
```

Install the required packages:

```bash
pip install -r requirements.txt
```

If you are using a CUDA-enabled GPU, install the correct PyTorch version from the official PyTorch website:

```text
https://pytorch.org/get-started/locally/
```

---

## Notebook Configuration

At the beginning of `main.ipynb`, update the dataset paths:

```python
DATASET1_ROOT = ".\\Animals"
DATASET2_ROOT = ".\\Skincancer"
DATASET3_ROOT = ".\\Satellite\\EuroSat"
STUDENT_ID    = "YOUR_STUDENT_ID"
OUTPUT_DIR    = ".\\outputs"
```

For example:

```python
STUDENT_ID = "4012262209"
```

The notebook automatically detects whether CUDA is available:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

Mixed precision training is enabled when CUDA is available.

---

## Phase 0: Environment Setup and Data Loading

This phase prepares the runtime environment, random seed, image normalization, data loading functions, and visualization helpers.

Main operations:

* Set random seed for reproducibility.
* Configure CUDA, AMP, and TF32 if available.
* Define ImageNet normalization values.
* Load datasets using `torchvision.datasets.ImageFolder`.
* Apply stratified train/validation/test splits.
* Display class distributions.
* Visualize sample images from the datasets.

Expected outputs:

* Printed device information
* Seed confirmation
* Class distribution tables
* Sample image grids

<figure>

  <img src="docs/screenshots/01_dataset_class_distribution.png" alt="Dataset class distribution table" />

  <figcaption>Class distribution of the loaded dataset.</figcaption>

</figure>


<figure>

  <img src="docs/screenshots/02_dataset_sample_images.png" alt="Sample images from the dataset" />

  <figcaption>Sample images loaded from the dataset after preprocessing.</figcaption>

</figure>

---

## Phase 1: Custom CNN Without Overfitting Prevention

In this phase, a custom CNN model is trained intentionally without overfitting prevention techniques.

The model does not use:

* Dropout
* Batch normalization
* Data augmentation
* Weight decay
* Early stopping
* Label smoothing

The purpose of this phase is to show how the model overfits the training data.

Important constraint:

```text
The custom CNN must have fewer than 1,000,000 parameters.
```

The notebook checks and prints the parameter count.

Expected outputs:

* Custom CNN architecture
* Parameter count
* Hyperparameter tuning logs
* Training and validation loss curves
* Training and validation accuracy curves
* Test accuracy
* Precision, recall, F1-score, and AUC
* Confusion matrix
* ROC curves
* Sample predictions


<figure>

  <img src="docs/screenshots/03_phase1_parameter_count.png" alt="Phase 1 CNN parameter count" />

  <figcaption>Parameter count of the custom CNN model used in Phase 1.</figcaption>

</figure>


<figure>

  <img src="docs/screenshots/04_phase1_learning_curves.png" alt="Phase 1 learning curves" />

  <figcaption>Training and validation loss/accuracy curves for the overfit-prone CNN.</figcaption>

</figure>


<figure>

  <img src="docs/screenshots/05_phase1_metrics.png" alt="Phase 1 evaluation metrics" />

  <figcaption>Evaluation metrics of the Phase 1 model on the test set.</figcaption>

</figure>


<figure>

  <img src="docs/screenshots/06_phase1_confusion_matrix.png" alt="Phase 1 confusion matrix" />

  <figcaption>Confusion matrix of the Phase 1 custom CNN on the test set.</figcaption>

</figure>


<figure>

  <img src="docs/screenshots/07_phase1_roc_curve.png" alt="Phase 1 ROC curve" />

  <figcaption>One-vs-Rest ROC curves for the Phase 1 custom CNN.</figcaption>

</figure>


<figure>

  <img src="docs/screenshots/08_phase1_sample_predictions.png" alt="Phase 1 sample predictions" />

  <figcaption>Sample test predictions from the Phase 1 model with true and predicted labels.</figcaption>

</figure>

---

## Phase 1 Hyperparameter Tuning

The notebook tests different hyperparameter settings for the intentionally overfitting model.

Tuned parameters include:

* Activation function
* Optimizer
* Learning rate

The results are stored inside:

```text
outputs/phase1/
```

Important output files:

```text
outputs/phase1/phase1_experiments_summary.csv
outputs/phase1/phase1_best_config.json
outputs/phase1/expXXX_best.pt
```

---

## Phase 2: Reducing Overfitting

In this phase, the CNN is improved using overfitting prevention techniques.

The notebook applies:

* Data augmentation
* Batch normalization
* Dropout
* Weight decay
* Label smoothing
* Learning-rate scheduling
* Early stopping
* Model checkpointing

The model still respects the constraint of having fewer than 1,000,000 parameters.

The goal of this phase is to improve generalization on the test set.

Expected outputs:

* Regularized CNN architecture
* Parameter count
* Hyperparameter tuning logs
* Best validation configuration
* Training and validation curves
* Test metrics
* Confusion matrix
* ROC curves
* Sample predictions
* Saved best model
* CSV file for unseen predictions

Important output files:

```text
outputs/phase2/phase2_experiments_summary.csv
outputs/phase2/phase2_best_config.json
outputs/phase2/best_phase2_model.pt
outputs/phase2/best_phase2_model_config.json
outputs/phase2/expXXX_best.pt
outputs/phase2_unseen_predictions.csv
```

<figure>

  <img src="docs/screenshots/11_phase2_hyperparameter_summary.png" alt="Phase 2 hyperparameter tuning summary" />

  <figcaption>Summary table of Phase 2 regularization and hyperparameter tuning experiments.</figcaption>

</figure>


<figure>

  <img src="docs/screenshots/12_phase2_learning_curves.png" alt="Phase 2 learning curves" />

  <figcaption>Training and validation loss/accuracy curves for the best regularized CNN.</figcaption>

</figure>


<figure>

  <img src="docs/screenshots/13_phase2_metrics.png" alt="Phase 2 evaluation metrics" />

  <figcaption>Evaluation metrics of the best Phase 2 model on the test set.</figcaption>

</figure>


<figure>

  <img src="docs/screenshots/14_phase2_confusion_matrix.png" alt="Phase 2 confusion matrix" />

  <figcaption>Confusion matrix of the best Phase 2 model on the test set.</figcaption>

</figure>


<figure>

  <img src="docs/screenshots/15_phase2_roc_curve.png" alt="Phase 2 ROC curve" />

  <figcaption>One-vs-Rest ROC curves for the best Phase 2 model.</figcaption>

</figure>


<figure>

  <img src="docs/screenshots/16_phase2_sample_predictions.png" alt="Phase 2 sample predictions" />

  <figcaption>Sample test predictions from the best Phase 2 model.</figcaption>

</figure>


<figure>

  <img src="docs/screenshots/17_phase2_unseen_predictions_csv.png" alt="Phase 2 unseen predictions CSV preview" />

  <figcaption>Preview of the generated CSV file for predictions on unseen images.</figcaption>

</figure>

---

## Phase 2 Unseen Prediction Output

The notebook predicts labels for images inside:

```text
Animals/Unseen/
```

The output CSV contains image names and predicted categories.

Generated file:

```text
outputs/phase2_unseen_predictions.csv
```

---

## Phase 3: CNN Interpretability

This phase explains how the trained CNN makes decisions.

The notebook uses three main interpretability approaches:

1. Convolutional filter visualization
2. Feature-map visualization
3. SHAP explanations using `GradientExplainer`

The goal is to move beyond black-box evaluation and understand what the network has learned.

Expected outputs:

* Filters from early, middle, and late convolutional layers
* Feature maps from selected intermediate layers
* SHAP heatmaps for selected predictions
* Written analysis of learned visual patterns


<figure>

  <img src="docs/screenshots/18_phase3_early_layer_filters.png" alt="Early CNN layer filters" />

  <figcaption>Filters learned by an early convolutional layer.</figcaption>

</figure>


<figure>

  <img src="docs/screenshots/19_phase3_middle_layer_filters.png" alt="Middle CNN layer filters" />

  <figcaption>Filters learned by a middle convolutional layer.</figcaption>

</figure>


<figure>

  <img src="docs/screenshots/20_phase3_late_layer_filters.png" alt="Late CNN layer filters" />

  <figcaption>Filters learned by a deeper convolutional layer.</figcaption>

</figure>


<figure>

  <img src="docs/screenshots/21_phase3_feature_maps.png" alt="CNN feature maps" />

  <figcaption>Feature maps extracted from an intermediate CNN layer for a sample image.</figcaption>

</figure>


<figure>

  <img src="docs/screenshots/22_phase3_shap_explanations.png" alt="SHAP explanations" />

  <figcaption>SHAP heatmaps showing image regions that contributed to the model predictions.</figcaption>

</figure>

---

## Phase 3 Analysis Questions

The project requires analysis of CNN layers and interpretability outputs.

The documentation should answer:

### What patterns are visible in the early layers?

Early layers usually learn simple low-level visual patterns such as:

* Edges
* Corners
* Color transitions
* Basic texture boundaries

### What patterns are visible in the middle layers?

Middle layers usually learn more complex patterns such as:

* Repeated textures
* Spots
* Stripes
* Local shapes
* Skin or surface pattern fragments

### What patterns are visible in the late layers?

Late layers usually learn more class-specific and abstract patterns such as:

* Animal skin texture combinations
* Discriminative pattern regions
* Higher-level visual structures useful for classification

### What does SHAP show?

SHAP highlights the image regions that contribute most strongly to the model prediction.

For correct predictions, important regions should usually overlap with meaningful visual patterns of the target class.

For wrong predictions, SHAP can reveal whether the model focused on:

* Background regions
* Irrelevant image parts
* Similar-looking textures from another class
* Noisy or ambiguous regions

---

## Phase 4: Transfer Learning Using the Custom CNN

In this phase, the best Phase 2 model is reused as a feature extractor for new datasets.

The classifier head is replaced according to the number of classes in the target dataset.

Two scenarios are tested:

### Scenario A: Frozen Backbone

All CNN backbone layers are frozen.

Only the new classifier head is trained.

### Scenario B: Partial Fine-Tuning

The CNN backbone is mostly frozen, but the last convolutional block is unfrozen and trained together with the classifier head.

This allows the model to adapt more strongly to the new dataset.

Datasets used:

* Skin Cancer dataset: 9 classes
* EuroSAT Satellite dataset: 10 classes

Expected outputs:

* Transfer learning training logs
* Scenario A and Scenario B results
* Accuracy, precision, recall, F1-score, and AUC
* Confusion matrix
* ROC curves
* Sample predictions
* Comparison between frozen and partially fine-tuned custom CNN

Important output files:

```text
outputs/phase4/phase4_custom_transfer_results.csv
outputs/phase4/assets/custom_skincancer_scenarioA_*.pt
outputs/phase4/assets/custom_skincancer_scenarioB_*.pt
outputs/phase4/assets/custom_satellite_scenarioA_*.pt
outputs/phase4/assets/custom_satellite_scenarioB_*.pt
```

<figure>

  <img src="docs/screenshots/23_phase4_custom_transfer_results.png" alt="Custom CNN transfer learning results" />

  <figcaption>Transfer learning results of the custom CNN on Skin Cancer and Satellite datasets.</figcaption>

</figure>


---

## Phase 4: Fine-Tuning Pretrained ResNet50

The notebook fine-tunes a pretrained ResNet50 model on both Dataset 2 and Dataset 3.

The final classification layer is replaced based on the target number of classes.

Fine-tuning settings include:

* Different numbers of trainable parameter groups
* Learning-rate tuning
* Weight decay tuning
* AdamW optimizer
* Early stopping
* ReduceLROnPlateau scheduler

Expected outputs:

* ResNet50 training logs
* Best validation accuracy
* Test metrics
* Confusion matrix
* ROC curves
* Sample predictions
* Saved checkpoints
* Results CSV file

Important output files:

```text
outputs/phase4/phase4_pretrained_resnet50_results.csv
outputs/phase4/assets/resnet50_SkinCancer_*.pt
outputs/phase4/assets/resnet50_Satellite_*.pt
```


<figure>

  <img src="docs/screenshots/26_phase4_resnet50_results.png" alt="ResNet50 fine-tuning results" />

  <figcaption>Fine-tuning results of ResNet50 on Skin Cancer and Satellite datasets.</figcaption>

</figure>

---

## Phase 4: Fine-Tuning Pretrained MobileNetV2

The notebook also fine-tunes MobileNetV2 on both Dataset 2 and Dataset 3.

MobileNetV2 is a lightweight pretrained model suitable for efficient deployment.

The notebook tests two MobileNetV2 variants with different hyperparameter settings.

Expected outputs:

* MobileNetV2 training logs
* Fine-tuning results for both datasets
* Accuracy, precision, recall, F1-score, and AUC
* Confusion matrix
* ROC curves
* Sample predictions
* Results CSV file

Important output files:

```text
outputs/phase4/phase4_pretrained_mobilenetv2_results.csv
outputs/phase4/assets/mnet_v1_SkinCancer_*.pt
outputs/phase4/assets/mnet_v1_Satellite_*.pt
outputs/phase4/assets/mnet_v2_SkinCancer_*.pt
outputs/phase4/assets/mnet_v2_Satellite_*.pt
```

<figure>

  <img src="docs/screenshots/29_phase4_mobilenetv2_results.png" alt="MobileNetV2 fine-tuning results" />

  <figcaption>Fine-tuning results of MobileNetV2 on Skin Cancer and Satellite datasets.</figcaption>

</figure>

---

## Final Comparison

The final phase combines all Phase 4 results and selects the best model for each dataset and model type.

The notebook compares:

* Custom CNN transfer learning
* ResNet50 fine-tuning
* MobileNetV2 fine-tuning

The comparison is based mainly on:

* Accuracy
* Macro precision
* Macro recall
* Macro F1-score
* One-vs-Rest macro AUC

Important output file:

```text
outputs/phase4/phase4_best_summary.csv
```

Expected outputs:

* Best result per dataset/model
* Detailed metrics table
* Summary statistics by dataset
* Saved final CSV summary


<figure>

  <img src="docs/screenshots/32_phase4_best_summary.png" alt="Final best model summary" />

  <figcaption>Final summary showing the best-performing model configurations for each dataset.</figcaption>

</figure>


<figure>

  <img src="docs/screenshots/33_phase4_detailed_metrics.png" alt="Detailed final metrics" />

  <figcaption>Detailed final metrics sorted by accuracy across all Phase 4 experiments.</figcaption>

</figure>

---

## Evaluation Metrics

All evaluated models report the following metrics:

| Metric           | Description                                          |
| ---------------- | ---------------------------------------------------- |
| Accuracy         | Ratio of correctly classified images                 |
| Precision Macro  | Average precision across classes                     |
| Recall Macro     | Average recall across classes                        |
| F1 Macro         | Harmonic mean of precision and recall across classes |
| AUC OVR Macro    | One-vs-Rest macro-average AUC                        |
| Confusion Matrix | Class-by-class prediction comparison                 |
| ROC Curve        | Per-class ROC curves and macro-average ROC           |

These metrics are reported for:

* Phase 1 custom CNN
* Phase 2 regularized custom CNN
* Custom CNN transfer learning models
* ResNet50 fine-tuned models
* MobileNetV2 fine-tuned models

---


## Main Output Files

After running the notebook, the most important generated files are:

```text
outputs/phase1/phase1_experiments_summary.csv
outputs/phase1/phase1_best_config.json
outputs/phase2/phase2_experiments_summary.csv
outputs/phase2/phase2_best_config.json
outputs/phase2/best_phase2_model.pt
outputs/phase2/best_phase2_model_config.json
outputs/phase2_unseen_predictions.csv
outputs/phase4/phase4_custom_transfer_results.csv
outputs/phase4/phase4_pretrained_resnet50_results.csv
outputs/phase4/phase4_pretrained_mobilenetv2_results.csv
outputs/phase4/phase4_best_summary.csv
```

---

## How to Run

1. Clone or download this project.

2. Place the datasets in the correct folders:

```text
Animals/
Skincancer/
Satellite/EuroSat/
```

3. Open `main.ipynb`.

4. Update dataset paths and student ID in the first code cell.

5. Run the notebook from top to bottom.

6. Save screenshots of the important outputs into:

```text
docs/screenshots/
```

7. Update this README by replacing the screenshot placeholders with your actual screenshot file names if needed.

---

## Notes About Training

Training deep learning models can take a long time, especially for:

* Hyperparameter tuning
* SHAP explanations
* ResNet50 fine-tuning
* MobileNetV2 fine-tuning

Using a CUDA-enabled GPU is strongly recommended.

If memory issues occur:

* Reduce batch size.
* Restart the notebook kernel.
* Run one phase at a time.
* Use cached checkpoints and CSV results where available.
* Avoid rerunning completed experiments unnecessarily.

---

## Reproducibility

The notebook sets a fixed random seed:

```python
SEED = 42
```

The notebook also uses deterministic settings when enabled.

However, exact results may still vary slightly depending on:

* GPU type
* CUDA version
* PyTorch version
* Dataset ordering
* Hardware-specific operations

---

## Conclusion

This project demonstrates a complete CNN-based image classification workflow. It starts with a custom CNN trained from scratch, intentionally shows overfitting, improves generalization through regularization and augmentation, interprets model behavior using visualizations and SHAP, and finally applies transfer learning and pretrained fine-tuning on two additional image datasets.

The final comparison helps identify whether the custom CNN, ResNet50, or MobileNetV2 performs best on each target dataset.

```
```
