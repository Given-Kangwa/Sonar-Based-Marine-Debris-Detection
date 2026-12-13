# MarineVision AI

## AI-Powered Underwater Marine Debris Detection Using Forward-Looking Sonar

MarineVision AI is a computer vision project that uses Forward-Looking Sonar (FLS) imagery and deep learning to detect and localise underwater marine debris. The current implementation focuses on supervised object detection using the Watertank subset of the Marine Debris FLS dataset.

The project explores how sonar imagery and AI can support underwater monitoring where conventional optical cameras may be limited by poor visibility. The current model detects ten predefined categories. Detecting arbitrary unseen objects or anomalies is not yet implemented.

## 1. Project objectives

- Explore and prepare an annotated Forward-Looking Sonar dataset.
- Detect and localise known marine debris categories in sonar images.
- Establish a YOLOv8n baseline and evaluate its performance.
- Analyse detection errors and investigate improvements.
- Develop a prototype that displays detected categories, bounding boxes and confidence scores.

## 2. Dataset

**Dataset:** Marine Debris FLS Datasets by Valdenegro-Toro et al. (2025)  
**DOI:** https://doi.org/10.5281/zenodo.15101686  
**GitHub:** https://github.com/mvaldenegro/marine-debris-fls-datasets  
**Research paper:** https://arxiv.org/html/2503.22880v1  
**Sonar equipment:** ARIS Explorer 3000 Forward-Looking Sonar

The source dataset contains three subsets:

| Subset | Description |
|---|---|
| Watertank | Annotated sonar images for object detection and segmentation |
| Turntable | Image patches for object classification |
| Quarry | Unlabelled sonar frames |

The current supervised object-detection experiments use the **Watertank** subset.

### Watertank dataset summary

| Measure | Count |
|---|---:|
| Annotated images | 1,868 |
| Annotated object instances | 2,364 |
| Object categories | 10 |
| Average objects per image | 1.27 |
| Images without annotations in the inspected set | 0 |
| Missing image files | 0 |
| Invalid bounding boxes | 0 |

### Object categories and class IDs

| Class ID | Category | Dataset instances |
|---:|---|---:|
| 0 | can | 367 |
| 1 | bottle | 449 |
| 2 | drink-carton | 349 |
| 3 | chain | 226 |
| 4 | propeller | 137 |
| 5 | tire | 331 |
| 6 | hook | 133 |
| 7 | valve | 208 |
| 8 | shampoo-bottle | 99 |
| 9 | standing-bottle | 65 |
| | **Total** | **2,364** |

The dataset is imbalanced: `bottle` is the most represented class (449 instances), while `standing-bottle` is the least represented (65 instances).

## 3. Data preparation

The original annotations were supplied with the dataset. The preparation work involved inspecting, validating, mapping and converting those annotations for YOLO training; the images were not manually annotated from scratch.

The preparation workflow included:

1. Inspecting the dataset folders and locating the sonar images and `annotations.json`.
2. Loading and examining the original bounding-box annotations.
3. Checking that class IDs were consistent.
4. Checking bounding-box coordinates against image dimensions.
5. Verifying that image files referenced by the annotations existed.
6. Converting bounding boxes from pixel coordinates and top-left origin format into YOLO format.
7. Splitting the prepared data into training, validation and test sets.
8. Creating the YOLO `data.yaml` configuration.

YOLO label rows use this format:

```text
class_id x_center y_center width height
```

The coordinates and dimensions are normalised by the original image width and height.

### Data split

| Split | Images |
|---|---:|
| Training | 1,307 |
| Validation | 374 |
| Testing | 187 |
| **Total** | **1,868** |

### Prepared dataset layout

```text
data/
└── processed/
    └── yolo_watertank/
        ├── images/
        │   ├── train/
        │   ├── val/
        │   └── test/
        ├── labels/
        │   ├── train/
        │   ├── val/
        │   └── test/
        └── data.yaml
```

## 4. Baseline model

**Model:** YOLOv8n (Ultralytics)  
**Task:** Object detection  
**Framework:** PyTorch / Ultralytics

YOLOv8n was selected as the initial baseline because it is the lightweight nano variant of YOLOv8 and provides a starting point for evaluating detection performance and computational requirements.

### Training configuration

| Parameter | Setting |
|---|---|
| Model | YOLOv8n (`yolov8n.pt`) |
| Epochs | 50 |
| Image size | 640 × 640 |
| Batch size | 8 |
| Random seed | 27 |
| Optimizer | Auto |
| Initial learning rate (`lr0`) | 0.01 |
| Pretrained weights | True |
| Hardware | Intel Core i7-8565U CPU |
| Approximate training time | 23.5 hours |

The original training configuration was recovered from `runs/baseline_yolov8n/args.yaml`. The run also contains `results.csv`, training/validation plots, batch visualisations and model checkpoints.

The best checkpoint was saved at:

```text
runs/baseline_yolov8n/weights/best.pt
```

The last checkpoint was saved at:

```text
runs/baseline_yolov8n/weights/last.pt
```

### Original augmentation settings

| Augmentation | Setting |
|---|---:|
| HSV hue (`hsv_h`) | 0.015 |
| HSV saturation (`hsv_s`) | 0.7 |
| HSV value (`hsv_v`) | 0.4 |
| Rotation (`degrees`) | 0.0 |
| Translation (`translate`) | 0.1 |
| Scale (`scale`) | 0.5 |
| Shear (`shear`) | 0.0 |
| Perspective (`perspective`) | 0.0 |
| Vertical flip (`flipud`) | 0.0 |
| Horizontal flip (`fliplr`) | 0.5 |
| Mosaic (`mosaic`) | 1.0 |
| MixUp (`mixup`) | 0.0 |
| CutMix (`cutmix`) | 0.0 |
| Copy-paste (`copy_paste`) | 0.0 |

The saved configuration also includes `close_mosaic=10`, meaning mosaic augmentation is closed during the final ten training epochs. The `augment=False` setting in `args.yaml` is an inference/prediction option; it does not mean that the training augmentations listed above were disabled.

## 5. Baseline training analysis

The saved `results.csv` file was examined and training/validation curves were plotted for box loss, classification loss, mAP, precision and recall.

### Observations from the curves

- Training box loss decreased from approximately 1.78 to 0.62.
- Validation box loss decreased from approximately 1.31 to 0.72.
- Training and validation classification losses both decreased and stabilised towards the final epochs.
- Validation mAP@0.5 reached approximately 0.99.
- Validation mAP@0.5:0.95 reached approximately 0.81.
- Precision and recall became stable at approximately 0.98–0.99.

The final ten epochs showed continued improvement:

| Metric | Epoch 41 | Epoch 50 |
|---|---:|---:|
| Training box loss | 0.7090 | 0.6247 |
| Validation box loss | 0.7947 | 0.7178 |
| Training classification loss | 0.3616 | 0.3123 |
| Validation classification loss | 0.3538 | 0.3169 |
| Validation mAP@0.5 | 0.9926 | 0.9932 |
| Validation mAP@0.5:0.95 | 0.7869 | 0.8071 |

**Interpretation:** The training and validation losses continued to decrease, while validation mAP improved modestly. The curves do not show strong visual evidence of overfitting. The model was still improving near epoch 50, although the gains were smaller than in the early epochs. This does not establish that 50 epochs is the optimal training duration.

## 6. Baseline evaluation

The trained model was evaluated on the test split containing **187 images and 238 annotated object instances**.

### Overall test results — original evaluation

| Metric | Result |
|---|---:|
| Precision | 98.11% |
| Recall | 99.08% |
| mAP@0.5 | 99.32% |
| mAP@0.5:0.95 | 82.46% |

### Metric definitions

- **Precision** measures the proportion of predicted detections that are correct.
- **Recall** measures the proportion of ground-truth objects that the model detects.
- **mAP@0.5** summarises average precision across classes at an IoU threshold of 0.5.
- **mAP@0.5:0.95** averages performance across IoU thresholds from 0.5 to 0.95 and is a stricter measure of detection and localisation quality.
- **IoU (Intersection over Union)** measures the overlap between a predicted bounding box and its ground-truth box.

The difference between mAP@0.5 (99.32%) and mAP@0.5:0.95 (82.46%) indicates that performance is weaker under stricter localisation requirements than at the 0.5 IoU threshold.

### Per-class test performance — original evaluation

| Category | Test instances | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| can | 36 | 99.1% | 100% | 99.5% | 81.4% |
| bottle | 47 | 98.7% | 100% | 99.5% | 86.7% |
| drink-carton | 34 | 99.9% | 100% | 99.5% | 76.3% |
| chain | 22 | 100% | 90.77% | 97.65% | 63.6% |
| propeller | 12 | 97.6% | 100% | 99.5% | 90.0% |
| tire | 35 | 96.0% | 100% | 99.5% | 86.1% |
| hook | 20 | 99.0% | 100% | 99.5% | 87.7% |
| valve | 16 | 98.4% | 100% | 99.5% | 80.4% |
| shampoo-bottle | 8 | 96.2% | 100% | 99.5% | 84.8% |
| standing-bottle | 8 | 96.2% | 100% | 99.5% | 87.6% |

**Main observation:** Chain had the lowest reported per-class recall (90.77%) and the lowest per-class mAP@0.5:0.95 (63.6%). This made Chain detection a priority for further error analysis.

## 7. Chain-specific investigation

Additional analysis focused on the **22 test images containing Chain objects**. The Chain class ID in the YOLO dataset is `3`.

### Chain representation across splits

| Split | Chain instances |
|---|---:|
| Training | 160 |
| Validation | 44 |
| Test | 22 |
| **Total** | **226** |

This confirms that Chain examples are present in all three splits. The number of examples alone does not establish whether the class has sufficient visual diversity.

### Bounding-box size analysis

The mean normalised bounding-box dimensions were calculated from the YOLO labels. Values below are percentages of image width, height and area respectively.

| Category | Mean width (%) | Mean height (%) | Mean area (% of image) |
|---|---:|---:|---:|
| drink-carton | 12.05 | 9.36 | 1.16 |
| can | 15.71 | 11.18 | 1.81 |
| chain | 18.09 | 11.52 | 2.32 |
| bottle | 19.65 | 12.61 | 2.45 |
| standing-bottle | 10.35 | 26.12 | 2.71 |
| valve | 22.31 | 13.14 | 2.93 |
| tire | 21.19 | 14.95 | 3.23 |
| hook | 21.85 | 16.84 | 3.65 |
| shampoo-bottle | 15.41 | 30.24 | 4.66 |
| propeller | 24.21 | 20.06 | 4.96 |

For Chain, the mean normalised width was 0.1809, mean height was 0.1152 and mean area was 0.0232. The standard deviation of normalised area was 0.0239, showing variation in annotated box area. Visual inspection of a sample of training images also showed differences in apparent orientation, shape, brightness and local sonar background.

These observations suggest visual variation within the Chain class, but do not by themselves prove the cause of model errors.

### Focused confidence-threshold comparison

A custom diagnostic was performed on the 22 Chain-containing test images. Predictions were matched to ground-truth Chain boxes at IoU 0.5. Each ground-truth object could be matched at most once.

| Confidence threshold | TP | FP | FN | Diagnostic precision | Diagnostic recall |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 21 | 4 | 1 | 84.00% | 95.45% |
| 0.40 | 21 | 2 | 1 | 91.30% | 95.45% |
| 0.50 | 20 | 2 | 2 | 90.91% | 90.91% |
| 0.60 | 19 | 0 | 3 | 100.00% | 86.36% |

A confidence threshold of **0.40** provided the best balance among the thresholds tested in this focused diagnostic: it reduced false positives compared with 0.25 while retaining the same number of true positives.

These custom diagnostic precision and recall values apply only to the 22 Chain-containing images and the stated matching procedure. They are not directly interchangeable with Ultralytics' full-dataset metrics.

### Remaining Chain errors at confidence 0.40

Three images remained problematic:

| Image | Observation |
|---|---|
| `marine-debris-aris3k-1133.png` | One correct Chain detection and one additional false-positive Chain detection |
| `marine-debris-aris3k-1555.png` | One correct Chain detection and one additional false-positive Chain detection |
| `marine-debris-aris3k-1669.png` | Ground-truth Chain object was not detected at confidence 0.40 |

The two false-positive predictions in images 1133 and 1555 were spatially separate from the correctly detected Chain boxes. Their IoU with the ground-truth Chain boxes was 0.0, so they were not simply duplicate boxes overlapping the correct detection.

For image `marine-debris-aris3k-1669.png`, a low-confidence prediction inspection at confidence 0.01 found a Chain prediction with confidence approximately **0.0875** and IoU approximately **0.6627** with the ground-truth Chain box. This suggests that the model produced a reasonably located Chain box but assigned it a low confidence score. At the same time, a drink-carton prediction appeared elsewhere in the image. This is evidence of a confidence/classification difficulty in this example, not proof of a general class-confusion pattern.

### NMS IoU investigation

For the focused Chain diagnostic at confidence 0.40, NMS IoU thresholds of 0.3, 0.5 and 0.7 produced the same counts:

| NMS IoU | TP | FP | FN | Precision | Recall |
|---:|---:|---:|---:|---:|---:|
| 0.3 | 21 | 2 | 1 | 91.3% | 95.45% |
| 0.5 | 21 | 2 | 1 | 91.3% | 95.45% |
| 0.7 | 21 | 2 | 1 | 91.3% | 95.45% |

Changing the NMS IoU threshold did not resolve the two false positives. This is consistent with the visual finding that the extra predictions were spatially separate from the correct detections.

### Full test evaluation at confidence 0.40

A further Ultralytics evaluation was run over the full test split at confidence 0.40.

| Metric | Result |
|---|---:|
| Precision | 99.4% |
| Recall | 99.1% |
| mAP@0.5 | 99.1% |
| mAP@0.5:0.95 | 82.2% |

At this setting, Chain remained the weakest class in stricter localisation performance, with reported recall approximately 90.9% and mAP@0.5:0.95 approximately 61.2%.

The full-test Ultralytics evaluation and the custom 22-image Chain diagnostic use different evaluation scopes and procedures. Their precision/recall values should not be compared as if they were calculated identically.

**Evaluation caution:** The test split has been used repeatedly for diagnostic comparisons during this development stage. It should therefore not be treated as a completely untouched final benchmark. Final performance claims should ideally be confirmed using a new untouched test set or an independent external sonar dataset.

## 8. Training data visual inspection

A random sample of 12 Chain training images was inspected with their ground-truth boxes. The sample showed:

- Different apparent orientations, including horizontal, diagonal and curved forms.
- Differences in brightness and contrast.
- Both continuous-looking and fragmented sonar returns.
- Other bright sonar structures near some annotated Chain objects.

This visual inspection supports the hypothesis that Chain appearance varies and that nearby sonar returns may be visually challenging. It does not establish the exact cause of the false-positive predictions.

## 9. Current findings and limitations

### Findings

- The YOLOv8n baseline achieved strong overall results on the Watertank test split.
- All ten known object categories were evaluated.
- Chain had the lowest reported per-class recall and mAP@0.5:0.95 in the original per-class evaluation.
- The training curves show decreasing training and validation losses and no strong visual evidence of overfitting.
- Chain-specific analysis identified two remaining false-positive cases and one low-confidence/missed detection at confidence 0.40.
- Increasing the confidence threshold reduced false positives but also reduced recall.
- Changing NMS IoU among 0.3, 0.5 and 0.7 did not improve the focused Chain diagnostic.
- The original training configuration and results have been recovered from the saved run.

### Limitations

- The test set contains 187 images and 238 object instances, so results should be interpreted with the size of the test set in mind.
- The test set has been used repeatedly during error analysis and threshold comparisons; it is no longer a fully untouched final benchmark.
- The model has been evaluated on the Watertank subset; evaluation on an independent sonar dataset from a different environment has not yet been completed.
- Strong results on this test set do not establish performance in all real-world underwater conditions.
- The current detector recognises the ten classes represented in its labelled training data. It is not an open-set detector and does not currently identify arbitrary unseen debris or anomalies.
- Focused Chain diagnostics use a subset of test images and selected confidence and IoU thresholds.
- The causes of the remaining false positives and low-confidence Chain prediction have not yet been conclusively established.

## 10. Work completed and next steps

### Completed

- [x] Selected the Marine Debris FLS Watertank dataset.
- [x] Explored the sonar images and original annotations.
- [x] Analysed the ten object categories and class distribution.
- [x] Validated class IDs, image files and bounding-box coordinates.
- [x] Converted the annotations into YOLO format.
- [x] Created training, validation and test splits.
- [x] Trained the YOLOv8n baseline for 50 epochs.
- [x] Evaluated the baseline on the test split.
- [x] Examined per-class metrics and evaluation plots.
- [x] Recovered the original training configuration from `args.yaml`.
- [x] Inspected training history and plotted training/validation curves.
- [x] Analysed the final ten training epochs.
- [x] Analysed Chain instance counts across the dataset splits.
- [x] Compared mean bounding-box dimensions and area across classes.
- [x] Visually inspected a sample of Chain training images.
- [x] Performed Chain-specific confidence-threshold comparisons.
- [x] Compared ground-truth boxes with model predictions in the remaining error images.
- [x] Investigated the effect of NMS IoU thresholds on the focused Chain diagnostic.

### Next steps

- [ ] Inspect and document the pixel characteristics and channel format of the sonar images.
- [ ] Design a controlled augmentation experiment suitable for grayscale sonar imagery.
- [x] Complete the Chain-aware image-sampling experiment using a 1.5 weight for Chain-containing training images; compare checkpoints on validation data only.
- [ ] Explore further controlled model improvements using the same training/validation split and comparable settings.
- [ ] Compare experiments using validation metrics and class-wise performance.
- [ ] Reserve a genuinely untouched test set or obtain independent sonar data for final evaluation.
- [ ] Select the most suitable model based on detection quality and computational requirements.
- [ ] Complete the prototype and final project documentation.
- [ ] Consider anomaly detection as future work, using suitable unlabelled sonar data if the project scope allows.

The baseline analysis and first Chain-aware sampling experiment are complete. Further model-improvement experiments remain planned; the Chain-aware comparison used validation data only and did not use the test split.

### Chain-aware sampling experiment — validation only

The Chain-aware sampling experiment has completed its planned **50 total epochs**. After the initial run stopped during epoch 33 with 32 epochs complete, training resumed from the saved `last.pt` checkpoint using the custom Chain-aware trainer and sampler. The resume preserved the saved model and optimizer state, used Chain-containing image weight 1.5 and seed 27, and targeted 50 total epochs. The sampler sequence was replayed for the first 32 epochs to align sampling; augmentation and worker RNG states were not fully checkpointed, so the resumed run is not guaranteed to be bit-for-bit identical to an uninterrupted run.

The comparison below uses the **validation split only** (374 images), with image size 640, batch size 8, confidence 0.001 and IoU 0.7. The 32-epoch row is the preliminary checkpoint; it is not the final result of the planned experiment. The 50-epoch row is the completed experiment's best checkpoint (epoch 48). The last checkpoint is epoch 50.

| Model/checkpoint | Overall mAP@0.5:0.95 | Chain mAP@0.5:0.95 |
|---|---:|---:|
| Baseline YOLOv8n | 0.8071 | 0.6675 |
| Chain-aware, 32-epoch preliminary checkpoint | 0.7811 | 0.5845 |
| Chain-aware, completed 50-epoch run (best, epoch 48) | **0.8144** | **0.6940** |

The completed Chain-aware run exceeds the baseline by 0.0073 overall mAP@0.5:0.95 and by 0.0265 for Chain mAP@0.5:0.95. On the best checkpoint's validation pass, Chain precision was 0.934, recall 0.969, and mAP@0.5 0.975. This is promising validation evidence that completing the remaining epochs was worthwhile; the overall improvement is modest and does not establish performance on the test set or other sonar environments. The test split was not used for this experiment or model selection.

The full training report, epoch history, checkpoints and plots are in [`runs/chain_aware_sampling/completion_to_50_epochs/`](runs/chain_aware_sampling/completion_to_50_epochs/), including [`training_report.md`](runs/chain_aware_sampling/completion_to_50_epochs/training_report.md), [`results.csv`](runs/chain_aware_sampling/completion_to_50_epochs/results.csv), `weights/best.pt` and `weights/last.pt`. The original 32-epoch run artifacts and earlier validation comparison outputs were preserved.

## 11. Technology stack

| Technology | Use |
|---|---|
| Python | Main programming language |
| Jupyter Notebook | Dataset exploration, training and evaluation experiments |
| PyTorch | Deep learning framework |
| Ultralytics YOLOv8 | Object detection |
| Pandas | Data analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualisation |
| Pillow (PIL) | Image loading and processing |
| JSON | Reading original dataset annotations |

## 12. Team

- Raudhat Ramadhan
- Given Kangwa
- Kelvin Kimani

## 13. References

1. Valdenegro-Toro et al. (2025), *Marine Debris FLS Datasets*. https://doi.org/10.5281/zenodo.15101686
2. Dataset repository: https://github.com/mvaldenegro/marine-debris-fls-datasets
3. Research paper: https://arxiv.org/html/2503.22880v1
4. Ultralytics YOLO documentation: https://docs.ultralytics.com/

---

**Project:** MarineVision AI  
**Current focus:** Supervised object detection using Forward-Looking Sonar imagery  
**Current development stage:** Baseline and Chain-aware sampling training completed; validation comparison and detailed baseline error analysis completed; further controlled improvements planned.

