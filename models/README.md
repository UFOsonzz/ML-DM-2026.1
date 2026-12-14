# Frozen runtime models

Three configurations remain:

- `hybrid`: neural head localizer and pure spatial HOG/SVM classifier; unlimited boxes.
- `roi`: graph/region proposals and HOG/SVM; zero to three boxes.
- `improved`: sliding HOG pyramid and HOG/SVM; zero to three boxes.

Weights and selected thresholds are unchanged. The hybrid config is a HOG-only
projection of the previous config. `SHA256.json` fingerprints retained runtime files,
metrics and compressed predictions. Train into ignored `artifacts/`, then review
before replacing frozen models.

Hybrid uses an ImageNet-initialized MobileNetV3-Small backbone and a custom detection
head. The neural model predicts head boxes/objectness; C++ HOG/SVM predicts helmet labels.
No network access is needed during inference.

Torchvision is BSD-3-Clause licensed:
https://github.com/pytorch/vision/blob/main/LICENSE
https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html

The dataset publisher declares CC BY 4.0; attribution is in
`reports/hybrid/dataset_attribution.txt`. Model use remains subject to ImageNet and
source dataset terms; overlap of pretraining and test images has not been audited.
