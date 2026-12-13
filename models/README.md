# Frozen runtime models

`improved`, `roi`, `enhanced`, `hybrid` preserve the selected model/config bytes from
the completed experiments. `SHA256.json` also fingerprints retained numeric results
and compressed predictions. Train into ignored `artifacts/`, then evaluate and review
before deliberately replacing any frozen model. `enhanced/helmet_hog_s0_c2.svm` is
retained as the frozen pure-HOG classifier used by hybrid training, alongside the
runtime rich classifier and two head experts in `deployment.bank`.

The hybrid checkpoint contains a MobileNetV3-Small ImageNet-initialized backbone
and custom CenterNet-style head. Torchvision is BSD-3-Clause licensed; see
https://github.com/pytorch/vision/blob/main/LICENSE and
https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html .
Model use remains subject to ImageNet and source dataset terms. The source dataset
publisher declares CC BY 4.0; attribution is in reports/hybrid/dataset_attribution.txt.
External pretraining overlap with internet-derived test images has not been audited.

CPU inference requires no network. C++ HOG/SVM implementations are in include/ and
src/. The CNN predicts head boxes/objectness only; helmet labels come from the C++ SVM.
The hybrid has no output count cap. Classical runtime models allow zero to three boxes.
