# Frozen baseline comparison

Same 688 test images, 897 annotated heads. Test previously inspected; exploratory comparison.

| Model | Max boxes | Head precision | Head recall | Head F1 | mAP50 | mAP50:95 |
|---|---:|---:|---:|---:|---:|---:|
| Sliding HOG/SVM | 3 | 12.00% | 23.08% | 15.79% | 3.37% | 1.51% |
| ROI + HOG/SVM | 3 | 31.98% | 26.31% | 28.87% | 6.38% | 3.09% |
| Enhanced ROI + HOG/HSV/LBP | 3 | 32.26% | 22.30% | 26.37% | 8.04% | 3.22% |
| Neural head + HOG/SVM | unlimited | 28.58% | 51.84% | 36.85% | 9.39% | 2.55% |
| Neural head + HOG/HSV/LBP | unlimited | 28.58% | 51.84% | 36.85% | 11.39% | 2.99% |

Classical models train on the <=3-head subset (4,708 images; ROI uses 1,600). The neural head trains on all 5,924 train images with ImageNet pretraining. Output caps and training scope differ. Hybrid rich is a descriptor ablation, not a separately trained head.

Hybrid improves recall and mAP50 here, but no-helmet AP and localization at stricter IoU remain weak. Crop accuracy is not full-image detection accuracy.

Each baseline directory retains its original PDF, Markdown, examples, metrics and compressed test predictions. Historical reports refer to the original build/scripts and packaging; use the root README for current commands. No models were retrained during cleanup.
