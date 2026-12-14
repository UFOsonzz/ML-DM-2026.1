# Retained benchmarks

Same 688 test images and 897 heads; previously inspected test, exploratory comparison.

| Configuration | Max boxes | Head precision | Head recall | Head F1 | mAP50 | mAP50:95 |
|---|---:|---:|---:|---:|---:|---:|
| Sliding Window + HOG/SVM | 3 | 12.00% | 23.08% | 15.79% | 3.37% | 1.51% |
| ROI + HOG/SVM | 3 | 31.98% | 26.31% | 28.87% | 6.38% | 3.09% |
| Hybrid + pure HOG/SVM | unlimited | 28.58% | 51.84% | 36.85% | 9.39% | 2.55% |

Classical training uses the <=3-head subset (4,708 images; ROI samples 1,600). Hybrid head training uses all 5,924 images and ImageNet pretraining. The HOG classifier remains frozen; training scopes and output caps differ.

No models were retrained during cleanup. Original PDFs and latency JSON files are historical benchmark evidence; use README.md for current commands. No-helmet AP and localization remain weak.
