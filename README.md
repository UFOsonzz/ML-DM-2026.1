
Data Pipeline : download from roboflow -> preprocess

train - kept: 1545 - dropped: 0
valid - kept: 438 - dropped: 0
test - kept: 232 - dropped: 0

--> eda.py 

=== TRAIN (1545 images,3 empty, 4711 boxes) ===
  [0] full-faced  :  1865 ( 39.6%)
  [1] half-faced  :  2055 ( 43.6%)
  [2] invalid     :   529 ( 11.2%)
  [3] no helmet   :   262 (  5.6%)
  Avg box size (w x h):0.071 x0.144

=== VALID (438 images,1 empty, 1451 boxes) ===
  [0] full-faced  :   565 ( 38.9%)
  [1] half-faced  :   650 ( 44.8%)
  [2] invalid     :   159 ( 11.0%)
  [3] no helmet   :    77 (  5.3%)
  Avg box size (w x h):0.071 x0.142

=== TEST (232 images,2 empty, 822 boxes) ===
  [0] full-faced  :   323 ( 39.3%)
  [1] half-faced  :   367 ( 44.6%)
  [2] invalid     :    93 ( 11.3%)
  [3] no helmet   :    39 (  4.7%)
  Avg box size (w x h):0.071 x0.143


for yolo pipeline : train.py -> eval.py -> predict.py

## Haar + AdaBoost detector

The `src/pipeline/haar_adaboost_detector.py` pipeline is a classical detector with
no deep learning. It combines a fixed bank of Haar-like contrast features with
HOG descriptors, then uses AdaBoost for object-vs-background screening and
helmet/no-helmet classification. Multiscale sliding windows and NMS produce the
detections. Window scales are tuned for the small boxes in Roboflow version 1.
Training uses the `train` split; AP is measured on the held-out `test` split at
IoU 0.50 through 0.95.

```powershell
pip install -r requirements.txt
python src/preprocess.py
python src/pipeline/haar_adaboost_detector.py --benchmark
```

The model and benchmark JSON are saved under `runs/haar_adaboost/`. Use
`--eval-only` to evaluate the saved model again without retraining.

### Benchmark (processed Roboflow version 1)

The processed dataset has 5,921 train, 1,690 validation, and 855 test images,
with `helmet` and `no-helmet` classes. Full test results for the Haar + HOG +
AdaBoost detector:

| Metric | Result |
| --- | ---: |
| mAP50–95 | 0.00174 |
| helmet AP50–95 | 0.00308 |
| no-helmet AP50–95 | 0.00040 |
| Proposal recall at IoU 0.25 / 0.50 | 86.5% / 51.6% |
| Train windows / training time | 151,843 / 1,547 s |
| Test inference / metric evaluation | 1,207 s / 482 s |

Adding HOG to the Haar-only features improved mAP50–95 from 0.000276 to
0.001741 (about 6.3×), but the absolute detection quality remains poor. Proposal
recall and the class-wise AP show that sliding-window coverage and the
classical feature representation remain limiting. This is a slow experimental
baseline, not a production-ready detector. Full measurements are in
`runs/haar_adaboost/benchmark.json`.

### HOG + Linear SVM comparison

`src/pipeline/hog_svm_detector.py` trains a one-vs-rest Linear SVM over HOG
descriptors using the same windows, test split, NMS, and AP evaluator. Run it
with `python src/pipeline/hog_svm_detector.py`. On the same 855 test images it
reached mAP50–95 **0.001726**, slightly below Haar + AdaBoost (**0.001741**).
It did score better on `no-helmet` AP (0.000978 vs. 0.000398), but lower on
`helmet` AP (0.002474 vs. 0.003085). Its training and inference were faster:
403 s and 421 s, compared with 1,547 s and 1,207 s for Haar + AdaBoost. Full
measurements are in `runs/hog_svm/benchmark.json`.

The YOLOv8n checkpoint already in `runs/pipeline` has three old class names
(`full-faced`, `half-faced`, `no-helmet`), while the current processed dataset
has two (`helmet`, `no-helmet`), so its test metrics do not form a valid
comparison for the current label mapping.
