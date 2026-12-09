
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

## Classical XGBoost detector

The `src/pipeline/xgb_detector.py` pipeline is a CPU-friendly, non-neural baseline.
It generates multiscale windows sized around the helmet annotations, describes each
window with HOG and an HSV histogram, and classifies it with a multiclass XGBoost
model (the final class is background). Class-specific non-maximum suppression is
used at inference. It reads standard YOLO detection labels and supports both
`images/train` + `labels/train` and `train/images` + `train/labels` layouts.

Install dependencies and prepare the processed data as described above, then run:

```powershell
pip install -r requirements.txt
python src/preprocess.py
python src/pipeline/xgb_detector.py --benchmark
```

The benchmark trains on `train`, then evaluates `test` at IoU thresholds 0.50 to
0.95 in steps of 0.05. It saves the model and a JSON report under
`runs/xgboost/`. The report includes training time, test feature extraction time,
proposal count, per-class AP, and mean AP. The existing YOLO pipeline can be used
as a reference, but compare results only when it was evaluated on the same split
and class mapping. This baseline is intended for CPU experiments; dense windows
and HOG extraction make it slower than a production detector.
