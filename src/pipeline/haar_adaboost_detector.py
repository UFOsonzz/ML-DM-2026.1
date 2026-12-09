"""Viola-Jones style Haar-feature detector with a two-stage AdaBoost cascade."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import yaml
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
RUN_DIR = ROOT / "runs" / "haar_adaboost"
SCALES = (0.02, 0.03, 0.04, 0.05, 0.07, 0.10)
WINDOW_MIN_WIDTH = 16
PATCH_SIZE = 24
N_HAAR_FEATURES = 192
HOG = cv2.HOGDescriptor((24, 24), (12, 12), (6, 6), (6, 6), 9)
BACKGROUND = 2


def split_paths(split: str) -> tuple[Path, Path]:
    return DATA_DIR / "images" / split, DATA_DIR / "labels" / split


def read_boxes(path: Path, width: int, height: int):
    result = []
    if not path.exists():
        return result
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls, cx, cy, bw, bh = map(float, parts)
        result.append((int(cls), max(0, int((cx-bw/2)*width)), max(0, int((cy-bh/2)*height)),
                       min(width, int((cx+bw/2)*width)), min(height, int((cy+bh/2)*height))))
    return result


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union else 0.0


def proposals(width: int, height: int):
    result = []
    for scale in SCALES:
        ww = max(WINDOW_MIN_WIDTH, int(width*scale))
        hh = max(WINDOW_MIN_WIDTH, 2*ww)
        if ww > width or hh > height:
            continue
        sx, sy = max(8, int(ww*.75)), max(8, int(hh*.75))
        xs, ys = list(range(0, width-ww+1, sx)), list(range(0, height-hh+1, sy))
        if not xs or xs[-1] != width-ww: xs.append(width-ww)
        if not ys or ys[-1] != height-hh: ys.append(height-hh)
        result.extend((x, y, x+ww, y+hh) for y in ys for x in xs)
    return result


class HaarFeatureBank:
    """A compact, fixed bank of classic 2/3/4-rectangle Haar features."""
    def __init__(self, count=N_HAAR_FEATURES, seed=42):
        rng = np.random.default_rng(seed)
        rectangles, coefficients = [], []
        seen = set()
        kinds = ("2x", "2y", "3x", "3y", "4")
        while len(rectangles) < count:
            kind = kinds[int(rng.integers(len(kinds)))]
            if kind in ("2x", "2y"):
                a, b = int(rng.integers(2, 9)), int(rng.integers(2, 13))
            elif kind in ("3x", "3y"):
                a, b = int(rng.integers(2, 6)), int(rng.integers(2, 13))
            else:
                a, b = int(rng.integers(2, 8)), int(rng.integers(2, 8))
            fw, fh = (a*(3 if kind in ("3x", "3y") else 2), b) if kind in ("2x", "3x", "4") else (a, b*(3 if kind == "3y" else 2))
            if kind == "4": fw, fh = 2*a, 2*b
            if fw >= PATCH_SIZE or fh >= PATCH_SIZE: continue
            x, y = int(rng.integers(0, PATCH_SIZE-fw)), int(rng.integers(0, PATCH_SIZE-fh))
            key = (kind, x, y, a, b)
            if key in seen: continue
            seen.add(key)
            rects, coeffs = [], []
            if kind == "2x":
                rects=[(x,y,a,b),(x+a,y,a,b)]; coeffs=[1,-1]
            elif kind == "2y":
                rects=[(x,y,a,b),(x,y+b,a,b)]; coeffs=[1,-1]
            elif kind == "3x":
                rects=[(x,y,a,b),(x+a,y,a,b),(x+2*a,y,a,b)]; coeffs=[1,-2,1]
            elif kind == "3y":
                rects=[(x,y,a,b),(x,y+b,a,b),(x,y+2*b,a,b)]; coeffs=[1,-2,1]
            else:
                rects=[(x,y,a,b),(x+a,y,a,b),(x,y+b,a,b),(x+a,y+b,a,b)]; coeffs=[1,-1,-1,1]
            rectangles.append(rects); coefficients.append(coeffs)
        self.rectangles = np.zeros((count, 4, 4), dtype=np.int16)
        self.coefficients = np.zeros((count, 4), dtype=np.float32)
        for i, (rects, coeffs) in enumerate(zip(rectangles, coefficients)):
            for j, ((x,y,w,h), c) in enumerate(zip(rects, coeffs)):
                self.rectangles[i,j] = (x, y, x+w, y+h)
                self.coefficients[i,j] = c

    def transform(self, gray_patch):
        patch = cv2.equalizeHist(cv2.resize(gray_patch, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA))
        integral = cv2.integral(patch, sdepth=cv2.CV_64F)
        r = self.rectangles
        sums = integral[r[:,:,3],r[:,:,2]] - integral[r[:,:,1],r[:,:,2]] - integral[r[:,:,3],r[:,:,0]] + integral[r[:,:,1],r[:,:,0]]
        response = (sums * self.coefficients).sum(axis=1)
        haar = (response / (PATCH_SIZE*PATCH_SIZE*255.0)).astype(np.float32)
        hog = HOG.compute(patch).reshape(-1).astype(np.float32)
        return np.concatenate((haar, hog))

    def extract(self, image, boxes):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        matrix = np.empty((len(boxes), len(self.coefficients) + HOG.getDescriptorSize()), dtype=np.float32)
        for i, (x1,y1,x2,y2) in enumerate(boxes):
            x1,y1,x2,y2=max(0,x1),max(0,y1),min(w,x2),min(h,y2)
            matrix[i] = self.transform(gray[y1:y2,x1:x2])
        return matrix


def collect_train(bank: HaarFeatureBank):
    image_dir, label_dir = split_paths("train")
    features, labels = [], []
    for image_path in sorted(image_dir.glob("*.jpg")):
        image = cv2.imread(str(image_path))
        if image is None: continue
        h,w=image.shape[:2]
        gt=read_boxes(label_dir/(image_path.stem+".txt"),w,h)
        candidates=proposals(w,h)
        positive, positive_y, negative = [], [], []
        for box in candidates:
            overlaps=[iou(box,g[1:]) for g in gt]
            best=max(overlaps,default=0.0)
            if best>=0.5:
                positive.append(box); positive_y.append(gt[int(np.argmax(overlaps))][0])
            elif best<0.1:
                negative.append(box)
        positive.extend(g[1:] for g in gt); positive_y.extend(g[0] for g in gt)
        # Balance hard background examples against object windows.
        rng=np.random.default_rng(sum(image_path.name.encode("utf-8")))
        limit=max(20,len(positive))
        if len(negative)>limit:
            negative=[negative[i] for i in rng.choice(len(negative),limit,replace=False)]
        selected=positive+negative
        y=np.asarray(positive_y+[BACKGROUND]*len(negative),dtype=np.int32)
        features.append(bank.extract(image,selected)); labels.append(y)
        print(f"\rtrain: {len(features)} images",end="",flush=True)
    print()
    return np.vstack(features),np.concatenate(labels)


def collect_test(bank, object_model, class_model, class_count):
    image_dir,label_dir=split_paths("test")
    rows=[]
    for image_path in sorted(image_dir.glob("*.jpg")):
        image=cv2.imread(str(image_path))
        if image is None: continue
        h,w=image.shape[:2]; boxes=proposals(w,h)
        feat=bank.extract(image,boxes)
        object_scores=object_model.predict_proba(feat)[:,1]
        keep=np.flatnonzero(object_scores>=0.01)
        class_scores=np.zeros((len(boxes),class_count),dtype=np.float32)
        if len(keep): class_scores[keep]=class_model.predict_proba(feat[keep])
        scores=class_scores*object_scores[:,None]
        gt=read_boxes(label_dir/(image_path.stem+".txt"),w,h)
        rows.append((image_path.name,gt,boxes,scores))
        print(f"\rtest: {len(rows)} images",end="",flush=True)
    print()
    return rows


def nms(boxes,scores,threshold=.5):
    xywh=[(x,y,x2-x,y2-y) for x,y,x2,y2 in boxes]
    ids=cv2.dnn.NMSBoxes(xywh,np.asarray(scores,dtype=float).tolist(),.001,threshold)
    return np.asarray(ids).reshape(-1).tolist() if len(ids) else []


def evaluate(rows,class_count):
    iou_thresholds=np.arange(.5,.96,.05)
    per_class={}
    for cls in range(class_count):
        detections=[]; gt_count=0
        for name,gt,boxes,scores in rows:
            targets=[g[1:] for g in gt if g[0]==cls]; gt_count+=len(targets)
            for idx in nms(boxes,scores[:,cls]):
                detections.append((float(scores[idx,cls]),name,boxes[idx],targets))
        detections.sort(key=lambda x:x[0],reverse=True); aps=[]
        for threshold in iou_thresholds:
            tp=[]; fp=[]; matched=set()
            for _,name,box,targets in detections:
                best,best_i=0.,-1
                for j,target in enumerate(targets):
                    if (name,j) not in matched:
                        overlap=iou(box,target)
                        if overlap>best: best,best_i=overlap,j
                hit=best>=threshold; tp.append(int(hit)); fp.append(int(not hit))
                if hit: matched.add((name,best_i))
            if not gt_count or not tp: aps.append(0.); continue
            tc,fc=np.cumsum(tp),np.cumsum(fp)
            recall=tc/gt_count; precision=tc/(tc+fc+1e-9)
            recall=np.r_[0,recall,1]; precision=np.r_[0,precision,0]
            for i in range(len(precision)-2,-1,-1): precision[i]=max(precision[i],precision[i+1])
            changes=np.where(recall[1:]!=recall[:-1])[0]
            aps.append(float(np.sum((recall[changes+1]-recall[changes])*precision[changes+1])))
        per_class[str(cls)]=float(np.mean(aps))
    return per_class


def proposal_recall(rows):
    values=[]
    for _,gt,boxes,_ in rows:
        for g in gt: values.append(max((iou(b,g[1:]) for b in boxes),default=0.))
    a=np.asarray(values)
    return {str(t):float(np.mean(a>=t)) for t in (.25,.5)} if len(a) else {"0.25":0.,"0.5":0.}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark",action="store_true")
    parser.add_argument("--eval-only",action="store_true")
    args=parser.parse_args()
    names=yaml.safe_load((DATA_DIR/"data.yaml").read_text(encoding="utf-8"))["names"]
    if isinstance(names,dict): names=[names[k] for k in sorted(names,key=lambda k:int(k))]
    class_count=len(names); RUN_DIR.mkdir(parents=True,exist_ok=True)
    model_path=RUN_DIR/"haar_adaboost.joblib"; summary_path=RUN_DIR/"train_summary.json"
    if args.eval_only:
        saved=joblib.load(model_path); bank=saved["bank"]; object_model=saved["object_model"]; class_model=saved["class_model"]
        summary=json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        bank=HaarFeatureBank()
        start=time.perf_counter(); X,y=collect_train(bank)
        object_model=AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1,random_state=42),
                                        n_estimators=40,learning_rate=.5,random_state=42)
        object_model.fit(X,(y<BACKGROUND).astype(np.int32))
        object_rows=y<BACKGROUND
        class_model=AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1,random_state=43),
                                       n_estimators=60,learning_rate=.5,random_state=43)
        class_model.fit(X[object_rows],y[object_rows])
        train_seconds=time.perf_counter()-start
        summary={"train_windows":int(len(y)),"train_seconds":train_seconds,
                 "haar_features":N_HAAR_FEATURES,"hog_features":int(HOG.getDescriptorSize()),
                 "total_features":N_HAAR_FEATURES+int(HOG.getDescriptorSize())}
        joblib.dump({"bank":bank,"object_model":object_model,"class_model":class_model},model_path)
        summary_path.write_text(json.dumps(summary,indent=2),encoding="utf-8")
        print(f"Training: {len(y)} windows, {train_seconds:.1f}s")
    if args.benchmark or args.eval_only:
        start=time.perf_counter(); rows=collect_test(bank,object_model,class_model,class_count)
        infer_seconds=time.perf_counter()-start
        recalls=proposal_recall(rows); start=time.perf_counter(); aps=evaluate(rows,class_count)
        evaluation_seconds=time.perf_counter()-start
        report={"method":"Haar-like features + AdaBoost objectness cascade + AdaBoost helmet classifier",
                "classes":names,"train_windows":summary["train_windows"],"train_seconds":summary["train_seconds"],
                "haar_features":N_HAAR_FEATURES,"hog_features":int(HOG.getDescriptorSize()),
                "total_features":N_HAAR_FEATURES+int(HOG.getDescriptorSize()),
                "test_images":len(rows),"proposal_count":int(sum(len(r[2]) for r in rows)),
                "proposal_recall_by_iou":recalls,"test_inference_seconds":infer_seconds,
                "evaluation_seconds":evaluation_seconds,"mAP50_95":float(np.mean(list(aps.values()))),
                "AP50_95_by_class":aps}
        (RUN_DIR/"benchmark.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report,indent=2))


if __name__=="__main__": main()
