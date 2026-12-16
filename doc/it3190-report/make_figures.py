"""Build report figures from recorded predictions and training logs."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
RAW = ROOT / "data/raw/hello-og-helmet-safety"
SOURCES = set()
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight"})
COLORS = {1: "#16a34a", -1: "#dc2626", 0: "#eab308"}


def source(path):
    path = Path(path)
    SOURCES.add(path)
    return path


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"))
    plt.close(fig)


def boxes(ax, rows):
    for row in rows:
        x, y, w, h = row["box"]
        ax.add_patch(Rectangle((x, y), w, h, fill=False, linewidth=1.3,
                               edgecolor=COLORS[row["label"]]))


def classical():
    entries = json.loads(source(ROOT / "data/processed/dataset.json").read_text())
    index = {r["image"]: r for r in entries}
    configurations = [("improved", "plain", "Sliding window"),
                      ("roi", "plain", "ROI"), ("hybrid", "hog", "Hybrid + HOG")]
    datasets = []
    for folder, suffix, title in configurations:
        p = source(ROOT / f"reports/{folder}/predictions_test_{suffix}.json.gz")
        with gzip.open(p, "rt") as f:
            datasets.append(json.load(f))
    ids = ["test/8a2828c4622023937f9c.pgm", "test/c5ff68e4062c2a5ed4ea.pgm",
           "test/81cd18d1d25727091470.pgm"]
    for (_, _, title), predictions, name in zip(configurations, datasets, ["sliding", "roi", "hybrid"]):
        fig, axes = plt.subplots(2, 3, figsize=(11.4, 7.5))
        for i, identity in enumerate(ids):
            row = index[identity]
            im = Image.open(source(RAW / row["source"])).convert("RGB")
            for j in range(2):
                axes[j, i].imshow(im)
                axes[j, i].axis("off")
                axes[j, i].set_title("Nhãn gốc" if j == 0 else title, fontsize=10)
            boxes(axes[0, i], row["objects"])
            boxes(axes[1, i], predictions[identity])
        fig.subplots_adjust(wspace=.02, hspace=.08)
        save(fig, name + "_predictions")


def yolo_panels():
    names = ["106_e55259f6_c13e_4b7d_a2a3_de0c70f00f5f_jpeg_jpg.rf.8105651101108afb21f07fd2d0c89df4",
             "1042_jpg.rf.dba4faad1ab7deafa2257179ee3843e5",
             "13275194-hd_1920_1080_60fps_mp4-0000_jpg.rf.ed0c2cbfa19f2799c26d6fbe0095f802"]
    folders = [ROOT / "runs/yolo_cpp/tiny_yolo_helmet/predictions",
               ROOT / "runs/yolo_cpp/tiny_yolo_v2_helmet/predictions",
               ROOT / "runs/pipeline/predictions/yolov8s_helmet"]
    titles = ["TinyYOLO v1", "TinyYOLO v2", "YOLOv8s"]
    for name, folder, title in zip(["tiny_v1", "tiny_v2", "yolov8s"], folders, titles):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
        for i, identity in enumerate(names):
            suffix = ".jpg" if name == "yolov8s" else ".png"
            axes[i].imshow(Image.open(source(folder / (identity + suffix))))
            axes[i].axis("off")
            axes[i].set_title(["Đầu lớn", "Người ở xa", "Giao thông đông"][i])
        fig.subplots_adjust(wspace=.02)
        save(fig, name + "_predictions")
    # Same images in all columns; original box colors are retained.
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.8))
    for i, identity in enumerate(names[1:]):
        for j, folder in enumerate(folders):
            suffix = ".jpg" if j == 2 else ".png"
            axes[i, j].imshow(Image.open(source(folder / (identity + suffix))))
            axes[i, j].axis("off")
            axes[i, j].set_title(titles[j])
    fig.subplots_adjust(wspace=.02, hspace=.08)
    save(fig, "yolo_comparison")


def data_analysis():
    stats = {}
    wh = []
    all_by_split = {}
    for split, folder in [("train", "train"), ("val", "valid"), ("test", "test")]:
        count = 0
        counts = [0, 0]
        samples = []
        for p in sorted((RAW / folder / "labels").glob("*.txt")):
            gt = []
            for line in p.read_text().splitlines():
                values = line.split()
                if len(values) == 5 and int(values[0]) in (1, 2):
                    cls = int(values[0]) - 1
                    cx, cy, w, h = map(float, values[1:])
                    gt.append((cls, cx, cy, w, h))
            if gt:
                count += 1
                for cls, _, _, w, h in gt:
                    counts[cls] += 1
                    if split == "train":
                        wh.append((w, h))
                samples.append(gt)
        all_by_split[split] = samples
        stats[split] = {"images": count, "helmet": counts[0], "no_helmet": counts[1], "boxes": sum(counts)}
    assert [stats[s]["images"] for s in stats] == [5793, 1647, 834], stats
    collision = {}
    for size in (10, 20, 40):
        lost = 0
        for gt in all_by_split["test"]:
            cells = {(min(size-1, int(x*size)), min(size-1, int(y*size))) for _, x,y,_,_ in gt}
            lost += len(gt)-len(cells)
        collision[str(size)] = lost
    small = sum(w*h < .0025 for gt in all_by_split["test"] for _,_,_,w,h in gt)
    stats["test_small_area_lt_0_0025"] = small
    stats["test_v1_cell_collisions"] = collision
    (OUT.parent / "data_statistics.json").write_text(json.dumps(stats, indent=2) + "\n")
    wh = np.array(wh)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    axes[0].bar(["Train", "Val", "Test"], [stats[s]["helmet"] for s in ("train","val","test")], color="#0f766e", label="helmet")
    axes[0].bar(["Train", "Val", "Test"], [stats[s]["no_helmet"] for s in ("train","val","test")],
                bottom=[stats[s]["helmet"] for s in ("train","val","test")], color="#dc6b4e", label="no-helmet")
    axes[0].set_ylabel("Số bounding box")
    axes[0].legend(frameon=False)
    axes[1].hist(np.sqrt(wh[:,0]*wh[:,1])*320, bins=50, range=(0,160), color="#3279a8")
    axes[1].axvline(16, color="#dc6b4e", ls="--", label="16 pixel")
    axes[1].set_xlabel("Cạnh tương đương √(w·h), tại 320×320 (pixel)")
    axes[1].set_ylabel("Số box trên train")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    save(fig,"dataset_distribution")
    anchors = np.array([[.0094,.0187],[.0156,.0312],[.0234,.0453],[.0344,.0695],[.0430,.0984],
                        [.0750,.1016],[.0578,.1344],[.1484,.1770],[.5813,.6469]])
    fig, ax = plt.subplots(figsize=(7.2,3.7))
    ax.hexbin(wh[:,0]*320, wh[:,1]*320, gridsize=35, xscale="log", yscale="log", mincnt=1, cmap="Blues")
    for s,color in enumerate(["#dc2626","#15803d","#7c3aed"]):
        aa=anchors[s*3:s*3+3]*320
        ax.scatter(aa[:,0],aa[:,1],color=color,marker="X",s=85,label=f"P{s+3}",edgecolors="white",linewidth=.6)
    ax.set_xlabel("Chiều rộng tại 320×320 (pixel)")
    ax.set_ylabel("Chiều cao tại 320×320 (pixel)")
    ax.legend(frameon=False, ncol=3)
    save(fig,"anchors")


def training():
    logs=[]
    for folder in ("tiny_yolo_helmet", "tiny_yolo_v2_helmet"):
        p=source(ROOT / "runs/yolo_cpp" / folder / "results.csv")
        with p.open() as f:
            logs.append([{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)])
    fig, axes=plt.subplots(1,3,figsize=(11,3.5))
    for rows,label,color in zip(logs,["v1","v2"],["#dc6b4e","#0f766e"]):
        epochs=[r["epoch"] for r in rows]
        axes[0].plot(epochs,[r["val_map50"]*100 for r in rows],label=label,color=color)
        axes[1].plot(epochs,[r["train_loss"] for r in rows],label=label+" train",color=color)
        axes[1].plot(epochs,[r["val_loss"] for r in rows],label=label+" val",color=color,ls="--")
        axes[2].plot(epochs,[r["lr"] for r in rows],label=label,color=color)
    axes[0].set_ylabel("Validation mAP@0.5 (%)")
    axes[1].set_ylabel("Loss (thang đo riêng từng mô hình)")
    axes[2].set_ylabel("Learning rate")
    for ax in axes:
        ax.set_xlabel("Epoch");ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.18)
    fig.tight_layout();save(fig,"training")
    stats={}
    for rows,label in zip(logs,["v1","v2"]):
        best=max(rows,key=lambda r:r["val_map50"])
        stats[label]={"epochs":len(rows),"best_epoch":int(best["epoch"]),"best_val_map50":best["val_map50"],
                     "epoch_seconds_sum":sum(r["epoch_sec"] for r in rows),
                     "val_loss_increases":sum(b["val_loss"]>a["val_loss"] for a,b in zip(rows,rows[1:]))}
    (OUT.parent / "training_statistics.json").write_text(json.dumps(stats,indent=2)+"\n")
    fig, ax=plt.subplots(figsize=(8.8,3.5))
    threads=[1,4,5,6,7,8,9,10,11,12]
    times=[531.5,193.7,203.08,163.52,147.69,135.30,128.47,128.37,126.63,122.26]
    ax.plot(threads,times,"o-",color="#0f766e")
    ax.set_xticks(threads);ax.set_xlabel("Số luồng CPU");ax.set_ylabel("ms / batch (TinyYOLO v1, batch=16)")
    ax.grid(alpha=.2);save(fig,"threads")
    source(ROOT / "src/yolo_cpp/REPORT.md")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    classical();yolo_panels();data_analysis();training()
    manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SOURCES)}
    (OUT.parent / "figure_sources.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"Wrote figures to {OUT}; {len(manifest)} source files recorded")
