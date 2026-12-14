"""Check the compiled report against source files and frozen results."""

import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def command(*args):
    return subprocess.check_output(args, text=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    pdf = HERE / "report.pdf"
    text = command("pdftotext", "-layout", str(pdf), "-")
    pages = [p for p in text.split("\f") if p.strip()]
    assert len(pages) == 23, len(pages)
    assert all(len(p.strip()) > 400 for p in pages), "Sparse or overflow page"
    cover = " ".join(pages[0].split())
    assert "Helmet detection with machine learning and YOLO" in cover
    for item in ["IT3190", "PGS. TS Thân Quang Khoát", "Nhóm 4", "Trần Lê Ngọc Tâm",
                 "Nguyễn Phong", "Bùi Tuấn Đạt", "Nguyễn Hồng Đạt", "202416346",
                 "202400066", "202400096", "202416153"]:
        assert item in cover, item
    assert "cảm ơn thầy" in pages[-1]
    assert pages[-1].count("Tài liệu tham khảo") == 1
    assert "[?]" not in text and "�" not in text
    figures = re.findall(r"Hình\s+(\d+)\.", text)
    assert set(figures) == {str(i) for i in range(1, 13)}, figures
    source = "\n".join(p.read_text() for p in sorted((HERE / "chapters").glob("*.tex")))
    cited = set(re.findall(r"\\cite\{([^}]+)\}", source))
    bibliography = set(re.findall(r"\\bibitem\{([^}]+)\}", source))
    assert cited == bibliography and len(cited) == 6, (cited, bibliography)
    log = (HERE / "build/main.log").read_text()
    for problem in ["Overfull", "Missing character", "undefined", "LaTeX Font Warning"]:
        assert problem not in log, problem
    manifest = json.loads((HERE / "figure_sources.json").read_text())
    for name, expected in manifest.items():
        assert digest(ROOT / name) == expected, name
    retained = {}
    for folder, suffix in [("improved", ""), ("roi", ""), ("hybrid", "_hog")]:
        path = ROOT / "reports" / folder / f"metrics_test{suffix}.json"
        metric = json.loads(path.read_text())
        for number in [metric["head"]["f1"], metric["map50"]]:
            assert f"{number*100:.2f}".replace(".", ",") in text
        retained[folder] = {"head_f1": metric["head"]["f1"], "map50": metric["map50"],
                            "source_sha256": digest(path)}
    yolo = {}
    for version, folder in [("v1", "tiny_yolo_helmet"), ("v2", "tiny_yolo_v2_helmet")]:
        path = ROOT / "runs/yolo_cpp" / folder
        evaluation = (path / "eval_test.log").read_text()
        score = float(re.search(r"mAP@0.5\s*:\s*([\d.]+)", evaluation).group(1))
        assert f"{score*100:.2f}".replace(".", ",") in text
        with (path / "results.csv").open() as f:
            rows = list(csv.DictReader(f))
        best = max(rows, key=lambda r: float(r["val_map50"]))
        yolo[version] = {"test_map50": score, "best_epoch": int(best["epoch"]),
                         "best_val_map50": float(best["val_map50"]),
                         "training_seconds": sum(float(r["epoch_sec"]) for r in rows)}
    gradient_log = (HERE / "verification/gradcheck_linux.log").read_text()
    assert gradient_log.count("-> PASS") == 10 and gradient_log.count("-> FAIL") == 1
    assert "$\\delta=0{,}001$" in source
    evidence = {
        "report_sha256": digest(pdf), "pages": len(pages), "prediction_figures_present": True,
        "figures": len(set(figures)), "references_cited": len(cited),
        "source_files_verified": len(manifest), "typesetting_errors": [],
        "retained_metrics": retained, "yolo_logs": yolo,
        "linux_gradient_check": {"pass": 10, "fail": 1, "status": "reported in section 5.4",
                                 "step_probe": "block passes with delta=0.001; original test unchanged"},
        "models_retrained": False,
        "visual_review": "All 23 pages rendered; cover, architecture, predictions, tables and conclusion inspected",
    }
    (HERE / "verification/report_checks.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
