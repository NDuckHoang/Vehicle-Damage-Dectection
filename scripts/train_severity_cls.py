"""
Thu nghiem: hoc MUC DO hu hong truc tiep tu anh (YOLOv8n-cls) bang nhan nhom gan, so voi luat hien tai.

    python scripts/train_severity_cls.py                 # learning curve 500, 1000, tat ca
    python scripts/train_severity_cls.py --sizes 0       # chi train voi tat ca nhan

Du lieu (khong trung anh giua cac tap):
    train : labeling/train1-4 (anh tap train VehiDE, 1 nguoi gan / anh)
    val   : labeling/part1-4  (chon epoch tot nhat)
    do    : labeling/test (100 anh, y kien so dong 4 nguoi) va wide_test (18 anh Internet)
Ket qua: models/trained/severity_cls_n<N>/, bang so sanh -> reports/severity_cls.md
"""
import argparse
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import label_severity as ls  # noqa: E402
from subjective_analyze import SEV, SYS_TO_IDX, wkappa  # noqa: E402
from train import get_pretrained  # noqa: E402

CLS_ROOT = ROOT / "datasets" / "severity_cls"  # datasets/ nam trong .gitignore
TRAINED = ROOT / "models" / "trained"


def link(src, dst):
    """Hard link (khong ton dung luong, khong sao chep dataset); khac o dia thi copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build(name, train_items, val_items):
    """Thu muc theo dinh dang phan loai cua Ultralytics: <split>/<nhan>/<anh>."""
    out = CLS_ROOT / name
    if out.exists():
        shutil.rmtree(out)  # chi xoa thu muc tam do chinh script nay tao
    for split, items in [("train", train_items), ("val", val_items)]:
        for path, label in items:
            link(path, out / split / str(label) / path.name)
    return out


def labeled(sets):
    paths = ls.image_paths(sets)
    truth = ls.load_truth(sets)
    return [(paths[fn], int(v)) for fn, v in truth.items()]


def metrics(truth, pred):
    d = np.array(pred) - np.array(truth)
    return f"{(d == 0).mean():.1%}", f"{(abs(d) <= 1).mean():.1%}", f"{wkappa(truth, pred):.2f}"


def evaluate(predict, sets):
    items = labeled(sets)
    return metrics([y for _, y in items], [predict(p) for p, _ in items])


def rule_predictor():
    sys.path.insert(0, str(ROOT / "app"))
    from services import detection as det
    model = det.load_model()
    return lambda p: SYS_TO_IDX[det.analyze_image(model, ls.load_image(p))["severity"]["level_name"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[500, 1000, 0], help="0 = tat ca nhan")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    from ultralytics import YOLO
    train_all = labeled(["train1", "train2", "train3", "train4"])
    random.Random(0).shuffle(train_all)
    val = labeled(["part1", "part2", "part3", "part4"])
    weights = get_pretrained("yolov8n-cls.pt")

    rows = [("Luật hiện tại", "–", *evaluate(rule_predictor(), ["test"]), *evaluate(rule_predictor(), ["wide_test"]))]
    for n in a.sizes:
        items = train_all if n == 0 else train_all[:n]
        name = f"severity_cls_n{len(items)}"
        data = build(name, items, val)
        model = YOLO(str(weights))
        model.train(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, patience=10, workers=0,  # workers>0 het RAM voi anh goc lon
                    device=0, seed=0, project=str(TRAINED), name=name, exist_ok=False, plots=True, verbose=False)
        best = YOLO(str(Path(model.trainer.save_dir) / "weights" / "best.pt"))
        pred = lambda p: int(best.names[best.predict(str(p), imgsz=a.imgsz, verbose=False)[0].probs.top1])
        rows.append((f"YOLOv8n-cls, {len(items)} ảnh", Path(model.trainer.save_dir).name,
                     *evaluate(pred, ["test"]), *evaluate(pred, ["wide_test"])))
        print(rows[-1], flush=True)

    dist = {s: np.bincount([y for _, y in labeled([s])], minlength=4).tolist() for s in ["test", "wide_test"]}
    L = ["# Học mức độ trực tiếp từ ảnh (YOLOv8n-cls)", "",
         "> Sinh tự động bởi `scripts/train_severity_cls.py`. Nhãn do nhóm tự gán (chủ quan).", "",
         f"- Train: `train1`–`train4`, {len(train_all)} ảnh có nhãn (ảnh tập train VehiDE, 1 người gán / ảnh).",
         f"- Chọn epoch tốt nhất: `part1`–`part4`, {len(val)} ảnh.",
         f"- Đo: `test` (100 ảnh, ý kiến số đông 4 người, phân bố {dict(zip(SEV, dist['test']))}) và "
         f"`wide_test` (18 ảnh Internet, phân bố {dict(zip(SEV, dist['wide_test']))}). Không ảnh đo nào dùng để train.",
         f"- imgsz {a.imgsz}, tối đa {a.epochs} epoch, patience 10.", "",
         "| Phương pháp | Thư mục model | test: trùng | test: lệch ≤ 1 | test: κ | wide: trùng | wide: lệch ≤ 1 | wide: κ |",
         "|---|---|---|---|---|---|---|---|"]
    L += ["| " + " | ".join(r) + " |" for r in rows]
    (ROOT / "reports" / "severity_cls.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":  # bat buoc tren Windows khi workers > 0
    assert metrics([1, 2, 3], [1, 2, 3])[0] == "100.0%"
    main()
