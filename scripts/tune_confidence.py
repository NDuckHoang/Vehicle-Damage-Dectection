"""
Chon nguong confidence cho web demo dua tren SO LIEU tap validation (khong chinh theo 1 anh).

Do tai cac nguong (mac dinh 0.25, 0.20, 0.15, 0.10):
1. Mask Precision / Recall / F1 (trung binh 7 class) - lay tu duong cong cua model.val().
2. Tac dong len uoc luong muc do (2.324 anh val):
   - so anh model khong phat hien gi,
   - do nhat quan muc do tinh tu du doan so voi muc do tinh tu nhan that.

Toi uu toc do: chay model 1 lan o nguong thap nhat, roi LOC theo confidence cho cac nguong cao hon
(tuong duong chay rieng: NMS chi loai vung bi vung co confidence CAO HON de len).

Chay:
    python scripts/tune_confidence.py
Ket qua: reports/confidence_tuning.md, results/confidence/confidence_tuning.png
"""
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from app.services import detection as det  # noqa: E402
from app.services import severity as sv  # noqa: E402

VAL_IMG = PROJECT_ROOT / "dataset" / "images" / "val"
VAL_LBL = PROJECT_ROOT / "dataset" / "labels" / "val"
DATA_YAML = PROJECT_ROOT / "dataset" / "data.yaml"
OUT_DIR = PROJECT_ROOT / "results" / "confidence"
REPORT = PROJECT_ROOT / "reports" / "confidence_tuning.md"
THRESHOLDS = [0.25, 0.20, 0.15, 0.10]
NONE = "Không phát hiện"


def curve_metrics(model):
    """Mask P/R/F1 trung binh cac class theo confidence, tu model.val() (nguong NMS mac dinh rat thap)."""
    device = 0 if torch.cuda.is_available() else "cpu"
    m = model.val(data=str(DATA_YAML), split="val", imgsz=640, batch=8, device=device,
                  plots=False, verbose=False, workers=2, project=str(OUT_DIR), name="val", exist_ok=True)
    px = np.asarray(m.seg.px)                        # truc confidence 0..1 (1000 diem)
    p, r, f1 = (np.asarray(c).mean(0) for c in (m.seg.p_curve, m.seg.r_curve, m.seg.f1_curve))
    at = {t: (float(np.interp(t, px, p)), float(np.interp(t, px, r)), float(np.interp(t, px, f1)))
          for t in THRESHOLDS}
    best = int(np.argmax(f1))
    return px, p, r, f1, at, (float(px[best]), float(f1[best]))


def gt_severity(label_path, names, cfg):
    """Muc do tinh tu nhan that (giong analyze_severity.py)."""
    regs, polys = [], []
    for line in label_path.read_text().splitlines():
        if line.strip():
            v = line.split()
            pts = np.array(v[1:], dtype=float).reshape(-1, 2)
            regs.append(sv.region_severity(names[int(v[0])], sv.polygon_area_norm(pts), cfg))
            polys.append(pts)
    return sv.image_severity(regs, sv.union_area_ratio(polys), cfg)["level_name"]


def pred_severity(res, conf, cfg):
    """Muc do tu du doan, chi giu cac vung co confidence >= conf."""
    regs = [g for g in res["regions"] if g["confidence"] >= conf]
    if not regs:
        return NONE, 0
    h, w = res["height"], res["width"]
    union = np.zeros((h, w), np.uint8)
    for g in regs:
        cv2.fillPoly(union, [np.array(p, dtype=np.int32) for p in g["polygons"]], 1)
    sev = sv.image_severity([{"level": g["severity"]["level"]} for g in regs], float(union.mean()), cfg)
    return sev["level_name"], len(regs)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = det.load_model()
    cfg = sv.load_config()

    print("1) Duong cong P/R/F1 tu model.val() ...")
    px, p, r, f1, at, (best_conf, best_f1) = curve_metrics(model)

    print("2) Chay model 1 lan (conf = %.2f) tren tap val ..." % min(THRESHOLDS))
    rows = []
    imgs = sorted(VAL_IMG.glob("*.jpg"))
    for i, path in enumerate(imgs):
        res = det.analyze_image(model, cv2.imread(str(path)), conf=min(THRESHOLDS))
        row = {"image": path.name, "gt": gt_severity(VAL_LBL / (path.stem + ".txt"), model.names, cfg),
               "n_gt": sum(1 for l in (VAL_LBL / (path.stem + ".txt")).read_text().splitlines() if l.strip())}
        for t in THRESHOLDS:
            row[f"pred_{t}"], row[f"n_{t}"] = pred_severity(res, t, cfg)
        rows.append(row)
        if (i + 1) % 500 == 0:
            print(f"   {i + 1}/{len(imgs)}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "per_image.csv", index=False, encoding="utf-8")

    lvl = {n: k for k, n in enumerate(sv.LEVELS)}
    summary = []
    for t in THRESHOLDS:
        pred = df[f"pred_{t}"]
        both = df[pred != NONE]
        diff = both[f"pred_{t}"].map(lvl) - both["gt"].map(lvl)
        summary.append({
            "conf": t, "P": at[t][0], "R": at[t][1], "F1": at[t][2],
            "missed": int((pred == NONE).sum()), "exact": float((pred == df["gt"]).mean()),
            "within1": float((diff.abs() <= 1).sum() / len(df)),
            "under": int((diff < 0).sum() + (pred == NONE).sum()), "over": int((diff > 0).sum()),
            "regions_per_img": float(df[f"n_{t}"].mean()),
        })
    s = pd.DataFrame(summary)
    print(s.round(3).to_string(index=False))

    # Bieu do
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
    ax[0].plot(px, p, label="Precision")
    ax[0].plot(px, r, label="Recall")
    ax[0].plot(px, f1, label="F1", lw=2.5)
    for t in THRESHOLDS:
        ax[0].axvline(t, color="gray", ls=":", lw=1)
    ax[0].axvline(best_conf, color="red", ls="--", label=f"F1 lớn nhất @ {best_conf:.2f}")
    ax[0].set_xlim(0, 0.8)
    ax[0].set_xlabel("Ngưỡng confidence")
    ax[0].set_title("Mask P / R / F1 (trung bình 7 class) - tập val")
    ax[0].legend()
    x = np.arange(len(THRESHOLDS))
    ax[1].bar(x - 0.2, s["exact"] * 100, 0.4, label="Mức độ trùng nhãn thật (%)")
    ax[1].bar(x + 0.2, s["missed"] / len(df) * 100, 0.4, label="Ảnh không phát hiện gì (%)")
    ax[1].set_xticks(x, [f"{t:.2f}" for t in THRESHOLDS])
    ax[1].set_xlabel("Ngưỡng confidence")
    ax[1].set_title("Tác động lên ước lượng mức độ")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confidence_tuning.png", dpi=120)
    plt.close()

    L = ["# Chọn ngưỡng confidence cho Web demo", "",
         "> Sinh tự động bởi `scripts/tune_confidence.py`, model `yolov8n_seg/best.pt`, "
         f"tập validation {len(df)} ảnh. Ngưỡng được chọn theo số liệu toàn tập, không theo một ảnh riêng lẻ.", "",
         "| Ngưỡng | Mask P | Mask R | Mask F1 | Ảnh không phát hiện | Mức độ trùng nhãn thật | Lệch ≤ 1 mức "
         "| Đánh giá thấp hơn* | Đánh giá cao hơn | Số vùng/ảnh |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for _, x_ in s.iterrows():
        L.append(f"| {x_['conf']:.2f} | {x_['P']:.3f} | {x_['R']:.3f} | **{x_['F1']:.3f}** | "
                 f"{x_['missed']} ({x_['missed'] / len(df) * 100:.1f}%) | **{x_['exact'] * 100:.1f}%** | "
                 f"{x_['within1'] * 100:.1f}% | {x_['under']} | {x_['over']} | {x_['regions_per_img']:.2f} |")
    L += ["", "\\* Đánh giá thấp hơn: tính cả các ảnh không phát hiện được gì.", "",
          f"Ngưỡng cho **Mask F1 lớn nhất** trên đường cong: **{best_conf:.3f}** (F1 = {best_f1:.3f}).", "",
          "Biểu đồ: `results/confidence/confidence_tuning.png`. Chi tiết từng ảnh: "
          "`results/confidence/per_image.csv`."]
    marker = "<!-- PHAN TICH VIET TAY: noi dung ben duoi duoc giu nguyen khi chay lai -->"
    manual = ""
    if REPORT.exists() and marker in REPORT.read_text(encoding="utf-8"):
        manual = REPORT.read_text(encoding="utf-8").split(marker, 1)[1]
    REPORT.write_text("\n".join(L) + "\n\n" + marker + manual, encoding="utf-8")
    print(f"F1 max @ conf={best_conf:.3f} (F1={best_f1:.3f}). Bao cao: {REPORT}")


if __name__ == "__main__":
    main()
