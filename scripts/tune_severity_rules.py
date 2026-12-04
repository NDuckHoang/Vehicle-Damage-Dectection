"""
Chinh tham so luat muc do theo nhan cua nhom (labeling/), roi DO MOT LAN tren tap test.

- Chinh tren: labeling/part1..part4 (moi anh 1 nguoi gan) + labeling/wide_tune neu co
  (anh tai nan chup toan xe). Hai nhom anh duoc tinh NGANG NHAU (trong so mau) du so luong khac nhau.
- Kiem tra:   labeling/test (VehiDE) va labeling/wide_test (chup toan xe) neu co, do RIENG tung tap.
  KHONG dung de chinh.
- Tham so thu: trong so tung loai {0,1,2}, he so nguong dien tich {1,2,4},
  diem cat Nhe/Trung binh, co/khong tang muc khi hu hong lan rong.
- Muc tieu: Cohen's Kappa trong so tuyen tinh lon nhat (phat ca kieu "luon doan Nhe").

Chay:   python scripts/tune_severity_rules.py            # in ket qua, KHONG ghi config
        python scripts/tune_severity_rules.py --apply    # ghi luat moi vao severity_config.json
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "app"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from services import detection as det  # noqa: E402
from services import severity as sv  # noqa: E402
from label_severity import LABEL_DIR, image_paths, load_image, load_truth  # noqa: E402
from subjective_analyze import SYS_TO_IDX  # noqa: E402

CLASSES = list(sv.TYPE_WEIGHT)
CACHE = PROJECT_ROOT / "results" / "rule_tuning" / "features.json"
REPORT = PROJECT_ROOT / "reports" / "rule_tuning.md"
SCALES = [1.0, 2.0, 4.0]
CUTS = [(a, b) for a in (1, 2, 3) for b in (a + 1, a + 2)]


def features(images, paths):
    """Vung hu hong CHAC CHAN cua tung anh (chay model 1 lan, luu cache theo ten anh)."""
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [f for f in images if f not in cache]
    if todo:
        model = det.load_model()
        for i, fn in enumerate(todo):
            r = det.analyze_image(model, load_image(paths[fn]))
            cache[fn] = {"regions": [[g["class"], g["area_ratio"]] for g in r["regions"] if not g["suspect"]],
                         "total": r["total_area_ratio"], "level": SYS_TO_IDX[r["severity"]["level_name"]]}
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(todo)}")
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache))
    return [cache[f] for f in images]


class Fast:
    """Tinh muc do cho nhieu anh cung luc bang numpy (giong het severity.py)."""

    def __init__(self, feats, cfg):
        self.n = len(feats)
        cls, area, owner = [], [], []
        for i, f in enumerate(feats):
            for c, a in f["regions"]:
                cls.append(CLASSES.index(c))
                area.append(a)
                owner.append(i)
        self.cls, self.owner = np.array(cls, int), np.array(owner, int)
        area = np.array(area)
        p50 = np.array([cfg["classes"][c]["p50"] for c in CLASSES])[self.cls]
        p90 = np.array([cfg["classes"][c]["p90"] for c in CLASSES])[self.cls]
        self.area_level = {s: (area > p50 * s).astype(int) + (area > p90 * s) for s in SCALES}
        counts = np.bincount(self.owner, minlength=self.n)
        im = cfg["image"]
        self.has = counts > 0
        self.wide = np.array([f["total"] for f in feats]) > im["total_area_p90"]
        self.wide |= counts > im["region_count_p90"]

    def predict(self, w, scale, cut_light, cut_medium, escalate):
        score = np.asarray(w)[self.cls] + self.area_level[scale]
        lv = (score > cut_light).astype(int) + (score > cut_medium)
        img = np.full(self.n, -1)
        np.maximum.at(img, self.owner, lv)
        if escalate:
            img = np.where(self.wide & (img < 2), img + 1, img)
        return np.where(self.has, img + 1, 0)  # 0 = Khong phat hien; 1..3 = Nhe..Nang


def kappa(y, p, sw=None):
    """Cohen's Kappa trong so tuyen tinh, 4 muc, co trong so mau sw (nhanh hon sklearn)."""
    o = np.zeros((4, 4))
    np.add.at(o, (y, p), 1 if sw is None else sw)
    wt = np.abs(np.subtract.outer(np.arange(4), np.arange(4))) / 3
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    return 1 - (wt * o).sum() / (wt * e).sum()


def metrics(y, p):
    d = p - y
    return {"exact": float((d == 0).mean()), "within1": float((abs(d) <= 1).mean()),
            "kappa": float(kappa(y, p)), "under": int((d < 0).sum()), "over": int((d > 0).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--extra-tune", default="wide_tune", help="tap anh ngoai dung de chinh")
    ap.add_argument("--extra-test", default="wide_test", help="tap anh ngoai dung de kiem tra")
    ap.add_argument("--report", default=str(REPORT))
    args = ap.parse_args()
    cfg = sv.load_config()
    has = lambda s: (LABEL_DIR / s / "responses").is_dir() and any((LABEL_DIR / s / "responses").glob("*.csv"))
    train_sets = ["train1", "train2", "train3", "train4"]  # nhan moi tren anh tap train VehiDE
    groups = ([["part1", "part2", "part3", "part4"]] + ([train_sets] if all(map(has, train_sets)) else [])
              + ([[args.extra_tune]] if has(args.extra_tune) else []))
    tune_sets = [s for g in groups for s in g]
    test_sets = [s for s in ("test", args.extra_test) if has(s)]
    paths = image_paths(tune_sets + test_sets)
    assert len(paths) == sum(len(json.loads((LABEL_DIR / s / "images.json").read_text())) for s in tune_sets + test_sets), \
        "Trung ten anh giua cac tap"
    print("Tinh dac trung (lan dau chay model, sau do dung cache) ...")
    truths = [load_truth(g) for g in groups]
    tune_truth = pd.concat(truths)
    # Trong so mau: moi nhom anh (VehiDE / chup toan xe) dong gop TONG trong so bang nhau
    sw = np.concatenate([np.full(len(t), 1 / len(t)) for t in truths])
    ft_tune = features(list(tune_truth.index), paths)
    yt = tune_truth.values.astype(int)
    fast_t = Fast(ft_tune, cfg)
    print(f"Tap chinh: {', '.join(f'{g[0]}…: {len(t)} anh' for g, t in zip(groups, truths))} | kiem tra: {test_sets}")

    # Tu kiem tra: luat cu tinh bang numpy phai trung voi he thong that; kappa trung sklearn
    old = sv.DEFAULT_RULES
    old_args = ([old["type_weight"][c] for c in CLASSES], old["area_scale"], old["cut_light"],
                old["cut_medium"], old["escalate"])
    if "rules" not in cfg:  # chi so sanh khi he thong dang chay dung luat cu
        assert (fast_t.predict(*old_args) == [f["level"] for f in ft_tune]).all(), "Fast khac severity.py"
    p = fast_t.predict(*old_args)
    assert abs(kappa(yt, p) - cohen_kappa_score(yt, p, labels=range(4), weights="linear")) < 1e-9
    assert abs(kappa(yt, p, sw) - cohen_kappa_score(yt, p, labels=range(4), weights="linear",
                                                    sample_weight=sw)) < 1e-9

    best = None
    for w in itertools.product((0, 1, 2), repeat=len(CLASSES)):
        for s, (a, b), esc in itertools.product(SCALES, CUTS, (True, False)):
            pred = fast_t.predict(w, s, a, b, esc)
            key = (kappa(yt, pred, sw), ((pred == yt) * sw).sum())
            if best is None or key > best[0]:
                best = (key, (w, s, a, b, esc))
    w, s, a, b, esc = best[1]
    new_rules = {"type_weight": dict(zip(CLASSES, map(int, w))), "area_scale": s,
                 "cut_light": a, "cut_medium": b, "escalate": esc}

    rows = []
    evals = [("Chỉnh (" + " + ".join(tune_sets) + ")", fast_t, yt)]
    for s_ in test_sets:
        t = load_truth([s_])
        evals.append((f"Kiểm tra ({s_})", Fast(features(list(t.index), paths), cfg), t.values.astype(int)))
    for name, fast, y in evals:
        rows.append((name, "Luật cũ", metrics(y, fast.predict(*old_args))))
        rows.append((name, "Luật mới", metrics(y, fast.predict(*best[1]))))
        rows.append((name, "Luôn đoán \"Nhẹ\"", metrics(y, np.ones_like(y))))
    for r in rows:
        print(r[0], r[1], {k: round(v, 3) for k, v in r[2].items()})
    print("Luat moi:", new_rules)

    L = ["# Chỉnh luật mức độ theo nhãn của nhóm", "",
         "> Sinh tự động bởi `scripts/tune_severity_rules.py`. Nhãn do các thành viên nhóm tự gán (chủ quan), "
         "không phải giám định viên.", "",
         "- **Tập chỉnh:** " + "; ".join(f"`{', '.join(g)}` ({len(t)} ảnh)" for g, t in zip(groups, truths))
         + (". Các nhóm ảnh được tính **ngang nhau** (trọng số mẫu) dù số lượng khác nhau." if len(groups) > 1 else "."),
         f"- **Tập kiểm tra:** {', '.join(f'`{s}`' for s in test_sets)}, nhãn = ý kiến số đông các người gán. "
         "**Không dùng để chỉnh**, đo riêng từng tập.",
         "- Chọn bộ tham số có Cohen's Kappa (trọng số tuyến tính) lớn nhất trên tập chỉnh, trong "
         f"{3 ** len(CLASSES) * len(SCALES) * len(CUTS) * 2:,} tổ hợp. Kappa phạt việc đoán một mức cho mọi ảnh.", "",
         "| Tập | Luật | Trùng khớp | Lệch ≤ 1 mức | Kappa | Đoán thấp hơn | Đoán cao hơn |",
         "|---|---|---|---|---|---|---|"]
    for name, rule, m in rows:
        L.append(f"| {name} | {rule} | {m['exact']:.1%} | {m['within1']:.1%} | {m['kappa']:.2f} "
                 f"| {m['under']} | {m['over']} |")
    L += ["", "## Tham số", "", "| Tham số | Luật cũ | Luật mới |", "|---|---|---|"]
    for c in CLASSES:
        L.append(f"| Trọng số {c} | {old['type_weight'][c]} | {new_rules['type_weight'][c]} |")
    L += [f"| Hệ số ngưỡng diện tích (× p50, p90) | {old['area_scale']} | {s} |",
          f"| Điểm ≤ … là Nhẹ | {old['cut_light']} | {a} |",
          f"| Điểm ≤ … là Trung bình (lớn hơn là Nặng) | {old['cut_medium']} | {b} |",
          f"| Tăng 1 mức khi hư hỏng lan rộng | {old['escalate']} | {esc} |"]
    Path(args.report).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Bao cao: {args.report}")

    if args.apply:
        cfg["rules"] = new_rules
        sv.CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Da ghi luat moi vao {sv.CONFIG_PATH}")


if __name__ == "__main__":
    main()
