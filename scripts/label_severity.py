"""
Gan nhan muc do hu hong (do nhom tu gan) va cham he thong theo nhan do.

    python scripts/label_severity.py make test --n 100     # tap KIEM TRA (chi de do)
    python scripts/label_severity.py make tune --n 200     # tap CHINH LUAT (khong trung tap test)
    # Gui labeling/<ten>/gan_nhan.html cho thanh vien; chep cac file CSV vao labeling/<ten>/responses/
    python scripts/label_severity.py score test [--model duong/dan/best.pt]
    python scripts/label_severity.py score part1 part2 part3 part4   # gop nhieu tap khong trung anh
    # Anh NGOAI tap val (vd anh tai nan chup toan xe): them --images <thu muc>, --n 0 = lay het anh con lai
    python scripts/label_severity.py make wide_test --images D:\\anh_toan_xe --n 15
    python scripts/label_severity.py make wide_tune --images D:\\anh_toan_xe --n 0
"""
import argparse
import base64
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "app"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from services import detection as det  # noqa: E402
from subjective_analyze import SEV, SYS_TO_IDX, wkappa  # noqa: E402

VAL_IMG = PROJECT_ROOT / "dataset" / "images" / "val"
LABEL_DIR = PROJECT_ROOT / "labeling"


def majority(labels):
    """Trung vi cac nguoi gan, 0.5 lam tron len."""
    return int(np.floor(np.median(labels) + 0.5))


IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def image_dir(set_name):
    """Thu muc anh cua 1 tap: mac dinh tap val, hoac thu muc ghi trong image_dir.txt (anh ngoai)."""
    f = LABEL_DIR / set_name / "image_dir.txt"
    return Path(f.read_text(encoding="utf-8").strip()) if f.exists() else VAL_IMG


def image_paths(set_names):
    """{ten anh: duong dan day du} cho cac tap."""
    return {fn: image_dir(s) / fn for s in set_names
            for fn in json.loads((LABEL_DIR / s / "images.json").read_text(encoding="utf-8"))}


def load_image(path):
    return det.read_image(Path(path).read_bytes())  # doc bytes: duong dan tieng Viet van chay tren Windows


def make(name, n, seed, src=None):
    out = LABEL_DIR / name
    if (out / "images.json").exists():
        sys.exit(f"{out} da co. Tao lai se lam lech nhan da gan -> dung ten khac.")
    src = Path(src) if src else VAL_IMG
    if not src.is_dir():
        sys.exit(f"Khong thay thu muc anh: {src}")
    used = {x for f in LABEL_DIR.glob("*/images.json") for x in json.loads(f.read_text(encoding="utf-8"))}
    pool = [p.name for p in sorted(src.iterdir()) if p.suffix.lower() in IMG_EXT and p.name not in used]
    if n == 0 or n > len(pool):
        n = len(pool)
    if n == 0:
        sys.exit(f"Thu muc {src} khong con anh nao chua dung.")
    names = random.Random(seed).sample(pool, n)
    items = []
    for fn in names:
        img = load_image(src / fn)
        s = min(1.0, 900 / max(img.shape[:2]))
        buf = cv2.imencode(".jpg", cv2.resize(img, None, fx=s, fy=s), [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
        items.append({"id": fn, "src": "data:image/jpeg;base64," + base64.b64encode(buf).decode()})
    (out / "responses").mkdir(parents=True, exist_ok=True)
    env = Environment(loader=FileSystemLoader(str(PROJECT_ROOT / "app" / "templates")), autoescape=True)
    html = env.get_template("label_form.html").render(set_name=name, items=items)
    (out / "gan_nhan.html").write_text(html, encoding="utf-8")
    (out / "images.json").write_text(json.dumps(names, indent=1), encoding="utf-8")
    if src != VAL_IMG:
        (out / "image_dir.txt").write_text(str(src.resolve()), encoding="utf-8")
    print(f"Da tao {out / 'gan_nhan.html'} ({n} anh tu {src})")


def load_truth(set_names):
    """Nhan cua nhom: Series (anh -> 0..3, y kien so dong), bo nhan S."""
    return read_labels(set_names)[2]


def read_labels(set_names):
    """Doc + kiem tra CSV cua cac tap. Tra ve (danh sach anh, bang anh x nguoi gan, nhan so dong)."""
    names, files = [], []
    for name in set_names:
        out = LABEL_DIR / name
        names += json.loads((out / "images.json").read_text(encoding="utf-8"))
        found = sorted((out / "responses").glob("*.csv"))
        if not found:
            sys.exit(f"Chua co file CSV trong {out / 'responses'}")
        files += found
    df = pd.concat([pd.read_csv(f, encoding="utf-8-sig", dtype=str) for f in files])
    bad = df[~df["image"].isin(names) | ~df["label"].isin(list("0123S"))]
    if len(bad):
        sys.exit(f"CSV co dong khong thuoc tap {set_names} hoac nhan sai:\n{bad.head()}")
    df = df.drop_duplicates(["rater", "image"], keep="last")
    table = df[df["label"] != "S"].astype({"label": int}).pivot(index="image", columns="rater", values="label")
    truth = table.apply(lambda r: majority(r.dropna()), axis=1)
    return names, table, truth


def score(set_names, model_path):
    names, table, truth = read_labels(set_names)
    model = det.load_model(model_path)
    paths = image_paths(set_names)
    pred, pred_all = [], []
    for fn in truth.index:
        res = det.analyze_image(model, load_image(paths[fn]))
        pred.append(SYS_TO_IDX[res["severity"]["level_name"]])
        pred_all.append(SYS_TO_IDX[(res["severity_all"] or res["severity"])["level_name"]])

    print(f"{len(table.columns)} nguoi gan, {len(truth)}/{len(names)} anh co nhan | model: {model_path}")
    for title, p in [("Muc chinh", pred), ("Tinh ca vung nghi ngo", pred_all)]:
        d = np.array(p) - truth.values
        print(f"{title}: trung khop {(d == 0).mean():.1%}, lech <=1 muc {(abs(d) <= 1).mean():.1%}, "
              f"thap hon {(d < 0).sum()}, cao hon {(d > 0).sum()}, Kappa {wkappa(truth.values, p):.2f}")
    print("Ma tran muc chinh (hang: nhom gan, cot: he thong):")
    cm = pd.crosstab(truth.values, np.array(pred)).reindex(index=range(4), columns=range(4), fill_value=0)
    cm.index = cm.columns = SEV
    print(cm.to_string())
    raters = list(table.columns)
    if len(raters) > 1:
        both = table.dropna()
    if len(raters) > 1 and len(both):  # moi nguoi gan anh rieng -> khong do duoc dong y
        ks = [wkappa(both[a], both[b]) for i, a in enumerate(raters) for b in raters[i + 1:]]
        print(f"Dong y giua nguoi gan (Kappa trung binh): {np.nanmean(ks):.2f}")
    truth.map(lambda v: SEV[v]).to_csv(LABEL_DIR / f"labels_{'_'.join(set_names)}.csv", header=["label"], encoding="utf-8-sig")


if __name__ == "__main__":
    assert [majority(x) for x in ([1], [1, 2], [1, 1, 3], [0, 3, 3])] == [1, 2, 1, 3]
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "score"])
    ap.add_argument("name", nargs="+")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model", default=str(det.DEFAULT_MODEL))
    ap.add_argument("--images", help="thu muc anh ngoai tap val")
    a = ap.parse_args()
    if a.cmd == "make":
        for name in a.name:
            make(name, a.n, a.seed, a.images)
    else:
        score(a.name, a.model)
