"""
Xu ly 1 "truong hop" gom nhieu anh (nhieu goc chup) do NGUOI DUNG chu dong nhom lai,
tong hop ket qua va xuat bao cao.

Moi truong hop luu trong app/static/results/<case_id>/ :
    NN_original.jpg, NN_result.jpg   anh goc va anh da ve mask (NN = so thu tu anh)
    report.json                      toan bo ket qua (noi bo, trang ket qua doc tu day)
    regions.csv                      bang cac vung hu hong (tai ve, mo duoc bang Excel)
Doi nguong confidence: reanalyze_case() chay lai tren anh goc da luu, cap nhat chinh truong hop do.

Chay thu tu dong lenh:
    python -m app.services.report anh1.jpg anh2.jpg --name "Xe thu nghiem"
"""
import csv
import json
import uuid
from datetime import datetime
from pathlib import Path

import cv2

from . import detection as det
from . import severity as sv

APP_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = APP_DIR / "static" / "results"


def new_case_id():
    """Ma truong hop duy nhat: thoi gian + 6 ky tu ngau nhien (khong ghi de truong hop cu)."""
    return datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]


def process_case(images, case_name="", conf=det.DEFAULT_CONF, model=None):
    """
    images: list (ten_file, du_lieu) voi du_lieu la bytes hoac duong dan.
    Tra ve dict bao cao (da luu ra dia).
    """
    model = model or det.load_model()
    case_id = new_case_id()
    case_dir = RESULTS_DIR / case_id
    case_dir.mkdir(parents=True, exist_ok=False)

    image_results = []
    for idx, (filename, data) in enumerate(images, start=1):
        item = {"index": idx, "filename": filename}
        try:
            img = det.read_image(data)
        except ValueError as e:
            # Anh khong hop le: ghi loi, van xu ly cac anh con lai
            item.update({"error": str(e), "regions": [],
                         "severity": {"level": None, "level_name": "Lỗi ảnh", "reasons": [str(e)]}})
            image_results.append(item)
            continue

        result = det.analyze_image(model, img, conf=conf)
        orig_name, res_name = f"{idx:02d}_original.jpg", f"{idx:02d}_result.jpg"
        cv2.imwrite(str(case_dir / orig_name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(case_dir / res_name), det.draw_result(img, result), [cv2.IMWRITE_JPEG_QUALITY, 92])
        item.update(result)
        item.update({"original": orig_name, "result": res_name})
        image_results.append(item)

    report = {
        "case_id": case_id,
        "case_name": case_name or f"Trường hợp {case_id}",
        "created_at": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        "conf_threshold": conf,
        "images": image_results,
        "summary": summarize(image_results),
        "disclaimer": sv.DISCLAIMER,
    }
    save_report(report, case_dir)
    return report


def reanalyze_case(case_id, conf, model=None):
    """Chay lai 1 truong hop voi nguong confidence moi, dung anh goc da luu (khong can upload lai)."""
    report = load_report(case_id)
    if report is None:
        return None
    model = model or det.load_model()
    case_dir = RESULTS_DIR / case_id
    for item in report["images"]:
        if "error" in item:  # anh loi: giu nguyen thong bao loi
            continue
        img = det.read_image(case_dir / item["original"])
        result = det.analyze_image(model, img, conf=conf)
        cv2.imwrite(str(case_dir / item["result"]), det.draw_result(img, result), [cv2.IMWRITE_JPEG_QUALITY, 92])
        item.update(result)
        if not result["severity_all"]:  # update() khong xoa khoa cu -> dat lai ro rang
            item["severity_all"] = None
    report.update({"conf_threshold": conf, "summary": summarize(report["images"]),
                   "updated_at": datetime.now().strftime("%d/%m/%Y %H:%M:%S")})
    save_report(report, case_dir)
    return report


def summarize(image_results):
    """Tong hop ca truong hop: muc do chung, so vung theo loai, thong ke anh."""
    valid = [r for r in image_results if "error" not in r]
    # Muc do CHINH chi dua tren vung chac chan
    confirmed_view = [{"severity": r["severity"], "regions": [g for g in r["regions"] if not g.get("suspect")]}
                      for r in valid]
    case = sv.case_severity(confirmed_view)
    regions = [g for r in confirmed_view for g in r["regions"]]
    suspects = [g for r in valid for g in r["regions"] if g.get("suspect")]
    by_level = {name: 0 for name in sv.LEVELS}
    for g in regions:
        by_level[g["severity"]["level_name"]] += 1
    worst = max((r for r in valid if r["severity"]["level"] is not None),
                key=lambda r: r["severity"]["level"], default=None)
    # Muc do THAM KHAO neu tinh ca vung nghi ngo (dung severity_all cua anh neu co)
    level_all = None
    if suspects:
        lv = [(r.get("severity_all") or r["severity"])["level"] for r in valid]
        lv = [x for x in lv if x is not None]
        level_all = max(lv) if lv else None
    suspect_types = {}
    for g in suspects:
        suspect_types[g["class"]] = suspect_types.get(g["class"], 0) + 1
    return {
        "level": case["level"],
        "level_name": case["level_name"],
        "note": case["note"],
        "n_images": len(image_results),
        "n_valid_images": len(valid),
        "n_error_images": len(image_results) - len(valid),
        "n_images_with_damage": sum(1 for r in confirmed_view if r["regions"]),
        "n_regions": len(regions),
        "n_suspect": len(suspects),
        "level_all": level_all,
        "level_all_name": sv.LEVELS[level_all] if level_all is not None else None,
        "damage_types": [{"class": c, "class_vi": det.CLASS_VI.get(c, c), "count": n}
                         for c, n in sorted(case["damage_types"].items(), key=lambda kv: -kv[1])],
        "suspect_types": [{"class": c, "class_vi": det.CLASS_VI.get(c, c), "count": n}
                          for c, n in sorted(suspect_types.items(), key=lambda kv: -kv[1])],
        "regions_by_level": by_level,
        "worst_image": worst["index"] if worst else None,
        "by_part": merge_by_part(valid),
        "review": case_review(image_results),
    }


def merge_by_part(valid):
    """
    Hop nhat cac vung CHAC CHAN cua moi goc chup theo BO PHAN xe.
    Moi bo phan: cac loai hu hong, nhung anh thay no, muc cao nhat, va muc o tung anh (de phat hien mau thuan).
    Khong khang dinh la cung mot vet: cung bo phan o 2 anh co the la 1 vet hoac 2 vet khac nhau.
    """
    parts = {}
    for r in valid:
        for g in r["regions"]:
            if g.get("suspect") or "part" not in g:
                continue
            p = parts.setdefault(g["part"], {"part": g["part"], "types": {}, "levels": {}})
            p["types"][g["class_vi"]] = p["types"].get(g["class_vi"], 0) + 1
            lv = g["severity"]["level"]
            p["levels"][r["index"]] = max(lv, p["levels"].get(r["index"], -1))
    out = []
    for p in parts.values():
        lv = max(p["levels"].values())
        out.append({"part": p["part"], "types": p["types"], "images": sorted(p["levels"]),
                    "level": lv, "level_name": sv.LEVELS[lv],
                    "conflict": max(p["levels"].values()) - min(p["levels"].values()) >= 2})
    # Bo phan nang nhat len dau; "Khong xac dinh" xuong cuoi
    return sorted(out, key=lambda p: (p["part"] == det.UNKNOWN_PART, -p["level"], p["part"]))


def case_review(image_results):
    """Can kiem tra thu cong o cap truong hop: anh nao co ly do gi + cac goc chup mau thuan nhau."""
    why = [f"Ảnh {r['index']}: lỗi tệp ảnh." for r in image_results if "error" in r]
    why += [f"Ảnh {r['index']}: {x}" for r in image_results for x in r.get("review", [])]
    levels = [r["severity"]["level"] for r in image_results if r["severity"]["level"] is not None]
    if levels and max(levels) - min(levels) >= 2:
        why.append("Các góc chụp cho mức độ chênh nhau từ 2 mức trở lên: kiểm tra xem có cùng một xe, "
                   "cùng một vết hư hỏng không.")
    for p in merge_by_part([r for r in image_results if "error" not in r]):
        if p["conflict"] and p["part"] != det.UNKNOWN_PART:
            why.append(f"Bộ phận \"{p['part']}\" được đánh giá chênh nhau từ 2 mức trở lên giữa các ảnh "
                       f"{', '.join(map(str, p['images']))}.")
    return why


def save_report(report, case_dir):
    """Ghi report.json va regions.csv."""
    (case_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # utf-8-sig: Excel tren Windows doc dung tieng Viet
    with open(case_dir / "regions.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["anh", "ten_file", "vung", "trang_thai", "bo_phan", "loai", "loai_vi", "confidence",
                    "dien_tich_px", "ti_le_dien_tich_%", "muc_do", "ly_do"])
        for r in report["images"]:
            for g in r["regions"]:
                w.writerow([r["index"], r["filename"], g["id"],
                            "nghi ngờ" if g.get("suspect") else "chắc chắn", g.get("part", ""),
                            g["class"], g["class_vi"],
                            g["confidence"], g["area_px"], round(g["area_ratio"] * 100, 3),
                            g["severity"]["level_name"], g["severity"]["reason"]])


def load_report(case_id):
    """Doc lai bao cao da luu (dung cho trang ket qua cua web)."""
    path = RESULTS_DIR / case_id / "report.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Xu ly 1 truong hop nhieu anh")
    p.add_argument("images", nargs="+")
    p.add_argument("--name", default="")
    p.add_argument("--conf", type=float, default=det.DEFAULT_CONF)
    a = p.parse_args()
    rep = process_case([(Path(x).name, x) for x in a.images], a.name, a.conf)
    s = rep["summary"]
    print(f"Ma truong hop: {rep['case_id']}")
    for r in rep["images"]:
        if "error" in r:
            print(f"  Anh {r['index']} ({r['filename']}): LOI - {r['error']}")
            continue
        print(f"  Anh {r['index']} ({r['filename']}): {len(r['regions'])} vung, "
              f"muc do: {r['severity']['level_name']}, canh bao: {r['quality_warnings']}")
        for g in r["regions"]:
            print(f"     {'?' if g.get('suspect') else ' '}#{g['id']} {g['class']:13s} conf={g['confidence']:.2f} "
                  f"dien tich={g['area_ratio'] * 100:.2f}% -> {g['severity']['level_name']}"
                  + ("  (nghi ngo)" if g.get("suspect") else ""))
    print(f"TONG HOP: {s['level_name']} | {s['n_regions']} vung chac chan | loai: "
          f"{[(d['class'], d['count']) for d in s['damage_types']]}")
    if s["n_suspect"]:
        print(f"  + {s['n_suspect']} vung nghi ngo -> neu tinh ca vung nghi ngo: {s['level_all_name']}")
    print(f"Thu muc: {RESULTS_DIR / rep['case_id']}")
