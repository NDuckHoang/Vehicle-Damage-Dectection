"""
Phat hien + phan doan vung hu hong tren 1 anh bang YOLOv8-Seg, roi uoc luong muc do.

Ham chinh:
    load_model(path)                 -> nap model 1 lan
    check_image_quality(img)         -> canh bao anh nho / mo / qua toi / qua sang
    analyze_image(model, img, conf)  -> dict ket qua (vung hu hong, dien tich, muc do)
    draw_result(img, result)         -> anh da ve mask + nhan
"""
from pathlib import Path

import cv2
import numpy as np

from . import severity as sv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "trained" / "yolov8n_seg" / "weights" / "best.pt"
# Hien thi 2 tang (chon dua tren scripts/tune_confidence.py, xem reports/confidence_tuning.md):
#   confidence >= CONFIRM_CONF               -> vung CHAC CHAN, dung de tinh muc do chinh
#   DEFAULT_CONF <= confidence < CONFIRM_CONF -> vung NGHI NGO: van hien thi (net dut) de giam bo sot,
#                                               nhung KHONG tinh vao muc do chinh (tranh bao nham)
DEFAULT_CONF = 0.15   # nguong thap nhat de hien thi
CONFIRM_CONF = 0.25   # nguong vung chac chan

# Mau BGR co dinh cho tung class (giong cac script truc quan hoa)
CLASS_COLORS = {
    "Dent": (0, 0, 255), "Scratch": (0, 200, 255), "Broken glass": (255, 128, 0),
    "Lost part": (200, 0, 200), "Punctured": (0, 200, 0), "Torn": (255, 0, 128),
    "Broken light": (0, 128, 255),
}
# Ten tieng Viet de hien thi tren web / bao cao
CLASS_VI = {
    "Dent": "Móp, lõm", "Scratch": "Trầy sơn", "Broken glass": "Vỡ kính",
    "Lost part": "Mất bộ phận", "Punctured": "Thủng", "Torn": "Rách", "Broken light": "Bể đèn",
}

# Model nhan dien BO PHAN xe (YOLOv8n-Seg train tren dataset carparts-seg cua Ultralytics).
# Khong co file -> bo qua phan bo phan, web van chay binh thuong.
PARTS_MODEL = PROJECT_ROOT / "models" / "trained" / "parts_yolov8n_seg" / "weights" / "best.pt"
PART_VI = {
    "back_bumper": "Cản sau", "back_door": "Cửa sau", "back_glass": "Kính sau",
    "back_left_door": "Cửa sau trái", "back_left_light": "Đèn sau trái", "back_light": "Đèn sau",
    "back_right_door": "Cửa sau phải", "back_right_light": "Đèn sau phải", "front_bumper": "Cản trước",
    "front_door": "Cửa trước", "front_glass": "Kính chắn gió", "front_left_door": "Cửa trước trái",
    "front_left_light": "Đèn trước trái", "front_light": "Đèn trước", "front_right_door": "Cửa trước phải",
    "front_right_light": "Đèn trước phải", "hood": "Nắp capo", "left_mirror": "Gương trái",
    "right_mirror": "Gương phải", "tailgate": "Cửa cốp (hatchback)", "trunk": "Nắp cốp", "wheel": "Bánh xe",
}  # "object" (vat the khong ro) bi bo qua
PART_MIN_OVERLAP = 0.2  # vung hu hong phai nam >= 20% tren bo phan moi gan; thap hon -> "Không xác định"
PART_CONF = 0.25
UNKNOWN_PART = "Không xác định"
# Bể đèn chỉ nằm trên bộ phận đèn, vỡ kính chỉ nằm trên kính/gương (so theo tên tiếng Anh của lớp bộ phận)
DAMAGE_PART_KEYS = {"Broken light": ("light",), "Broken glass": ("glass", "mirror")}


def detect_parts(img):
    """Mask (h, w) cua tung bo phan xe: list (ten_tieng_Anh, ten_tieng_Viet, mask). Rong neu chua co model."""
    if not PARTS_MODEL.exists():
        return []
    m = load_model(PARTS_MODEL)
    r = m.predict(img, conf=PART_CONF, retina_masks=True, verbose=False)[0]
    if r.masks is None:
        return []
    masks = r.masks.data.cpu().numpy() > 0.5
    return [(m.names[c], PART_VI[m.names[c]], mk)
            for c, mk in zip(r.boxes.cls.int().tolist(), masks) if m.names[c] in PART_VI]


def _best_overlap(filled, parts):
    """Bo phan chong lan nhieu nhat voi vung hu hong (ti le tren dien tich vung hu hong)."""
    area = filled.sum()
    best, best_ov = None, 0.0
    for _, vi, mk in parts:
        ov = (filled.astype(bool) & mk).sum() / area if area else 0.0
        if ov > best_ov:
            best, best_ov = vi, ov
    return best, round(float(best_ov), 3)


def assign_part(filled, parts, damage_class=""):
    """
    Gan bo phan cho 1 vung hu hong. Tra ve (ten_bo_phan, ti_le_chong_lan).
    - Be den / vo kinh: chi gan vao bo phan dung loai (den / kinh, guong). Neu khong co -> "gần <bo phan>".
    - Mat bo phan: bo phan da mat nen chi ghi vi tri "gần <bo phan>".
    - Chong lan < PART_MIN_OVERLAP -> "Không xác định".
    """
    best, ov = _best_overlap(filled, parts)
    keys = DAMAGE_PART_KEYS.get(damage_class)
    if keys:
        match, m_ov = _best_overlap(filled, [p for p in parts if any(k in p[0] for k in keys)])
        if m_ov >= PART_MIN_OVERLAP:
            return match, m_ov
    if ov < PART_MIN_OVERLAP:
        return UNKNOWN_PART, ov
    return ("gần " + best if keys or damage_class == "Lost part" else best), ov

_model_cache = {}


def load_model(path=DEFAULT_MODEL):
    """Nap model YOLO (chi nap 1 lan cho moi duong dan)."""
    from ultralytics import YOLO
    path = str(path)
    if path not in _model_cache:
        if not Path(path).exists():
            raise FileNotFoundError(f"Không tìm thấy model: {path}")
        _model_cache[path] = YOLO(path)
    return _model_cache[path]


def read_image(path_or_bytes):
    """Doc anh tu duong dan hoac bytes. Tra ve anh BGR, hoac raise ValueError neu khong hop le."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        img = cv2.imdecode(np.frombuffer(path_or_bytes, np.uint8), cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(str(path_or_bytes))
    if img is None:
        raise ValueError("Tệp không phải ảnh hợp lệ hoặc ảnh bị hỏng.")
    return img


def check_image_quality(img):
    """
    Canh bao chat luong anh (khong chan xu ly, chi bao cho nguoi dung).
    Nguong mang tinh kinh nghiem.
    """
    warnings = []
    h, w = img.shape[:2]
    if min(h, w) < 320:
        warnings.append(f"Ảnh độ phân giải thấp ({w}x{h}), kết quả có thể kém chính xác.")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Do net: phuong sai cua Laplacian (cang nho cang mo)
    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
    if sharp < 30:
        warnings.append(f"Ảnh có vẻ bị mờ (độ nét {sharp:.0f}).")
    mean = gray.mean()
    if mean < 40:
        warnings.append(f"Ảnh quá tối (độ sáng trung bình {mean:.0f}/255).")
    elif mean > 225:
        warnings.append(f"Ảnh quá sáng (độ sáng trung bình {mean:.0f}/255).")
    return warnings


def analyze_image(model, img, conf=DEFAULT_CONF, imgsz=640):
    """
    Chay model tren 1 anh BGR. Tra ve:
        width, height, regions (list), n_confirmed, n_suspect, total_area_ratio,
        severity (muc chinh, chi tu vung chac chan),
        severity_all (muc tham khao tinh ca vung nghi ngo; None neu khong co vung nghi ngo),
        quality_warnings
    Moi region: id, class, class_vi, confidence, suspect, area_px, area_ratio, polygons, severity,
                part (bo phan xe, neu co model bo phan), part_overlap
    """
    h, w = img.shape[:2]
    cfg = sv.load_config()
    # retina_masks=True: mask tra ve dung kich thuoc anh goc (h, w)
    r = model.predict(img, conf=conf, imgsz=imgsz, retina_masks=True, verbose=False)[0]
    parts = detect_parts(img) if r.masks is not None else []

    regions = []
    union_confirmed = np.zeros((h, w), np.uint8)  # hop cac vung chac chan
    union_all = np.zeros((h, w), np.uint8)        # hop tat ca vung (ke ca nghi ngo)
    if r.masks is not None:
        classes = r.boxes.cls.int().tolist()
        confs = r.boxes.conf.tolist()
        masks = (r.masks.data.cpu().numpy() > 0.5).astype(np.uint8)  # (n, h, w)
        for cid, c, m in zip(classes, confs, masks):
            # 1 mask co the gom nhieu manh roi -> lay contour ngoai cua TUNG manh
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = [k for k in contours if len(k) >= 3]
            if not contours:
                continue
            # To kin cac contour (giong polygon nhan that: khong co lo) roi dem pixel
            filled = np.zeros((h, w), np.uint8)
            cv2.drawContours(filled, contours, -1, 1, thickness=-1)
            area_px = int(filled.sum())
            ratio = area_px / (h * w)  # dien tich mask / dien tich anh
            suspect = c < max(conf, CONFIRM_CONF)  # nguoi dung keo nguong >= 0.25 -> khong co vung nghi ngo
            if not suspect:
                union_confirmed |= filled
            union_all |= filled
            name = model.names[cid]
            regions.append({
                "id": len(regions) + 1,
                "class": name,
                "class_vi": CLASS_VI.get(name, name),
                "confidence": round(float(c), 3),
                "suspect": bool(suspect),
                "area_ratio": round(float(ratio), 6),
                "area_px": area_px,
                # Danh sach polygon (moi manh 1 polygon), rut gon diem de file JSON nho
                "polygons": [cv2.approxPolyDP(k, 1.5, True).reshape(-1, 2).tolist() for k in contours],
                "severity": sv.region_severity(name, ratio, cfg),
            })
            if PARTS_MODEL.exists():
                regions[-1]["part"], regions[-1]["part_overlap"] = assign_part(filled, parts, name)

    # Muc do CHINH: chi tu vung chac chan. Dien tich = HOP cac mask (khong dem trung chong lan)
    confirmed = [g for g in regions if not g["suspect"]]
    total = float(union_confirmed.mean())
    severity = sv.image_severity([{"level": g["severity"]["level"]} for g in confirmed], total, cfg)
    # Muc do THAM KHAO: tinh ca vung nghi ngo (chi khi co vung nghi ngo)
    n_suspect = len(regions) - len(confirmed)
    severity_all = None
    if n_suspect:
        severity_all = sv.image_severity([{"level": g["severity"]["level"]} for g in regions],
                                         float(union_all.mean()), cfg)
    classes_all = [g["class"] for g in regions]
    severity = sv.expert_heavy(severity, classes_all, cfg)
    if severity_all:
        severity_all = sv.expert_heavy(severity_all, classes_all, cfg)
    result = {
        "width": w, "height": h,
        "regions": regions,
        "n_confirmed": len(confirmed),
        "n_suspect": n_suspect,
        "total_area_ratio": round(total, 6),
        "total_area_ratio_all": round(float(union_all.mean()), 6),
        "severity": severity,
        "severity_all": severity_all,
        "quality_warnings": check_image_quality(img),
    }
    result["review"] = review_reasons(result)
    return result


LOW_CONF = 0.4        # vung quyet dinh muc do ma confidence duoi muc nay -> ket luan yeu
BIG_REGION = 0.5      # 1 vung chiem hon 50% anh -> de la model to thua


def review_reasons(result):
    """Ly do anh can NGUOI kiem tra lai (rong = khong co dau hieu dang ngo). Moi ly do gan voi loi da gap."""
    why = []
    sev, sev_all = result["severity"], result["severity_all"]
    confirmed = [g for g in result["regions"] if not g["suspect"]]
    if sev["level"] is None:
        why.append("Không phát hiện vùng hư hỏng chắc chắn: nếu ảnh có hư hỏng nhìn thấy được thì model đã bỏ sót.")
    if sev_all and sev_all["level"] != sev["level"]:
        why.append(f"Vùng nghi ngờ làm thay đổi kết luận ({sev['level_name']} → {sev_all['level_name']}).")
    big = [g for g in confirmed if g["area_ratio"] > BIG_REGION]
    if big:
        why.append(f"Có vùng chiếm hơn {BIG_REGION:.0%} ảnh ({', '.join(g['class_vi'] for g in big)}): "
                   "kiểm tra vùng tô có khớp với hư hỏng thật không.")
    if sev["level"] is not None:
        top = [g for g in confirmed if g["severity"]["level"] == max(x["severity"]["level"] for x in confirmed)]
        if top and max(g["confidence"] for g in top) < LOW_CONF:
            why.append(f"Mức độ dựa trên vùng có độ tin cậy thấp (< {LOW_CONF:.0%}).")
    if any(r.startswith("Quy tắc chuyên gia") for r in sev.get("reasons", [])):
        why.append("Mức Nặng do quy tắc chuyên gia đặt tay (nhiều loại hư hỏng và có mất bộ phận).")
    elif sev["level"] == 2:
        why.append("Mức Nặng: nên có giám định viên xác nhận trước khi đưa ra quyết định.")
    if result["quality_warnings"]:
        why.append("Ảnh có vấn đề chất lượng (xem cảnh báo bên dưới).")
    return why


def draw_dashed_polygon(img, pts, color, thick, dash):
    """Ve vien polygon bang NET DUT (OpenCV khong co san): chia moi canh thanh cac doan dash px."""
    pts = np.vstack([pts, pts[:1]]).astype(float)  # khep kin polygon
    draw = True
    carry = 0.0  # phan con du cua doan truoc, de net dut lien mach qua cac dinh
    for a, b in zip(pts[:-1], pts[1:]):
        length = np.hypot(*(b - a))
        pos = 0.0
        while pos < length:
            step = min(dash - carry, length - pos)
            p1, p2 = a + (b - a) * pos / length, a + (b - a) * (pos + step) / length
            if draw:
                cv2.line(img, tuple(p1.astype(int)), tuple(p2.astype(int)), color, thick, cv2.LINE_AA)
            pos += step
            carry += step
            if carry >= dash:
                carry, draw = 0.0, not draw


def draw_result(img, result):
    """
    Ve ket qua: vung CHAC CHAN = to mau ban trong suot + vien lien;
    vung NGHI NGO = chi vien NET DUT, nhan co dau '?'. Nhan: '#id Class conf%'.
    """
    out = img.copy()
    overlay = img.copy()
    for g in result["regions"]:
        if not g.get("suspect"):
            polys = [np.array(p, dtype=np.int32) for p in g["polygons"]]
            cv2.fillPoly(overlay, polys, CLASS_COLORS.get(g["class"], (255, 255, 255)))
    out = cv2.addWeighted(overlay, 0.4, out, 0.6, 0)

    s = max(img.shape[:2]) / 1000  # co chu theo kich thuoc anh
    thick = max(1, int(2 * s))
    # Ve vung nghi ngo truoc, vung chac chan sau (nhan chac chan nam tren)
    for g in sorted(result["regions"], key=lambda g: not g.get("suspect")):
        color = CLASS_COLORS.get(g["class"], (255, 255, 255))
        polys = [np.array(p, dtype=np.int32) for p in g["polygons"]]
        if g.get("suspect"):
            for p in polys:
                draw_dashed_polygon(out, p, color, thick, dash=max(6, int(12 * s)))
            label = f"? #{g['id']} {g['class']} {g['confidence'] * 100:.0f}%"
        else:
            cv2.polylines(out, polys, True, color, thick, cv2.LINE_AA)
            label = f"#{g['id']} {g['class']} {g['confidence'] * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, thick)
        pts = np.vstack(polys)
        x, y = pts[np.argmin(pts[:, 1])]  # dat nhan o diem cao nhat cua vung
        x = int(min(max(x, 0), out.shape[1] - tw - 4))
        y = int(max(y, th + 6))
        cv2.rectangle(out, (x, y - th - 6), (x + tw + 4, y), color, -1)
        cv2.putText(out, label, (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s,
                    (255, 255, 255), thick, cv2.LINE_AA)
    return out
