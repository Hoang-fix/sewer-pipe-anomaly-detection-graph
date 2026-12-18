import base64
import io
import json
import time
from itertools import combinations
from pathlib import Path

import cv2
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image
from ultralytics import RTDETR, YOLO

# ============================================================
# 1. CẤU HÌNH TRANG & CSS TỐI GIẢN, HÀI HÒA (PHỐI HỢP CONFIG.TOML)
# ============================================================
st.set_page_config(
    page_title="Phát hiện & Phân tích Bất thường Đường ống Nước thải",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    [data-testid="stDeployButton"], footer {
        display: none !important;
    }
    header[data-testid="stHeader"] {
        background-color: #f4f6f9 !important;
        border-bottom: 1px solid #e2e8f0;
    }

    .block-container {
        padding-top: 2.2rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1360px;
    }

    section[data-testid="stSidebar"] {
        background-color: #eef2f7 !important;
        border-right: 1px solid #dde4ee;
    }

    .app-header {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb;
        border-radius: 10px;
        padding: 1.05rem 1.4rem;
        margin-bottom: 1.1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .app-header-meta {
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: #2563eb;
        margin-bottom: 0.25rem;
    }
    .app-header-title {
        font-size: 1.42rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0;
        line-height: 1.3;
    }
    .app-header-desc {
        font-size: 0.9rem;
        color: #475569;
        margin-top: 0.3rem;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #ffffff;
        padding: 6px 8px;
        border-radius: 10px;
        border: 1px solid #e2e8f0;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 7px;
        padding: 8px 16px;
        font-weight: 600;
        font-size: 0.9rem;
        color: #475569 !important;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #1e293b !important;
        background-color: #f1f5f9;
    }
    .stTabs [aria-selected="true"] {
        background-color: #eff6ff !important;
        color: #1d4ed8 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #2563eb !important;
    }

    .status-box {
        padding: 0.85rem 1.15rem;
        border-radius: 8px;
        margin: 0.5rem 0 1rem 0;
        font-size: 0.92rem;
        line-height: 1.5;
        border: 1px solid;
        border-left-width: 4px;
    }
    .status-normal {
        background-color: #f0fdf4;
        border-color: #bbf7d0;
        border-left-color: #16a34a;
        color: #166534;
    }
    .status-warning {
        background-color: #fffbeb;
        border-color: #fde68a;
        border-left-color: #d97706;
        color: #92400e;
    }
    .status-danger {
        background-color: #fef2f2;
        border-color: #fecaca;
        border-left-color: #dc2626;
        color: #991b1b;
    }

    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 0.85rem 1.05rem;
        border-radius: 10px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    div[data-testid="stMetricLabel"] p {
        color: #475569 !important;
        font-size: 0.84rem !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-size: 1.48rem !important;
        font-weight: 700 !important;
    }

    label[data-testid="stWidgetLabel"] p {
        color: #334155 !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
    }

    .panel-title {
        font-size: 0.92rem;
        font-weight: 600;
        color: #1e293b;
        margin-bottom: 0.45rem;
    }
    .legend-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.65rem 0.8rem;
    }
    .legend-item {
        display: flex;
        align-items: center;
        gap: 9px;
        padding: 4px 0;
        font-size: 0.86rem;
        color: #334155;
    }
    .legend-dot {
        width: 11px;
        height: 11px;
        border-radius: 3px;
        display: inline-block;
        flex-shrink: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 2. CẤU HÌNH ĐƯỜNG DẪN MÔ HÌNH & 4 NHÃN CHÍNH THỨC
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
RUNS_ULTRA = BASE_DIR / "runs" / "detect"
RUNS_RFDETR = BASE_DIR / "runs" / "rfdetr" / "RF-DETR"
# [ĐÃ CHỈNH SỬA 1]: Ưu tiên đọc coco_nang_cap đồng bộ với dữ liệu train CLAHE
COCO_DATASET_DIR = (
    BASE_DIR / "coco_nang_cap"
    if (BASE_DIR / "coco_nang_cap").exists()
    else BASE_DIR / "coco"
)
COMPARE_DIR = BASE_DIR / "ket_qua_so_sanh"
COOCCUR_DIR = BASE_DIR / "ket_qua_suy_dien_dong_xuat_hien"

TARGET_CLASSES = ["Can_Bam", "Nut_Vo", "Re_Cay", "Vat_Can"]


# [ĐÃ CHỈNH SỬA 2]: Tự động tìm file trọng số RF-DETR tốt nhất và mới nhất (tránh lỗi đuôi -v1.pth)
def find_best_rfdetr_weight(rfdetr_dir: Path) -> Path:
    if rfdetr_dir.exists():
        for pattern in (
            "checkpoint_best_total*.pth",
            "checkpoint_best_ema*.pth",
            "checkpoint_best_regular*.pth",
            "*.pth",
        ):
            matches = sorted(rfdetr_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
            if matches:
                return matches[0]
    return rfdetr_dir / "checkpoint_best_total.pth"


MODEL_REGISTRY = {
    "YOLO11s": {"type": "yolo",   "path": RUNS_ULTRA / "YOLO11s"    / "weights" / "best.pt"},
    "YOLO26s": {"type": "yolo",   "path": RUNS_ULTRA / "YOLO26s"    / "weights" / "best.pt"},
    "YOLOv8s": {"type": "yolo",   "path": RUNS_ULTRA / "YOLOv8s_v2" / "weights" / "best.pt"},
    "RT-DETR": {"type": "rtdetr", "path": RUNS_ULTRA / "RT-DETR"    / "weights" / "best.pt"},
    "RF-DETR": {"type": "rfdetr", "path": find_best_rfdetr_weight(RUNS_RFDETR)},
}

DEFECT_META = {
    "Can_Bam": {
        "vn": "Cặn bám / Đóng cặn",
        "color": "#ea580c",
        "risk": "Trung bình (Vận hành)",
    },
    "Nut_Vo": {
        "vn": "Nứt / Vỡ ống",
        "color": "#c026d3",
        "risk": "Cao (Kết cấu)",
    },
    "Re_Cay": {
        "vn": "Rễ cây xâm nhập",
        "color": "#16a34a",
        "risk": "Trung bình - Cao",
    },
    "Vat_Can": {
        "vn": "Vật cản",
        "color": "#d97706",
        "risk": "Cao (Tắc nghẽn)",
    },
}


# [ĐÃ CHỈNH SỬA 3]: Chuẩn hóa ánh xạ class_id của RF-DETR (xử lý tự động việc bỏ nhãn nhóm id=0)
def load_coco_valid_classes():
    """Trả về danh sách tên lớp hợp lệ (đã lọc bỏ nhãn nhóm thừa của Roboflow) và bảng id gốc."""
    for split in ("test", "valid", "train"):
        ann_path = COCO_DATASET_DIR / split / "_annotations.coco.json"
        if ann_path.exists():
            with open(ann_path, "r", encoding="utf-8") as f:
                coco_meta = json.load(f)
            cats = sorted(coco_meta.get("categories", []), key=lambda c: int(c["id"]))
            raw_map = {int(c["id"]): c["name"] for c in cats}
            valid_list = [c["name"] for c in cats if c["name"] in TARGET_CLASSES]
            if valid_list:
                return valid_list, raw_map
    return TARGET_CLASSES.copy(), {i: name for i, name in enumerate(TARGET_CLASSES)}


COCO_VALID_LIST, COCO_RAW_MAP = load_coco_valid_classes()


def resolve_rfdetr_class_name(cls_id: int, model) -> str:
    """Ánh xạ an toàn class_id của RF-DETR về đúng 1 trong 4 nhãn chính thức."""
    cls_id = int(cls_id)
    # Ưu tiên 1: Lấy trực tiếp từ thuộc tính class_names trong checkpoint của RF-DETR
    class_names = getattr(model, "class_names", None)
    if isinstance(class_names, dict) and cls_id in class_names:
        name = str(class_names[cls_id])
        if name in TARGET_CLASSES:
            return name
    elif isinstance(class_names, (list, tuple)) and 0 <= cls_id < len(class_names):
        name = str(class_names[cls_id])
        if name in TARGET_CLASSES:
            return name

    # Ưu tiên 2: Nếu chỉ số theo chuẩn 0..3 sau khi RF-DETR bỏ qua nhãn nhóm id=0
    if 0 <= cls_id < len(COCO_VALID_LIST):
        return COCO_VALID_LIST[cls_id]
    # Ưu tiên 3: Nếu chỉ số theo ID gốc COCO (1..4)
    if cls_id in COCO_RAW_MAP and COCO_RAW_MAP[cls_id] in TARGET_CLASSES:
        return COCO_RAW_MAP[cls_id]
    return f"Class_{cls_id}"


def get_available_models():
    return {k: v for k, v in MODEL_REGISTRY.items() if v["path"].exists()}


def apply_clahe_rgb(img_rgb: np.ndarray) -> np.ndarray:
    """Cân bằng tương phản cục bộ CLAHE trên kênh độ sáng L (không gian LAB)."""
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    merged = cv2.merge((l_enhanced, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


# [ĐÃ CHỈNH SỬA 4]: Tự động nạp đúng biến thể RF-DETR từ file model_variant.txt (RFDETRNano / Small / Medium)
@st.cache_resource(show_spinner="Đang nạp trọng số mô hình...")
def load_model(model_name: str, model_type: str, weight_path: str, device_str: str):
    if model_type == "yolo":
        return YOLO(weight_path)
    elif model_type == "rtdetr":
        return RTDETR(weight_path)
    elif model_type == "rfdetr":
        import rfdetr

        variant_file = Path(weight_path).parent / "model_variant.txt"
        cls_name = variant_file.read_text(encoding="utf-8").strip() if variant_file.exists() else "RFDETRNano"
        if not hasattr(rfdetr, cls_name):
            cls_name = "RFDETRMedium"
        model_cls = getattr(rfdetr, cls_name)
        try:
            model = model_cls(pretrain_weights=weight_path, device=device_str)
        except TypeError:
            model = model_cls(pretrain_weights=weight_path)
        try:
            model.optimize_for_inference()
        except Exception:
            pass
        return model
    raise ValueError(f"Không hỗ trợ loại mô hình: {model_type}")


def run_inference(
    model,
    model_type: str,
    pil_img: Image.Image,
    conf_th: float,
    iou_th: float,
    use_clahe: bool,
    device_arg,
):
    """Chạy suy diễn thống nhất cho YOLO, RT-DETR và RF-DETR."""
    img_rgb = np.array(pil_img.convert("RGB"))
    img_infer = apply_clahe_rgb(img_rgb) if use_clahe else img_rgb
    detections = []

    t0 = time.perf_counter()
    if model_type in ("yolo", "rtdetr"):
        results = model.predict(
            source=img_infer,
            conf=conf_th,
            iou=iou_th,
            device=device_arg,
            verbose=False,
        )
        t1 = time.perf_counter()
        r = results[0]
        for box in r.boxes:
            cls_id = int(box.cls[0].item())
            cls_name = model.names[cls_id]
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            detections.append({
                "class": cls_name,
                "confidence": round(conf, 4),
                "bbox": (x1, y1, x2, y2),
            })
    else:
        pil_infer = Image.fromarray(img_infer)
        det = model.predict(pil_infer, threshold=conf_th)
        t1 = time.perf_counter()
        for xyxy, conf, cls_id in zip(det.xyxy, det.confidence, det.class_id):
            x1, y1, x2, y2 = [int(v) for v in xyxy]
            cls_name = resolve_rfdetr_class_name(int(cls_id), model)
            detections.append({
                "class": cls_name,
                "confidence": round(float(conf), 4),
                "bbox": (x1, y1, x2, y2),
            })

    infer_ms = (t1 - t0) * 1000.0
    detections.sort(key=lambda x: x["confidence"], reverse=True)
    for idx, d in enumerate(detections, start=1):
        d["id"] = idx

    return img_rgb, img_infer, detections, infer_ms


def render_static_png_bytes(img_rgb: np.ndarray, detections: list) -> bytes:
    """Xuất ảnh PNG kết quả có tránh đè nhãn để lưu vào báo cáo."""
    img_draw = img_rgb.copy()
    occupied_rects = []

    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        cls_name = d["class"]
        conf = d["confidence"]
        meta = DEFECT_META.get(cls_name, {"color": "#2563eb"})
        hex_c = meta["color"].lstrip("#")
        rgb_c = tuple(int(hex_c[i:i + 2], 16) for i in (0, 2, 4))

        cv2.rectangle(img_draw, (x1, y1), (x2, y2), rgb_c, 2)
        label = f"#{d['id']} {cls_name} {conf * 100:.1f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)

        ly = max(y1 - 6, th + 8)
        for _ in range(6):
            cand = (x1, ly - th - 5, x1 + tw + 8, ly + 3)
            overlap = any(
                not (cand[2] < r[0] or cand[0] > r[2] or cand[3] < r[1] or cand[1] > r[3])
                for r in occupied_rects
            )
            if not overlap:
                occupied_rects.append(cand)
                break
            ly += th + 10
            if ly > img_draw.shape[0] - 5:
                ly = max(th + 8, y1 + th + 8)
                break

        cv2.rectangle(img_draw, (x1, ly - th - 5), (x1 + tw + 8, ly + 3), rgb_c, -1)
        cv2.putText(img_draw, label, (x1 + 4, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

    buf = io.BytesIO()
    Image.fromarray(img_draw).save(buf, format="PNG")
    return buf.getvalue()


def render_interactive_bbox_viewer(img_rgb: np.ndarray, detections: list, viewer_id: str = "main", max_img_height: int = 410):
    """Trình xem Bounding Box tương tác: di chuột làm mờ các khung khác, nhấp chuột để ghim."""
    h_img, w_img = img_rgb.shape[:2]
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="JPEG", quality=92)
    b64_img = base64.b64encode(buf.getvalue()).decode("ascii")

    boxes_payload = []
    placed_label_tops = []
    areas = [max(1, (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1])) for d in detections]
    rank_by_smallness = {i: r for r, i in enumerate(np.argsort(areas)[::-1], start=10)}

    for i, d in enumerate(detections):
        x1, y1, x2, y2 = d["bbox"]
        cls_name = d["class"]
        meta = DEFECT_META.get(cls_name, {"vn": cls_name, "color": "#2563eb", "risk": "-"})

        left_pct = (x1 / w_img) * 100.0
        top_pct = (y1 / h_img) * 100.0
        width_pct = max(0.8, ((x2 - x1) / w_img) * 100.0)
        height_pct = max(0.8, ((y2 - y1) / h_img) * 100.0)

        label_pos = "outside-top" if top_pct > 9.0 else "inside-top"
        for prev_l, prev_t in placed_label_tops:
            if abs(prev_l - left_pct) < 16.0 and abs(prev_t - top_pct) < 7.0:
                label_pos = "inside-bottom"
                break
        placed_label_tops.append((left_pct, top_pct))

        boxes_payload.append({
            "id": d["id"],
            "cls": cls_name,
            "vn": meta["vn"],
            "risk": meta["risk"],
            "conf_pct": round(d["confidence"] * 100, 2),
            "color": meta["color"],
            "bbox_str": f"({x1}, {y1}, {x2}, {y2})",
            "left": round(left_pct, 3),
            "top": round(top_pct, 3),
            "width": round(width_pct, 3),
            "height": round(height_pct, 3),
            "z": int(rank_by_smallness[i]),
            "label_pos": label_pos,
        })

    html_template = """
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
      body { margin: 0; padding: 0; background: transparent; color: #1e293b; }
      .viewer-card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 10px; }
      .stage-wrap {
        width: 100%; display: flex; justify-content: center; align-items: center;
        background: #f1f5f9; border-radius: 8px; overflow: hidden; padding: 4px;
      }
      .stage { position: relative; display: inline-block; line-height: 0; max-width: 100%; border-radius: 6px; overflow: visible; }
      .stage img {
        display: block; max-width: 100%; max-height: __MAX_H__px; width: auto; height: auto;
        border-radius: 6px; user-select: none; -webkit-user-drag: none;
      }
      .bbox {
        position: absolute; border: 2.5px solid var(--c); border-radius: 3px; cursor: pointer;
        transition: opacity 0.16s ease, box-shadow 0.16s ease, background-color 0.16s ease;
      }
      .bbox-tag {
        position: absolute; left: -2px; background-color: var(--c); color: #ffffff;
        font-size: 11.5px; font-weight: 600; line-height: 1.25; padding: 2px 6px;
        border-radius: 4px; white-space: nowrap; pointer-events: auto;
        box-shadow: 0 1px 3px rgba(15,23,42,0.28); transition: opacity 0.16s ease;
      }
      .bbox-tag.outside-top { bottom: calc(100% + 2px); }
      .bbox-tag.inside-top { top: 2px; left: 2px; }
      .bbox-tag.inside-bottom { bottom: 2px; left: 2px; }

      .stage.has-focus .bbox { opacity: 0.12; }
      .stage.has-focus .bbox .bbox-tag { opacity: 0.08; }
      .stage.has-focus .bbox.is-active {
        opacity: 1 !important; z-index: 999 !important; border-width: 3px;
        box-shadow: 0 0 0 2px rgba(255,255,255,0.95), 0 4px 12px rgba(15,23,42,0.35);
        background-color: rgba(255, 255, 255, 0.06);
      }
      .stage.has-focus .bbox.is-active .bbox-tag { opacity: 1 !important; font-size: 12px; padding: 3px 8px; }

      .inspector-bar {
        margin-top: 9px; padding: 8px 11px; background: #f8fafc; border: 1px solid #e2e8f0;
        border-radius: 8px; font-size: 12.5px; color: #334155; min-height: 36px;
        display: flex; align-items: center; justify-content: space-between; gap: 10px;
      }
      .inspector-bar strong { color: #0f172a; }
      .pin-badge {
        font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #dbeafe;
        color: #1d4ed8; font-weight: 600; white-space: nowrap; display: none;
      }
      .chip-bar { margin-top: 8px; display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
      .chip {
        display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px; border-radius: 7px;
        border: 1px solid #cbd5e1; background: #ffffff; color: #1e293b; font-size: 12px;
        font-weight: 500; cursor: pointer; transition: all 0.14s ease;
      }
      .chip:hover, .chip.is-active { border-color: var(--c, #2563eb); background: #eff6ff; color: #0f172a; }
      .chip-dot { width: 9px; height: 9px; border-radius: 2px; background: var(--c); display: inline-block; }
      .chip-reset { background: #f1f5f9; color: #334155; border-color: #cbd5e1; font-weight: 600; }
      .chip-reset:hover { background: #e2e8f0; }
    </style>
    </head>
    <body>
      <div class="viewer-card">
        <div class="stage-wrap">
          <div class="stage" id="stage___VID__">
            <img src="data:image/jpeg;base64,__B64__" alt="Kết quả nhận diện" />
          </div>
        </div>
        <div class="inspector-bar" id="info___VID__">
          <span id="info_text___VID__"></span>
          <span class="pin-badge" id="pin___VID__">Đang ghim</span>
        </div>
        <div class="chip-bar" id="chips___VID__"></div>
      </div>

      <script>
        (function() {
          const boxes = __BOXES_JSON__;
          const stage = document.getElementById("stage___VID__");
          const infoText = document.getElementById("info_text___VID__");
          const pinBadge = document.getElementById("pin___VID__");
          const chipBar = document.getElementById("chips___VID__");

          let pinnedId = null;
          const boxEls = {};
          const chipEls = {};
          const defaultMsg = boxes.length > 0
            ? "Di chuột vào khung trên ảnh hoặc chọn thẻ #ID bên dưới để làm mờ các khung khác (nhấp chuột để ghim)."
            : "Không phát hiện vùng bất thường nào vượt ngưỡng độ tin cậy hiện tại.";

          infoText.textContent = defaultMsg;

          function setFocus(id) {
            Object.values(boxEls).forEach(el => el.classList.remove("is-active"));
            Object.values(chipEls).forEach(el => el.classList.remove("is-active"));

            if (id === null) {
              stage.classList.remove("has-focus");
              infoText.textContent = defaultMsg;
              pinBadge.style.display = "none";
              return;
            }

            stage.classList.add("has-focus");
            if (boxEls[id]) boxEls[id].classList.add("is-active");
            if (chipEls[id]) chipEls[id].classList.add("is-active");

            const item = boxes.find(b => b.id === id);
            if (item) {
              infoText.innerHTML =
                "<strong>#" + item.id + " · " + item.cls + "</strong> (" + item.vn + ") &nbsp;|&nbsp; " +
                "Độ tin cậy: <strong>" + item.conf_pct.toFixed(2) + "%</strong> &nbsp;|&nbsp; " +
                "Rủi ro: " + item.risk + " &nbsp;|&nbsp; Tọa độ: " + item.bbox_str;
            }
            pinBadge.style.display = (pinnedId === id) ? "inline-block" : "none";
          }

          function handleEnter(id) { if (pinnedId === null) setFocus(id); }
          function handleLeave() { if (pinnedId === null) setFocus(null); else setFocus(pinnedId); }
          function handleTogglePin(id, ev) {
            if (ev) ev.stopPropagation();
            pinnedId = (pinnedId === id) ? null : id;
            setFocus(pinnedId);
          }

          boxes.forEach(b => {
            const el = document.createElement("div");
            el.className = "bbox";
            el.style.setProperty("--c", b.color);
            el.style.left = b.left + "%";
            el.style.top = b.top + "%";
            el.style.width = b.width + "%";
            el.style.height = b.height + "%";
            el.style.zIndex = b.z;

            const tag = document.createElement("div");
            tag.className = "bbox-tag " + b.label_pos;
            tag.textContent = "#" + b.id + " " + b.cls + " " + b.conf_pct.toFixed(1) + "%";
            el.appendChild(tag);

            el.addEventListener("mouseenter", () => handleEnter(b.id));
            el.addEventListener("mouseleave", handleLeave);
            el.addEventListener("click", (ev) => handleTogglePin(b.id, ev));

            stage.appendChild(el);
            boxEls[b.id] = el;
          });

          stage.addEventListener("click", () => {
            if (pinnedId !== null) {
              pinnedId = null;
              setFocus(null);
            }
          });

          if (boxes.length > 0) {
            const resetBtn = document.createElement("button");
            resetBtn.type = "button";
            resetBtn.className = "chip chip-reset";
            resetBtn.textContent = "Hiện tất cả (" + boxes.length + ")";
            resetBtn.addEventListener("click", () => { pinnedId = null; setFocus(null); });
            chipBar.appendChild(resetBtn);

            boxes.forEach(b => {
              const chip = document.createElement("button");
              chip.type = "button";
              chip.className = "chip";
              chip.style.setProperty("--c", b.color);
              chip.innerHTML =
                '<span class="chip-dot"></span><span>#' + b.id + " " + b.cls + " (" + b.conf_pct.toFixed(1) + "%)</span>";
              chip.addEventListener("mouseenter", () => { if (pinnedId === null) setFocus(b.id); });
              chip.addEventListener("mouseleave", handleLeave);
              chip.addEventListener("click", (ev) => handleTogglePin(b.id, ev));
              chipBar.appendChild(chip);
              chipEls[b.id] = chip;
            });
          }
        })();
      </script>
    </body>
    </html>
    """

    html_final = (
        html_template
        .replace("__VID__", viewer_id)
        .replace("__B64__", b64_img)
        .replace("__MAX_H__", str(max_img_height))
        .replace("__BOXES_JSON__", json.dumps(boxes_payload, ensure_ascii=False))
    )

    chip_rows = max(1, (len(detections) + 3) // 3)
    iframe_h = max_img_height + 84 + chip_rows * 36
    components.html(html_final, height=iframe_h, scrolling=False)


def build_cooccurrence_graph(node_counts: dict, edge_counts: dict, title: str):
    """Vẽ Đồ thị đồng xuất hiện hài hòa với giao diện nền sáng."""
    G = nx.Graph()
    for cls_name, cnt in node_counts.items():
        if cnt > 0:
            G.add_node(cls_name, count=cnt)
    for (u, v), w in edge_counts.items():
        if w > 0 and u in G and v in G:
            G.add_edge(u, v, weight=w)

    if len(G.nodes) == 0:
        fig = go.Figure()
        fig.add_annotation(
            text="Không phát hiện bất thường để dựng đồ thị liên kết",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color="#64748b"),
        )
        fig.update_layout(
            paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
            xaxis=dict(visible=False), yaxis=dict(visible=False),
            height=330, margin=dict(l=20, r=20, t=30, b=20),
        )
        return fig

    n_nodes = len(G.nodes)
    if n_nodes == 1:
        pos = {list(G.nodes)[0]: (0.0, 0.0)}
    elif n_nodes == 2:
        nodes = list(G.nodes)
        pos = {nodes[0]: (-0.62, 0.0), nodes[1]: (0.62, 0.0)}
    else:
        pos = nx.circular_layout(G, scale=0.82)

    fig = go.Figure()

    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        w = data["weight"]
        fig.add_trace(
            go.Scatter(
                x=[x0, x1], y=[y0, y1],
                mode="lines",
                line=dict(width=min(2.5 + w * 1.2, 8), color="#94a3b8"),
                hoverinfo="text",
                hovertext=f"Đồng xuất hiện: {u} ↔ {v} ({w} lần)",
                showlegend=False,
            )
        )
        fig.add_annotation(
            x=(x0 + x1) / 2, y=(y0 + y1) / 2,
            text=f"<b>{w}x</b>",
            showarrow=False,
            font=dict(color="#1d4ed8", size=12),
            bgcolor="#eff6ff",
            bordercolor="#bfdbfe",
            borderwidth=1,
            borderpad=3,
        )

    node_x, node_y, node_text, node_hover, node_color, node_size = [], [], [], [], [], []
    for n, data in G.nodes(data=True):
        x, y = pos[n]
        cnt = data["count"]
        meta = DEFECT_META.get(n, {"vn": n, "color": "#2563eb", "risk": "-"})
        node_x.append(x)
        node_y.append(y)
        node_text.append(f"<b>{n}</b><br>({cnt} vùng)")
        node_hover.append(
            f"<b>{meta['vn']} ({n})</b><br>Tần suất: {cnt}<br>Mức độ rủi ro: {meta['risk']}"
        )
        node_color.append(meta["color"])
        node_size.append(min(36 + cnt * 4, 64))

    fig.add_trace(
        go.Scatter(
            x=node_x, y=node_y,
            mode="markers+text",
            text=node_text,
            textposition="bottom center",
            textfont=dict(color="#1e293b", size=12),
            hovertext=node_hover,
            hoverinfo="text",
            marker=dict(size=node_size, color=node_color, line=dict(width=3, color="#ffffff")),
            showlegend=False,
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(color="#1e293b", size=14), x=0.5, xanchor="center"),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fafc",
        xaxis=dict(visible=False, range=[-1.3, 1.3]),
        yaxis=dict(visible=False, range=[-1.3, 1.3]),
        margin=dict(l=20, r=20, t=46, b=20),
        height=340,
    )
    return fig


def render_status_banner(unique_classes: list):
    n_cls = len(unique_classes)
    if n_cls == 0:
        st.markdown(
            '<div class="status-box status-normal">'
            '<strong>Trạng thái bình thường:</strong> Không phát hiện bất thường nào vượt ngưỡng tin cậy đã thiết lập.'
            '</div>',
            unsafe_allow_html=True,
        )
    elif n_cls == 1:
        c = unique_classes[0]
        vn = DEFECT_META.get(c, {}).get("vn", c)
        st.markdown(
            f'<div class="status-box status-warning">'
            f'<strong>Phát hiện bất thường đơn lẻ:</strong> Ghi nhận lỗi <strong>{vn} ({c})</strong>. Khuyến nghị theo dõi bảo trì định kỳ.'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        joined = " + ".join(unique_classes)
        st.markdown(
            f'<div class="status-box status-danger">'
            f'<strong>Cảnh báo đa bất thường đồng thời ({n_cls} loại):</strong> Phát hiện cùng lúc <strong>{joined}</strong> trên cùng vị trí đường ống. Cần ưu tiên kiểm tra và xử lý.'
            f'</div>',
            unsafe_allow_html=True,
        )


# ============================================================
# 3. TIÊU ĐỀ & THANH CẤU HÌNH BÊN TRÁI
# ============================================================
st.markdown(
    """
    <div class="app-header">
        <div class="app-header-meta">Niên luận ngành Khoa học Máy tính · Đại học Cần Thơ</div>
        <div class="app-header-title">Hệ thống Phát hiện và Phân tích Bất thường Đường ống Nước thải</div>
        <div class="app-header-desc">Nhận diện tự động 4 nhóm khuyết tật (Cặn bám, Nứt vỡ, Rễ cây, Vật cản) và trực quan hóa quan hệ đồng xuất hiện</div>
    </div>
    """,
    unsafe_allow_html=True,
)

available_models = get_available_models()
if not available_models:
    st.error(
        "Chưa tìm thấy file trọng số (`best.pt` hoặc `checkpoint_best_total.pth`) trong `runs/detect/` hoặc `runs/rfdetr/`. "
        "Hãy kiểm tra lại vị trí đặt file `app.py` (phải nằm trong thư mục `Sewer_ML/`)."
    )
    st.stop()

with st.sidebar:
    st.markdown("### Cấu hình suy luận")

    cuda_ok = torch.cuda.is_available()
    device_options = ["CPU (An toàn khi đang train)"]
    if cuda_ok:
        device_options.append(f"GPU CUDA ({torch.cuda.get_device_name(0)})")
    selected_dev = st.selectbox("Thiết bị tính toán", device_options, index=0)
    use_gpu = selected_dev.startswith("GPU")
    device_arg = 0 if use_gpu else "cpu"
    device_str = "cuda" if use_gpu else "cpu"

    use_clahe = st.checkbox(
        "Tự động cân bằng sáng CLAHE",
        value=True,
        help="Bật khi tải ảnh gốc từ thư mục yolov8/ hoặc ảnh thực tế. Tắt nếu tải ảnh đã tiền xử lý trong yolov8_nang_cap/.",
    )

    conf_th = st.slider(
        "Ngưỡng độ tin cậy (Confidence)",
        min_value=0.05, max_value=0.90, value=0.25, step=0.05,
        help="Loại bỏ các khung dự đoán có độ tin cậy thấp hơn ngưỡng này.",
    )
    iou_th = st.slider(
        "Ngưỡng gộp khung trùng (IoU - NMS)",
        min_value=0.10, max_value=0.85, value=0.45, step=0.05,
        help="Ngưỡng càng thấp càng gộp chặt các khung chồng chéo cùng lớp (khuyến nghị 0.40 - 0.45).",
    )

    st.divider()
    st.markdown("**Chú giải 4 lớp bất thường**")
    legend_rows = "".join(
        f'<div class="legend-item">'
        f'<span class="legend-dot" style="background:{meta["color"]};"></span>'
        f'<span><strong>{code}</strong> — {meta["vn"]}</span>'
        f'</div>'
        for code, meta in DEFECT_META.items()
    )
    st.markdown(f'<div class="legend-card">{legend_rows}</div>', unsafe_allow_html=True)

    st.divider()
    st.caption(f"Mô hình khả dụng ({len(available_models)}): {', '.join(available_models.keys())}")


# ============================================================
# 4. 4 TAB CHỨC NĂNG CHÍNH
# ============================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "Nhận diện ảnh đơn & Đồ thị",
    "So sánh 2 mô hình",
    "Phân tích hàng loạt",
    "Tổng quan đánh giá mô hình",
])

with tab1:
    c_sel, c_up = st.columns([1, 2.2])
    with c_sel:
        selected_model = st.selectbox("Chọn mô hình nhận diện", list(available_models.keys()), key="t1_model")
    with c_up:
        uploaded = st.file_uploader(
            "Tải lên ảnh nội soi đường ống (.jpg, .png)",
            type=["jpg", "jpeg", "png"],
            key="t1_upload",
        )

    if uploaded is not None:
        pil_img = Image.open(uploaded)
        m_cfg = available_models[selected_model]
        model = load_model(selected_model, m_cfg["type"], str(m_cfg["path"]), device_str)
        img_orig, img_infer, detections, infer_ms = run_inference(
            model, m_cfg["type"], pil_img, conf_th, iou_th, use_clahe, device_arg
        )

        unique_classes = sorted(list({d["class"] for d in detections}))
        render_status_banner(unique_classes)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Mô hình sử dụng", selected_model)
        k2.metric("Tổng vùng bất thường", len(detections))
        k3.metric("Số loại lỗi phát hiện", len(unique_classes))
        k4.metric("Thời gian suy luận", f"{infer_ms:.1f} ms")

        st.markdown("#### Trực quan hóa kết quả nhận diện")
        col_img_l, col_img_r = st.columns([1, 1.32], gap="medium")

        with col_img_l:
            st.markdown(
                '<div class="panel-title">Ảnh đầu vào'
                + (' (đã cân bằng sáng CLAHE)' if use_clahe else ' (ảnh gốc)')
                + '</div>',
                unsafe_allow_html=True,
            )
            with st.container(border=True):
                st.image(img_infer if use_clahe else img_orig, use_container_width=True)
            if detections:
                png_bytes = render_static_png_bytes(img_orig, detections)
                st.download_button(
                    "Tải ảnh kết quả (.PNG)",
                    data=png_bytes,
                    file_name=f"ket_qua_{selected_model}_{Path(uploaded.name).stem}.png",
                    mime="image/png",
                    use_container_width=True,
                )

        with col_img_r:
            st.markdown(
                f'<div class="panel-title">Kết quả nhận diện tương tác — {selected_model}</div>',
                unsafe_allow_html=True,
            )
            render_interactive_bbox_viewer(img_orig, detections, viewer_id="single_main", max_img_height=410)

        st.divider()
        col_tbl, col_graph = st.columns([1.15, 1], gap="medium")
        with col_tbl:
            st.markdown("#### Bảng chi tiết các vùng bất thường")
            if detections:
                df_det = pd.DataFrame([
                    {
                        "ID": f"#{d['id']}",
                        "Nhãn lớp": d["class"],
                        "Tên tiếng Việt": DEFECT_META.get(d["class"], {}).get("vn", d["class"]),
                        "Độ tin cậy (%)": round(d["confidence"] * 100, 2),
                        "Mức độ rủi ro": DEFECT_META.get(d["class"], {}).get("risk", "-"),
                        "Tọa độ (x1, y1, x2, y2)": str(d["bbox"]),
                    }
                    for d in detections
                ])
                st.dataframe(df_det, use_container_width=True, hide_index=True)
            else:
                st.info("Không ghi nhận vùng bất thường nào ở ngưỡng độ tin cậy hiện tại.")

        with col_graph:
            st.markdown("#### Đồ thị liên kết bất thường trên khung hình")
            node_counts = {}
            for d in detections:
                node_counts[d["class"]] = node_counts.get(d["class"], 0) + 1
            edge_counts = {pair: 1 for pair in combinations(unique_classes, 2)}
            fig_g = build_cooccurrence_graph(node_counts, edge_counts, "Quan hệ đồng xuất hiện trong ảnh")
            with st.container(border=True):
                st.plotly_chart(fig_g, use_container_width=True)


with tab2:
    model_names = list(available_models.keys())
    if len(model_names) < 2:
        st.warning("Cần ít nhất 2 mô hình đã hoàn tất huấn luyện để sử dụng chức năng đối sánh.")
    else:
        sc1, sc2 = st.columns(2)
        with sc1:
            m_a = st.selectbox("Mô hình A (Bên trái)", model_names, index=0, key="t2_ma")
        with sc2:
            m_b = st.selectbox("Mô hình B (Bên phải)", model_names, index=min(1, len(model_names) - 1), key="t2_mb")

        up_cmp = st.file_uploader(
            "Tải ảnh kiểm thử để đối sánh trực tiếp giữa hai mô hình",
            type=["jpg", "jpeg", "png"],
            key="t2_upload",
        )

        if up_cmp is not None:
            pil_img = Image.open(up_cmp)
            cfg_a, cfg_b = available_models[m_a], available_models[m_b]
            model_a = load_model(m_a, cfg_a["type"], str(cfg_a["path"]), device_str)
            model_b = load_model(m_b, cfg_b["type"], str(cfg_b["path"]), device_str)

            orig_a, _, det_a, ms_a = run_inference(model_a, cfg_a["type"], pil_img, conf_th, iou_th, use_clahe, device_arg)
            orig_b, _, det_b, ms_b = run_inference(model_b, cfg_b["type"], pil_img, conf_th, iou_th, use_clahe, device_arg)

            ca, cb = st.columns(2, gap="medium")
            with ca:
                st.markdown(f"**{m_a}** — Phát hiện `{len(det_a)}` vùng · Thời gian: `{ms_a:.1f} ms`")
                render_interactive_bbox_viewer(orig_a, det_a, viewer_id="cmp_left", max_img_height=370)
            with cb:
                st.markdown(f"**{m_b}** — Phát hiện `{len(det_b)}` vùng · Thời gian: `{ms_b:.1f} ms`")
                render_interactive_bbox_viewer(orig_b, det_b, viewer_id="cmp_right", max_img_height=370)


with tab3:
    b_col1, b_col2 = st.columns([1, 2.2])
    with b_col1:
        batch_model = st.selectbox("Chọn mô hình quét hàng loạt", list(available_models.keys()), key="t3_model")
    with b_col2:
        uploaded_files = st.file_uploader(
            "Tải lên nhiều ảnh đường ống cùng lúc (khuyến nghị 5–30 ảnh)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="t3_upload",
        )

    if uploaded_files and st.button("Bắt đầu phân tích lô ảnh", type="primary"):
        m_cfg = available_models[batch_model]
        model = load_model(batch_model, m_cfg["type"], str(m_cfg["path"]), device_str)

        node_counts = {}
        edge_counts = {}
        log_rows = []
        total_ms = 0.0
        progress = st.progress(0)

        for idx, f in enumerate(uploaded_files):
            pil_img = Image.open(f)
            _, _, dets, infer_ms = run_inference(
                model, m_cfg["type"], pil_img, conf_th, iou_th, use_clahe, device_arg
            )
            total_ms += infer_ms

            uniq = sorted(list({d["class"] for d in dets}))
            for c in uniq:
                node_counts[c] = node_counts.get(c, 0) + 1
            for pair in combinations(uniq, 2):
                edge_counts[pair] = edge_counts.get(pair, 0) + 1

            log_rows.append({
                "Tên tệp ảnh": f.name,
                "Tổng vùng lỗi": len(dets),
                "Các loại bất thường": ", ".join(uniq) if uniq else "Bình thường",
                "Đa bất thường (>=2 loại)": "Có" if len(uniq) >= 2 else "Không",
                "Thời gian (ms)": round(infer_ms, 1),
            })
            progress.progress((idx + 1) / len(uploaded_files))

        df_batch = pd.DataFrame(log_rows)
        n_multi = int((df_batch["Đa bất thường (>=2 loại)"] == "Có").sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tổng ảnh đã quét", len(uploaded_files))
        m2.metric("Ảnh đa bất thường", f"{n_multi} ({n_multi / len(uploaded_files) * 100:.1f}%)")
        m3.metric("Tốc độ trung bình", f"{total_ms / len(uploaded_files):.1f} ms/ảnh")
        m4.metric("Cặp liên kết ghi nhận", len(edge_counts))

        g_col, t_col = st.columns([1.05, 1.15], gap="medium")
        with g_col:
            fig_all = build_cooccurrence_graph(
                node_counts, edge_counts, f"Mạng lưới đồng xuất hiện ({len(uploaded_files)} ảnh)"
            )
            with st.container(border=True):
                st.plotly_chart(fig_all, use_container_width=True)
        with t_col:
            st.markdown("#### Nhật ký kiểm tra chi tiết")
            st.dataframe(df_batch, use_container_width=True, hide_index=True)
            csv_bytes = df_batch.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button(
                "Xuất báo cáo kiểm tra (.CSV)",
                data=csv_bytes,
                file_name=f"bao_cao_kiem_tra_{batch_model}.csv",
                mime="text/csv",
            )


with tab4:
    st.markdown("#### Tổng hợp kết quả thực nghiệm trên tập kiểm thử (Test)")
    csv_cmp = COMPARE_DIR / "bang_so_sanh_5_mohinh.csv"
    csv_cls = COMPARE_DIR / "bang_ap50_chi_tiet_4_lop.csv"
    img_cmp = COMPARE_DIR / "bieu_do_so_sanh_5_mohinh.png"
    img_heat = COOCCUR_DIR / "heatmap_dong_xuat_hien.png"

    if csv_cmp.exists():
        st.markdown("**1. Bảng so sánh các chỉ số đánh giá tổng thể**")
        st.dataframe(pd.read_csv(csv_cmp), use_container_width=True, hide_index=True)

        if csv_cls.exists():
            st.markdown("**2. Chi tiết độ chính xác AP@50 theo từng lớp bất thường**")
            st.dataframe(pd.read_csv(csv_cls), use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            if img_cmp.exists():
                with st.container(border=True):
                    st.image(str(img_cmp), caption="Biểu đồ so sánh các mô hình trên tập Test", use_container_width=True)
        with c2:
            if img_heat.exists():
                with st.container(border=True):
                    st.image(str(img_heat), caption="Ma trận đồng xuất hiện 4 loại bất thường", use_container_width=True)
    else:
        st.info(
            "Chưa có dữ liệu tổng hợp tại `ket_qua_so_sanh/bang_so_sanh_5_mohinh.csv`. "
            "Sau khi chạy xong `04_test_va_so_sanh_5_models.py` và `05_suy_dien_va_dong_xuat_hien.py`, "
            "bảng số liệu và biểu đồ sẽ tự động hiển thị tại đây."
        )