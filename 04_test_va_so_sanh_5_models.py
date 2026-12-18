import gc
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from ultralytics import RTDETR, YOLO

BASE_DIR = Path(__file__).resolve().parent

# [ĐÃ CHỈNH SỬA 1]: Đồng bộ chấm tập Test trên bộ dữ liệu CLAHE (yolov8_nang_cap & coco_nang_cap)
DATA_YAML = (
    BASE_DIR / "yolov8_nang_cap" / "data.yaml"
    if (BASE_DIR / "yolov8_nang_cap" / "data.yaml").exists()
    else BASE_DIR / "yolov8" / "data.yaml"
)
COCO_TEST_DIR = (
    BASE_DIR / "coco_nang_cap" / "test"
    if (BASE_DIR / "coco_nang_cap" / "test").exists()
    else BASE_DIR / "coco" / "test"
)

TRAIN_DIR = BASE_DIR / "runs" / "detect"
TEST_DIR = BASE_DIR / "runs" / "test"
RFDETR_DIR = BASE_DIR / "runs" / "rfdetr" / "RF-DETR"

COMPARE_DIR = BASE_DIR / "ket_qua_so_sanh"
COMPARE_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CLASSES = ["Can_Bam", "Nut_Vo", "Re_Cay", "Vat_Can"]
CANONICAL_NAME_TO_ID = {name: i for i, name in enumerate(TARGET_CLASSES)}


def get_trained_imgsz(weight_path: Path, default_size: int = 640) -> int:
    """Tự động đọc imgsz từ file args.yaml của từng mô hình."""
    args_yaml = weight_path.parent.parent / "args.yaml"
    if args_yaml.exists():
        with open(args_yaml, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        imgsz = cfg.get("imgsz", default_size)
        if isinstance(imgsz, (list, tuple)):
            return int(imgsz[0])
        return int(imgsz)
    return default_size


# [ĐÃ CHỈNH SỬA 2]: Tự động tìm file checkpoint RF-DETR tốt nhất và mới nhất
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


def evaluate_ultralytics_models():
    # [ĐÃ CHỈNH SỬA 3]: Trỏ YOLOv8s sang YOLOv8s_v2 (bản CLAHE hoàn chỉnh) và giữ đúng 4 mô hình Ultralytics
    models_info = [
        {"name": "YOLOv8s", "type": "yolo",   "path": TRAIN_DIR / "YOLOv8s_v2" / "weights" / "best.pt"},
        {"name": "YOLO11s", "type": "yolo",   "path": TRAIN_DIR / "YOLO11s"    / "weights" / "best.pt"},
        {"name": "YOLO26s", "type": "yolo",   "path": TRAIN_DIR / "YOLO26s"    / "weights" / "best.pt"},
        {"name": "RT-DETR", "type": "rtdetr", "path": TRAIN_DIR / "RT-DETR"    / "weights" / "best.pt"},
    ]

    summary_rows = []
    per_class_rows = []

    for info in models_info:
        name = info["name"]
        weight_path = info["path"]
        if not weight_path.exists():
            print(f"[BỎ QUA] Chưa tìm thấy trọng số của {name}: {weight_path}")
            continue

        eval_imgsz = get_trained_imgsz(weight_path, default_size=512 if info["type"] == "rtdetr" else 640)
        print("\n" + "=" * 68)
        print(f"ĐANG ĐÁNH GIÁ TRÊN TẬP TEST: {name} | imgsz={eval_imgsz} | data={DATA_YAML.parent.name}")
        print("=" * 68)

        model = RTDETR(str(weight_path)) if info["type"] == "rtdetr" else YOLO(str(weight_path))
        metrics = model.val(
            data=str(DATA_YAML),
            split="test",
            imgsz=eval_imgsz,
            batch=4 if info["type"] == "yolo" else 2,
            workers=0,
            device=0 if torch.cuda.is_available() else "cpu",
            plots=True,
            project=str(TEST_DIR),
            name=name,
            exist_ok=True,
            augment=False,
        )

        precision = float(metrics.box.mp)
        recall = float(metrics.box.mr)
        map50 = float(metrics.box.map50)
        map50_95 = float(metrics.box.map)
        infer_ms = float(metrics.speed.get("inference", 0.0))

        save_dir = Path(metrics.save_dir)
        with open(save_dir / "test_metrics.txt", "w", encoding="utf-8") as f:
            f.write("=" * 60 + "\n")
            f.write(f"KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST - {name}\n")
            f.write("=" * 60 + "\n")
            f.write(f"Model path : {weight_path}\n")
            f.write(f"Dataset    : {DATA_YAML}\n")
            f.write(f"Image size : {eval_imgsz}\n")
            f.write(f"Precision  : {precision * 100:.2f}%\n")
            f.write(f"Recall     : {recall * 100:.2f}%\n")
            f.write(f"mAP@50     : {map50 * 100:.2f}%\n")
            f.write(f"mAP@50-95  : {map50_95 * 100:.2f}%\n")
            f.write(f"Inference  : {infer_ms:.2f} ms/ảnh\n")

        pd.DataFrame([{
            "Model": name,
            "Precision (%)": round(precision * 100, 2),
            "Recall (%)": round(recall * 100, 2),
            "mAP@50 (%)": round(map50 * 100, 2),
            "mAP@50-95 (%)": round(map50_95 * 100, 2),
            "Inference (ms/ảnh)": round(infer_ms, 2),
        }]).to_csv(save_dir / "test_metrics.csv", index=False, encoding="utf-8-sig")

        summary_rows.append({
            "Mô hình": name,
            "Precision (%)": round(precision * 100, 2),
            "Recall (%)": round(recall * 100, 2),
            "mAP@50 (%)": round(map50 * 100, 2),
            "mAP@50-95 (%)": round(map50_95 * 100, 2),
            "Inference (ms/ảnh)": round(infer_ms, 2),
        })

        cls_row = {"Mô hình": name}
        for cls_idx, ap50_val in zip(metrics.ap_class_index, metrics.box.ap50):
            cls_name = model.names[int(cls_idx)]
            cls_row[f"AP50_{cls_name} (%)"] = round(float(ap50_val) * 100, 2)
        per_class_rows.append(cls_row)

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return summary_rows, per_class_rows


# [ĐÃ CHỈNH SỬA 4]: Nạp đúng biến thể RF-DETR, đồng bộ class_id về 0..3 và tính đủ AP@50 từng lớp
def remap_detections_by_id_map(det, id_to_canonical: dict):
    """Chuyển class_id của supervision.Detections về hệ 0..3 (Can_Bam..Vat_Can)."""
    if len(det) == 0:
        return det
    keep_mask = np.array([int(c) in id_to_canonical for c in det.class_id], dtype=bool)
    det_filtered = det[keep_mask]
    if len(det_filtered) > 0:
        det_filtered.class_id = np.array(
            [id_to_canonical[int(c)] for c in det_filtered.class_id], dtype=int
        )
    return det_filtered


def evaluate_rfdetr_on_test():
    rfdetr_weight = find_best_rfdetr_weight(RFDETR_DIR)
    if not rfdetr_weight.exists():
        print(f"\n[BỎ QUA RF-DETR] Chưa tìm thấy trọng số tại: {RFDETR_DIR}")
        return None, None

    ann_path = COCO_TEST_DIR / "_annotations.coco.json"
    if not ann_path.exists():
        print(f"\n[BỎ QUA RF-DETR] Thiếu file {ann_path} để đánh giá tập Test.")
        return None, None

    import rfdetr
    import supervision as sv

    variant_file = RFDETR_DIR / "model_variant.txt"
    cls_name = variant_file.read_text(encoding="utf-8").strip() if variant_file.exists() else "RFDETRNano"
    if not hasattr(rfdetr, cls_name):
        cls_name = "RFDETRMedium"

    print("\n" + "=" * 68)
    print(f"ĐANG ĐÁNH GIÁ TRÊN TẬP TEST: RF-DETR ({cls_name}) | weight={rfdetr_weight.name}")
    print("=" * 68)

    with open(ann_path, "r", encoding="utf-8") as f:
        coco_meta = json.load(f)
    cats_sorted = sorted(coco_meta.get("categories", []), key=lambda c: int(c["id"]))
    coco_raw_id_to_name = {int(c["id"]): c["name"] for c in cats_sorted}
    valid_coco_names = [c["name"] for c in cats_sorted if c["name"] in TARGET_CLASSES]

    ds = sv.DetectionDataset.from_coco(
        images_directory_path=str(COCO_TEST_DIR),
        annotations_path=str(ann_path),
    )
    gt_id_to_canonical = {
        idx: CANONICAL_NAME_TO_ID[name]
        for idx, name in enumerate(ds.classes)
        if name in CANONICAL_NAME_TO_ID
    }

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    model_cls = getattr(rfdetr, cls_name)
    try:
        model = model_cls(pretrain_weights=str(rfdetr_weight), device=device_str)
    except TypeError:
        model = model_cls(pretrain_weights=str(rfdetr_weight))
    try:
        model.optimize_for_inference()
    except Exception:
        pass

    raw_targets, raw_preds, times_ms = [], [], []
    for img_path, _, annotations in ds:
        pil_img = Image.open(img_path).convert("RGB")
        t0 = time.perf_counter()
        det_low = model.predict(pil_img, threshold=0.01)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
        raw_targets.append(annotations)
        raw_preds.append(det_low)

    # Xác định chính xác hệ đánh số class_id mà RF-DETR xuất ra (0..3 hay 1..4)
    all_pred_ids = {int(c) for det in raw_preds for c in det.class_id}
    pred_id_to_canonical = {}

    model_names = getattr(model, "class_names", None)
    if isinstance(model_names, dict):
        for k, v in model_names.items():
            if str(v) in CANONICAL_NAME_TO_ID:
                pred_id_to_canonical[int(k)] = CANONICAL_NAME_TO_ID[str(v)]
    elif isinstance(model_names, (list, tuple)):
        for idx, v in enumerate(model_names):
            if str(v) in CANONICAL_NAME_TO_ID:
                pred_id_to_canonical[idx] = CANONICAL_NAME_TO_ID[str(v)]

    if not pred_id_to_canonical:
        if 0 in all_pred_ids and 4 not in all_pred_ids:
            pred_id_to_canonical = {
                idx: CANONICAL_NAME_TO_ID[name]
                for idx, name in enumerate(valid_coco_names)
                if name in CANONICAL_NAME_TO_ID
            }
        else:
            pred_id_to_canonical = {
                cid: CANONICAL_NAME_TO_ID[name]
                for cid, name in coco_raw_id_to_name.items()
                if name in CANONICAL_NAME_TO_ID
            }

    print(f"  -> RF-DETR pred_ids phát hiện: {sorted(all_pred_ids)} | Ánh xạ chuẩn hóa: {pred_id_to_canonical}")

    targets = [remap_detections_by_id_map(t, gt_id_to_canonical) for t in raw_targets]
    preds_map = [remap_detections_by_id_map(p, pred_id_to_canonical) for p in raw_preds]
    preds_pr = [p[p.confidence >= 0.25] for p in preds_map]

    cls_row = {"Mô hình": "RF-DETR"}
    try:
        from supervision.metrics import MeanAveragePrecision, Precision, Recall

        map_res = MeanAveragePrecision().update(preds_map, targets).compute()
        p_res = Precision().update(preds_pr, targets).compute()
        r_res = Recall().update(preds_pr, targets).compute()

        map50 = float(map_res.map50) * 100.0
        map50_95 = float(map_res.map50_95) * 100.0
        prec = float(p_res.precision_at_50) * 100.0
        rec = float(r_res.recall_at_50) * 100.0

        # Trích xuất AP@50 từng lớp cho bảng 4 lớp
        if hasattr(map_res, "ap_per_class") and hasattr(map_res, "matched_classes"):
            ap_matrix = np.asarray(map_res.ap_per_class)
            for row_i, cid in enumerate(map_res.matched_classes):
                cid = int(cid)
                if 0 <= cid < len(TARGET_CLASSES):
                    ap50_cls = float(ap_matrix[row_i, 0]) if ap_matrix.ndim == 2 else float(ap_matrix[row_i])
                    cls_row[f"AP50_{TARGET_CLASSES[cid]} (%)"] = round(ap50_cls * 100.0, 2)
    except Exception:
        map_res = sv.MeanAveragePrecision.from_detections(predictions=preds_map, targets=targets)
        map50 = float(map_res.map50) * 100.0
        map50_95 = float(map_res.map50_95) * 100.0
        prec, rec = np.nan, np.nan

    infer_ms = float(np.mean(times_ms)) if times_ms else 0.0

    # Lưu kết quả chi tiết của RF-DETR vào runs/test/RF-DETR/ đồng bộ với 4 mô hình kia
    rf_test_dir = TEST_DIR / "RF-DETR"
    rf_test_dir.mkdir(parents=True, exist_ok=True)
    with open(rf_test_dir / "test_metrics.txt", "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST - RF-DETR ({cls_name})\n")
        f.write("=" * 60 + "\n")
        f.write(f"Model path : {rfdetr_weight}\n")
        f.write(f"Dataset    : {COCO_TEST_DIR}\n")
        f.write(f"Precision  : {prec:.2f}%\n" if not np.isnan(prec) else "Precision  : N/A\n")
        f.write(f"Recall     : {rec:.2f}%\n" if not np.isnan(rec) else "Recall     : N/A\n")
        f.write(f"mAP@50     : {map50:.2f}%\n")
        f.write(f"mAP@50-95  : {map50_95:.2f}%\n")
        f.write(f"Inference  : {infer_ms:.2f} ms/ảnh\n")

    summary_row = {
        "Mô hình": "RF-DETR",
        "Precision (%)": round(prec, 2) if not np.isnan(prec) else np.nan,
        "Recall (%)": round(rec, 2) if not np.isnan(rec) else np.nan,
        "mAP@50 (%)": round(map50, 2),
        "mAP@50-95 (%)": round(map50_95, 2),
        "Inference (ms/ảnh)": round(infer_ms, 2),
    }
    pd.DataFrame([summary_row]).to_csv(rf_test_dir / "test_metrics.csv", index=False, encoding="utf-8-sig")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary_row, (cls_row if len(cls_row) > 1 else None)


def plot_comparison(df_summary: pd.DataFrame):
    cols = ["Precision (%)", "Recall (%)", "mAP@50 (%)", "mAP@50-95 (%)"]
    plot_df = df_summary.set_index("Mô hình")[cols]
    max_val = float(np.nanmax(plot_df.values)) if plot_df.size > 0 else 60.0

    # [ĐÃ CHỈNH SỬA 5]: Tự căn trục Y thoáng đẹp, dễ đọc số liệu cho báo cáo Word
    colors = ["#2563eb", "#0891b2", "#16a34a", "#d97706"]
    ax = plot_df.plot(kind="bar", figsize=(11.5, 6), width=0.72, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax.set_title("So sánh hiệu quả nhận diện của 5 mô hình trên tập Test", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Giá trị (%)", fontsize=11)
    ax.set_xlabel("Mô hình", fontsize=11)
    ax.set_ylim(0, min(105, max(60, max_val + 14)))
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.tick_params(axis="x", rotation=0)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1")

    for container in ax.containers:
        labels = [f"{v:.1f}" if not np.isnan(v) else "" for v in container.datavalues]
        ax.bar_label(container, labels=labels, fontsize=8.5, padding=3)

    plt.tight_layout()
    plt.savefig(COMPARE_DIR / "bieu_do_so_sanh_5_mohinh.png", dpi=220)
    plt.close()


def main():
    summary_rows, per_class_rows = evaluate_ultralytics_models()
    rf_row, rf_cls_row = evaluate_rfdetr_on_test()
    if rf_row is not None:
        summary_rows.append(rf_row)
    if rf_cls_row is not None:
        per_class_rows.append(rf_cls_row)

    if not summary_rows:
        print("Chưa tìm thấy mô hình nào trong runs/detect/ hoặc runs/rfdetr/ để đánh giá.")
        return

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(COMPARE_DIR / "bang_so_sanh_5_mohinh.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 78)
    print("BẢNG TỔNG HỢP SO SÁNH 5 MÔ HÌNH TRÊN TẬP TEST (CHƯƠNG 3.2)")
    print("=" * 78)
    print(df_summary.to_string(index=False))

    if per_class_rows:
        df_cls = pd.DataFrame(per_class_rows)
        # Sắp xếp thứ tự cột 4 lớp gọn gàng
        ordered_cols = ["Mô hình"] + [f"AP50_{c} (%)" for c in TARGET_CLASSES if f"AP50_{c} (%)" in df_cls.columns]
        df_cls = df_cls[ordered_cols]
        df_cls.to_csv(COMPARE_DIR / "bang_ap50_chi_tiet_4_lop.csv", index=False, encoding="utf-8-sig")
        print("\n=== BẢNG AP@50 CHI TIẾT THEO 4 LỚP (Can_Bam, Nut_Vo, Re_Cay, Vat_Can) ===")
        print(df_cls.to_string(index=False))

    plot_comparison(df_summary)
    print("\n" + "-" * 72)
    print("VỊ TRÍ LƯU TOÀN BỘ KẾT QUẢ ĐÁNH GIÁ:")
    print(f"  1. Chi tiết từng mô hình : {TEST_DIR}\\<Ten_Mo_Hinh>\\")
    print(f"  2. Bảng so sánh tổng hợp : {COMPARE_DIR / 'bang_so_sanh_5_mohinh.csv'}")
    print(f"  3. Bảng AP@50 theo 4 lớp : {COMPARE_DIR / 'bang_ap50_chi_tiet_4_lop.csv'}")
    print(f"  4. Biểu đồ cột so sánh   : {COMPARE_DIR / 'bieu_do_so_sanh_5_mohinh.png'}")
    print("-" * 72)


if __name__ == "__main__":
    main()