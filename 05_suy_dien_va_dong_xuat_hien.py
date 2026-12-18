import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from ultralytics import RTDETR, YOLO

BASE_DIR = Path(__file__).resolve().parent
RUNS_ULTRA = BASE_DIR / "runs" / "detect"
RUNS_RFDETR = BASE_DIR / "runs" / "rfdetr" / "RF-DETR"
COMPARE_CSV = BASE_DIR / "ket_qua_so_sanh" / "bang_so_sanh_5_mohinh.csv"

# [ĐÃ CHỈNH SỬA 1]: Đồng bộ ảnh suy diễn sang tập Test CLAHE (yolov8_nang_cap & coco_nang_cap)
SOURCE_IMAGES = (
    BASE_DIR / "yolov8_nang_cap" / "test" / "images"
    if (BASE_DIR / "yolov8_nang_cap" / "test" / "images").exists()
    else BASE_DIR / "yolov8" / "test" / "images"
)
COCO_TEST_ANN = (
    BASE_DIR / "coco_nang_cap" / "test" / "_annotations.coco.json"
    if (BASE_DIR / "coco_nang_cap" / "test" / "_annotations.coco.json").exists()
    else BASE_DIR / "coco" / "test" / "_annotations.coco.json"
)

OUT_DIR = BASE_DIR / "ket_qua_suy_dien_dong_xuat_hien"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CLASSES = ["Can_Bam", "Nut_Vo", "Re_Cay", "Vat_Can"]
NODE_COLORS = {
    "Can_Bam": "#ea580c",
    "Nut_Vo": "#c026d3",
    "Re_Cay": "#16a34a",
    "Vat_Can": "#d97706",
}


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
    "YOLOv8s": {"type": "yolo",   "path": RUNS_ULTRA / "YOLOv8s_v2" / "weights" / "best.pt"},
    "YOLO11s": {"type": "yolo",   "path": RUNS_ULTRA / "YOLO11s"    / "weights" / "best.pt"},
    "YOLO26s": {"type": "yolo",   "path": RUNS_ULTRA / "YOLO26s"    / "weights" / "best.pt"},
    "RT-DETR": {"type": "rtdetr", "path": RUNS_ULTRA / "RT-DETR"    / "weights" / "best.pt"},
    "RF-DETR": {"type": "rfdetr", "path": find_best_rfdetr_weight(RUNS_RFDETR)},
}


# [ĐÃ CHỈNH SỬA 2]: Tự động chọn mô hình có mAP@50 cao nhất từ File 04 (hoặc chọn tay qua --model)
def select_best_model(requested_name: str | None):
    if requested_name:
        if requested_name not in MODEL_REGISTRY:
            raise ValueError(f"Tên mô hình không hợp lệ: {requested_name}. Chọn trong {list(MODEL_REGISTRY.keys())}")
        return requested_name, MODEL_REGISTRY[requested_name]

    if COMPARE_CSV.exists():
        df_cmp = pd.read_csv(COMPARE_CSV)
        if "Mô hình" in df_cmp.columns and "mAP@50 (%)" in df_cmp.columns and not df_cmp.empty:
            best_name = str(df_cmp.loc[df_cmp["mAP@50 (%)"].idxmax(), "Mô hình"]).strip()
            if best_name in MODEL_REGISTRY and MODEL_REGISTRY[best_name]["path"].exists():
                return best_name, MODEL_REGISTRY[best_name]

    # Dự phòng nếu chưa chạy File 04
    for fallback in ("YOLO11s", "YOLO26s", "YOLOv8s", "RT-DETR", "RF-DETR"):
        if MODEL_REGISTRY[fallback]["path"].exists():
            return fallback, MODEL_REGISTRY[fallback]
    raise FileNotFoundError("Không tìm thấy bất kỳ file trọng số nào trong runs/detect/ hoặc runs/rfdetr/!")


# [ĐÃ CHỈNH SỬA 3]: Vẽ thêm Đồ thị mạng lưới đồng xuất hiện tĩnh cho Chương 3.3
def save_cooccurrence_graph_png(co_matrix: pd.DataFrame, pair_counts: dict, model_name: str):
    G = nx.Graph()
    for cls_name in TARGET_CLASSES:
        cnt = int(co_matrix.loc[cls_name, cls_name])
        if cnt > 0:
            G.add_node(cls_name, count=cnt)
    for pair_key, weight in pair_counts.items():
        c1, c2 = [x.strip() for x in pair_key.split("+")]
        if weight > 0 and c1 in G and c2 in G:
            G.add_edge(c1, c2, weight=weight)

    if len(G.nodes) == 0:
        return

    plt.figure(figsize=(8, 6.2))
    pos = nx.circular_layout(G, scale=1.0)
    node_sizes = [1400 + G.nodes[n]["count"] * 22 for n in G.nodes]
    node_colors = [NODE_COLORS.get(n, "#2563eb") for n in G.nodes]
    edge_widths = [1.5 + G.edges[e]["weight"] * 0.25 for e in G.edges]

    nx.draw_networkx_edges(G, pos, width=edge_widths, edge_color="#64748b", alpha=0.8)
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors, edgecolors="#ffffff", linewidths=2.5)

    node_labels = {n: f"{n}\n({G.nodes[n]['count']} ảnh)" for n in G.nodes}
    nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=10, font_weight="bold", font_color="#ffffff")

    edge_labels = {(u, v): f"{d['weight']} ảnh" for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(
        G, pos, edge_labels=edge_labels, font_size=9.5, font_color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#93c5fd"),
    )

    plt.title(f"Đồ thị đồng xuất hiện giữa 4 loại bất thường ({model_name} - Tập Test)", fontsize=12, fontweight="bold", pad=14)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "do_thi_dong_xuat_hien.png", dpi=220)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Suy diễn tập Test và phân tích bất thường đồng xuất hiện")
    parser.add_argument("--model", type=str, default=None, choices=list(MODEL_REGISTRY.keys()),
                        help="Chọn tên mô hình (bỏ trống để tự chọn mô hình mAP@50 cao nhất từ File 04)")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--cpu", action="store_true", help="Ép chạy trên CPU nếu cần")
    args = parser.parse_args()

    model_name, m_cfg = select_best_model(args.model)
    model_type = m_cfg["type"]
    weight_path = m_cfg["path"]
    if not weight_path.exists():
        raise FileNotFoundError(f"Không tìm thấy trọng số mô hình tại: {weight_path}")

    device_arg = "cpu" if (args.cpu or not torch.cuda.is_available()) else 0
    device_str = "cpu" if device_arg == "cpu" else "cuda"

    print("=" * 70)
    print(f"SUY DIỄN & PHÂN TÍCH ĐỒNG XUẤT HIỆN: {model_name} ({model_type})")
    print(f"  - Trọng số : {weight_path}")
    print(f"  - Tập ảnh  : {SOURCE_IMAGES}")
    print("=" * 70)

    log_rows = []
    pair_counts = {}
    co_matrix = pd.DataFrame(0, index=TARGET_CLASSES, columns=TARGET_CLASSES, dtype=int)

    if model_type in ("yolo", "rtdetr"):
        model = RTDETR(str(weight_path)) if model_type == "rtdetr" else YOLO(str(weight_path))
        results = model.predict(
            source=str(SOURCE_IMAGES),
            conf=args.conf,
            iou=args.iou,
            device=device_arg,
            save=True,
            project=str(OUT_DIR),
            name="anh_du_doan",
            exist_ok=True,
        )
        for r in results:
            img_name = Path(r.path).name
            detected, details = [], []
            for box in r.boxes:
                cls_name = model.names[int(box.cls[0].item())]
                conf = round(float(box.conf[0].item()), 2)
                detected.append(cls_name)
                details.append(f"{cls_name} ({conf})")

            unique_defects = sorted([c for c in set(detected) if c in TARGET_CLASSES])
            is_multi = len(unique_defects) >= 2

            for c in unique_defects:
                co_matrix.loc[c, c] += 1
            for c1, c2 in combinations(unique_defects, 2):
                co_matrix.loc[c1, c2] += 1
                co_matrix.loc[c2, c1] += 1
                pair_key = f"{c1} + {c2}"
                pair_counts[pair_key] = pair_counts.get(pair_key, 0) + 1

            log_rows.append({
                "Ten_Anh": img_name,
                "So_Vung_Loi": len(detected),
                "So_Loai_Loi_Khac_Nhau": len(unique_defects),
                "Chi_Tiet_Du_Doan": ", ".join(details) if details else "Binh_Thuong",
                "Bat_Thuong_Dong_Thoi": " + ".join(unique_defects) if is_multi else "Đơn lẻ / Không có",
                "Canh_Bao": "CÓ (Đa bất thường)" if is_multi else "Không",
            })

    # [ĐÃ CHỈNH SỬA 4]: Đồng bộ nạp biến thể RF-DETR từ model_variant.txt & ánh xạ nhãn chuẩn
    elif model_type == "rfdetr":
        import rfdetr
        import supervision as sv

        variant_file = weight_path.parent / "model_variant.txt"
        cls_variant = variant_file.read_text(encoding="utf-8").strip() if variant_file.exists() else "RFDETRNano"
        if not hasattr(rfdetr, cls_variant):
            cls_variant = "RFDETRMedium"
        model_cls = getattr(rfdetr, cls_variant)
        try:
            model = model_cls(pretrain_weights=str(weight_path), device=device_str)
        except TypeError:
            model = model_cls(pretrain_weights=str(weight_path))

        coco_raw_map = {}
        valid_coco_names = TARGET_CLASSES.copy()
        if COCO_TEST_ANN.exists():
            with open(COCO_TEST_ANN, "r", encoding="utf-8") as f:
                coco_meta = json.load(f)
            cats = sorted(coco_meta.get("categories", []), key=lambda c: int(c["id"]))
            coco_raw_map = {int(c["id"]): c["name"] for c in cats}
            valid_list = [c["name"] for c in cats if c["name"] in TARGET_CLASSES]
            if valid_list:
                valid_coco_names = valid_list

        def resolve_name(cid: int) -> str:
            cid = int(cid)
            m_names = getattr(model, "class_names", None)
            if isinstance(m_names, dict) and cid in m_names and str(m_names[cid]) in TARGET_CLASSES:
                return str(m_names[cid])
            if isinstance(m_names, (list, tuple)) and 0 <= cid < len(m_names) and str(m_names[cid]) in TARGET_CLASSES:
                return str(m_names[cid])
            if 0 <= cid < len(valid_coco_names):
                return valid_coco_names[cid]
            return coco_raw_map.get(cid, f"Class_{cid}")

        save_img_dir = OUT_DIR / "anh_du_doan"
        save_img_dir.mkdir(parents=True, exist_ok=True)
        box_annotator = sv.BoxAnnotator()
        label_annotator = sv.LabelAnnotator()

        img_paths = [p for p in SOURCE_IMAGES.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        for img_path in img_paths:
            pil_img = Image.open(img_path).convert("RGB")
            det = model.predict(pil_img, threshold=args.conf)

            detected, details, labels = [], [], []
            for cls_id, conf in zip(det.class_id, det.confidence):
                cls_name = resolve_name(int(cls_id))
                detected.append(cls_name)
                details.append(f"{cls_name} ({conf:.2f})")
                labels.append(f"{cls_name} {conf:.2f}")

            annotated = box_annotator.annotate(scene=pil_img.copy(), detections=det)
            annotated = label_annotator.annotate(scene=annotated, detections=det, labels=labels)
            annotated.save(save_img_dir / img_path.name)

            unique_defects = sorted([c for c in set(detected) if c in TARGET_CLASSES])
            is_multi = len(unique_defects) >= 2

            for c in unique_defects:
                co_matrix.loc[c, c] += 1
            for c1, c2 in combinations(unique_defects, 2):
                co_matrix.loc[c1, c2] += 1
                co_matrix.loc[c2, c1] += 1
                pair_key = f"{c1} + {c2}"
                pair_counts[pair_key] = pair_counts.get(pair_key, 0) + 1

            log_rows.append({
                "Ten_Anh": img_path.name,
                "So_Vung_Loi": len(detected),
                "So_Loai_Loi_Khac_Nhau": len(unique_defects),
                "Chi_Tiet_Du_Doan": ", ".join(details) if details else "Binh_Thuong",
                "Bat_Thuong_Dong_Thoi": " + ".join(unique_defects) if is_multi else "Đơn lẻ / Không có",
                "Canh_Bao": "CÓ (Đa bất thường)" if is_multi else "Không",
            })

    df_log = pd.DataFrame(log_rows)
    df_log.to_csv(OUT_DIR / "lich_su_suy_dien_chi_tiet.csv", index=False, encoding="utf-8-sig")

    total_imgs = len(df_log)
    multi_imgs = int((df_log["So_Loai_Loi_Khac_Nhau"] >= 2).sum())

    if pair_counts:
        df_pairs = pd.DataFrame(
            [
                {
                    "Cặp bất thường đồng thời": k,
                    "Số ảnh phát hiện": v,
                    "Tỷ lệ trên tập Test (%)": round(v / max(total_imgs, 1) * 100, 2),
                }
                for k, v in pair_counts.items()
            ]
        ).sort_values(by="Số ảnh phát hiện", ascending=False)
    else:
        df_pairs = pd.DataFrame(columns=["Cặp bất thường đồng thời", "Số ảnh phát hiện", "Tỷ lệ trên tập Test (%)"])

    df_pairs.to_csv(OUT_DIR / "thong_ke_cap_loi_dong_thoi.csv", index=False, encoding="utf-8-sig")
    co_matrix.to_csv(OUT_DIR / "ma_tran_dong_xuat_hien.csv", encoding="utf-8-sig")

    plt.figure(figsize=(7.2, 6))
    sns.heatmap(co_matrix, annot=True, fmt="d", cmap="YlOrRd", linewidths=0.6)
    plt.title(f"Ma trận đồng xuất hiện 4 loại bất thường ({model_name} - Tập Test)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "heatmap_dong_xuat_hien.png", dpi=220)
    plt.close()

    save_cooccurrence_graph_png(co_matrix, pair_counts, model_name)

    print("\n" + "=" * 70)
    print(f"Mô hình sử dụng                  : {model_name}")
    print(f"Tổng số ảnh suy diễn             : {total_imgs}")
    print(f"Số ảnh có >= 2 loại lỗi cùng lúc : {multi_imgs} ({multi_imgs / max(total_imgs, 1) * 100:.2f}%)")
    print("\n--- TOP CẶP BẤT THƯỜNG ĐỒNG THỜI XẢY RA ---")
    print(df_pairs.to_string(index=False) if not df_pairs.empty else "Chưa phát hiện cặp lỗi đồng thời.")
    print("-" * 70)
    print(f"  1. Ảnh dự đoán           : {OUT_DIR / 'anh_du_doan'}")
    print(f"  2. Heatmap đồng xuất hiện: {OUT_DIR / 'heatmap_dong_xuat_hien.png'}")
    print(f"  3. Đồ thị đồng xuất hiện : {OUT_DIR / 'do_thi_dong_xuat_hien.png'}")
    print(f"  4. Thống kê cặp lỗi CSV  : {OUT_DIR / 'thong_ke_cap_loi_dong_thoi.csv'}")
    print("=" * 70)


if __name__ == "__main__":
    main()