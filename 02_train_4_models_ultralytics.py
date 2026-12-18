import argparse
import gc
from pathlib import Path
import pandas as pd
import torch
import yaml
from ultralytics import RTDETR, YOLO

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "yolov8"
DATA_YAML = DATASET_DIR / "data.yaml"
PROJECT_DIR = BASE_DIR / "runs" / "detect"
SUMMARY_DIR = BASE_DIR / "ket_qua_train"
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# [ĐÃ CHỈNH SỬA 1]: Tăng epochs lên 200 (YOLO) và 150 (RT-DETR)
# Giữ batch=4 (bản s) để GPU_mem nằm gọn trong VRAM vật lý -> chạy nhanh
# ============================================================
MODEL_PRESETS = {
    "yolov8s": {"name": "YOLOv8s", "type": "yolo",   "weights": "yolov8s.pt",  "batch": 4, "imgsz": 640, "epochs": 200},
    "yolo11s": {"name": "YOLO11s", "type": "yolo",   "weights": "yolo11s.pt",  "batch": 4, "imgsz": 640, "epochs": 200},
    "yolo26s": {"name": "YOLO26s", "type": "yolo",   "weights": "yolo26s.pt",  "batch": 4, "imgsz": 640, "epochs": 200},
    "rtdetr":  {"name": "RT-DETR", "type": "rtdetr", "weights": "rtdetr-l.pt", "batch": 2, "imgsz": 512, "epochs": 150},
    # Dự phòng nếu máy đủ VRAM (>= 8GB) và em muốn chạy bản Medium:
    "yolov8m": {"name": "YOLOv8m", "type": "yolo",   "weights": "yolov8m.pt",  "batch": 4, "imgsz": 512, "epochs": 200},
    "yolo11m": {"name": "YOLO11m", "type": "yolo",   "weights": "yolo11m.pt",  "batch": 4, "imgsz": 512, "epochs": 200},
    "yolo26m": {"name": "YOLO26m", "type": "yolo",   "weights": "yolo26m.pt",  "batch": 4, "imgsz": 512, "epochs": 200},
}


def ensure_clean_data_yaml(yaml_path: Path) -> Path:
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["path"] = str(DATASET_DIR.resolve())
    cfg["train"] = "train/images"
    cfg["val"] = "valid/images"
    if (DATASET_DIR / "test" / "images").exists():
        cfg["test"] = "test/images"

    fixed_yaml = DATASET_DIR / "data_fixed.yaml"
    with open(fixed_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return fixed_yaml


def save_validation_summary(model_name: str, save_dir: Path):
    results_csv = save_dir / "results.csv"
    if not results_csv.exists():
        return
    df = pd.read_csv(results_csv)
    df.columns = df.columns.str.strip()
    if "metrics/mAP50-95(B)" not in df.columns:
        return

    best_row = df.loc[df["metrics/mAP50-95(B)"].idxmax()]
    summary = pd.DataFrame([{
        "Model": model_name,
        "Best_Epoch": int(best_row["epoch"]),
        "Total_Epochs_Run": int(df["epoch"].max()),
        "Val_Precision (%)": round(float(best_row["metrics/precision(B)"]) * 100, 2),
        "Val_Recall (%)": round(float(best_row["metrics/recall(B)"]) * 100, 2),
        "Val_mAP50 (%)": round(float(best_row["metrics/mAP50(B)"]) * 100, 2),
        "Val_mAP50-95 (%)": round(float(best_row["metrics/mAP50-95(B)"]) * 100, 2),
    }])
    out_csv = SUMMARY_DIR / f"result_{model_name}.csv"
    summary.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 70)
    print(f"KẾT QUẢ TỐT NHẤT TRÊN TẬP VALIDATION ({model_name})")
    print("=" * 70)
    print(summary.to_string(index=False))

    # [ĐÃ CHỈNH SỬA 5]: In rõ toàn bộ vị trí lưu file kết quả
    print("\n" + "-" * 70)
    print("VỊ TRÍ LƯU TOÀN BỘ KẾT QUẢ CỦA MÔ HÌNH NÀY:")
    print(f"  1. Thư mục riêng mô hình : {save_dir}")
    print(f"  2. Trọng số tốt nhất     : {save_dir / 'weights' / 'best.pt'}")
    print(f"  3. Trọng số epoch cuối   : {save_dir / 'weights' / 'last.pt'}")
    print(f"  4. Biểu đồ huấn luyện    : {save_dir / 'results.png'}")
    print(f"  5. File CSV tóm tắt      : {out_csv}")
    print("-" * 70)


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện RIÊNG từng mô hình (150-200 epochs, tối ưu VRAM)")
    parser.add_argument("--model", type=str, required=True, choices=list(MODEL_PRESETS.keys()))
    parser.add_argument("--epochs", type=int, default=None, help="Tùy chỉnh số epoch (VD: 150 hoặc 200)")
    parser.add_argument("--batch", type=int, default=None, help="Tùy chỉnh batch size nếu cần")
    parser.add_argument("--imgsz", type=int, default=None, help="Tùy chỉnh kích thước ảnh")
    parser.add_argument("--patience", type=int, default=25, help="Số epoch chờ dừng sớm (mặc định 25)")
    parser.add_argument("--no-cache", action="store_true", help="Tắt cache RAM nếu máy ít RAM (<8GB)")
    # [ĐÃ CHỈNH SỬA 4]: Thêm chế độ --resume để chạy tiếp nếu bị ngắt giữa chừng
    parser.add_argument("--resume", action="store_true", help="Tiếp tục huấn luyện từ file last.pt")
    args = parser.parse_args()

    cfg = MODEL_PRESETS[args.model].copy()
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch is not None:
        cfg["batch"] = args.batch
    if args.imgsz is not None:
        cfg["imgsz"] = args.imgsz

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"GPU phát hiện: {gpu_name} | VRAM vật lý: {vram_gb:.2f} GB")
        print(">>> LƯU Ý: Cột GPU_mem khi chạy phải NHỎ HƠN VRAM vật lý để đạt tốc độ tối đa!")
    else:
        print("CẢNH BÁO: Không tìm thấy GPU CUDA, đang chạy bằng CPU!")

    # Chế độ chạy tiếp (--resume) nếu trước đó bị ngắt giữa chừng
    if args.resume:
        last_pt = PROJECT_DIR / cfg["name"] / "weights" / "last.pt"
        if not last_pt.exists():
            raise FileNotFoundError(f"Không tìm thấy {last_pt} để chạy tiếp!")
        print("=" * 70)
        print(f"TIẾP TỤC HUẤN LUYỆN (RESUME): {cfg['name']} từ {last_pt}")
        print("=" * 70)
        model = RTDETR(str(last_pt)) if cfg["type"] == "rtdetr" else YOLO(str(last_pt))
        results = model.train(resume=True)
        save_validation_summary(cfg["name"], Path(results.save_dir))
        return

    fixed_yaml = ensure_clean_data_yaml(DATA_YAML)

    print("=" * 70)
    print(
        f"HUẤN LUYỆN MÔ HÌNH: {cfg['name']} | epochs={cfg['epochs']} | "
        f"patience={args.patience} | batch={cfg['batch']} | imgsz={cfg['imgsz']}"
    )
    print(f"Thư mục lưu riêng : {PROJECT_DIR / cfg['name']}")
    print("=" * 70)

    model = RTDETR(cfg["weights"]) if cfg["type"] == "rtdetr" else YOLO(cfg["weights"])

    # [ĐÃ CHỈNH SỬA 2 & 3]: patience=25, close_mosaic=15 giúp học sâu và hội tụ chính xác
    results = model.train(
        data=str(fixed_yaml),
        epochs=cfg["epochs"],
        patience=args.patience,
        close_mosaic=15,
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        cls=0.5,
        max_det=500,
        cache=False if args.no_cache else "ram",
        workers=2,                  # Nếu Windows báo lỗi multiprocessing, đổi số 2 thành 0
        device=0 if torch.cuda.is_available() else "cpu",
        amp=True,
        seed=42,
        plots=True,
        save=True,
        project=str(PROJECT_DIR),
        name=cfg["name"],
        exist_ok=True,
    )

    save_validation_summary(cfg["name"], Path(results.save_dir))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()