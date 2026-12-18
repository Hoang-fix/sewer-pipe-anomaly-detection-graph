import argparse
import gc
from pathlib import Path
import pandas as pd
import torch
from ultralytics import RTDETR, YOLO

BASE_DIR = Path(__file__).resolve().parent
DATA_YAML_UPGRADED = BASE_DIR / "yolov8_nang_cap" / "data.yaml"
DATA_YAML_ORIGINAL = BASE_DIR / "yolov8" / "data_fixed.yaml"
PROJECT_DIR = BASE_DIR / "runs" / "detect"
SUMMARY_DIR = BASE_DIR / "ket_qua_train"
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PRESETS = {
    "yolov8s": {"name": "YOLOv8s_v2", "type": "yolo",   "weights": "yolov8s.pt",  "batch": 8, "imgsz": 640, "epochs": 150},
    "yolo11s": {"name": "YOLO11s",    "type": "yolo",   "weights": "yolo11s.pt",  "batch": 8, "imgsz": 640, "epochs": 150},
    "yolo26s": {"name": "YOLO26s",    "type": "yolo",   "weights": "yolo26s.pt",  "batch": 8, "imgsz": 640, "epochs": 150},
    "rtdetr":  {"name": "RT-DETR",    "type": "rtdetr", "weights": "rtdetr-l.pt", "batch": 4, "imgsz": 512, "epochs": 120},
}


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện tối ưu mAP trên dữ liệu CLAHE + Cân bằng lớp")
    parser.add_argument("--model", type=str, required=True, choices=list(MODEL_PRESETS.keys()))
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--use-original", action="store_true", help="Dùng tập gốc thay vì tập CLAHE nâng cấp")
    args = parser.parse_args()

    cfg = MODEL_PRESETS[args.model].copy()
    if args.batch is not None:
        cfg["batch"] = args.batch
    if args.epochs is not None:
        cfg["epochs"] = args.epochs

    data_yaml = DATA_YAML_ORIGINAL if args.use_original else DATA_YAML_UPGRADED
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {data_yaml}. Hãy chạy 'python tien_xu_ly_nang_cap_data.py' trước!"
        )

    print("=" * 70)
    print(f"TRAIN TỐI ƯU: {cfg['name']} | data={data_yaml.parent.name} | batch={cfg['batch']} | epochs={cfg['epochs']}")
    print("=" * 70)

    model = RTDETR(cfg["weights"]) if cfg["type"] == "rtdetr" else YOLO(cfg["weights"])

    # Cấu hình tối ưu riêng cho ảnh đường ống cống Sewer-ML
    train_kwargs = dict(
        data=str(data_yaml),
        epochs=cfg["epochs"],
        patience=25,
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        optimizer="SGD" if cfg["type"] == "yolo" else "AdamW",
        lr0=0.01 if cfg["type"] == "yolo" else 0.0002,
        lrf=0.01,
        cos_lr=True,            # Giảm tốc độ học dạng Cosine mượt mà
        cls=1.0,                # Tăng trọng số học phân loại để kéo cls_loss xuống nhanh hơn
        mosaic=0.5,             # Giảm cắt ghép quá mạnh làm vỡ cấu trúc ống tròn
        close_mosaic=20,        # Tắt mosaic 20 epoch cuối để tinh chỉnh Bounding Box chuẩn xác
        mixup=0.1,              # Giúp chống quá khớp trên tập dữ liệu vừa phải
        hsv_v=0.4,              # Tăng khả năng thích nghi độ sáng trong cống tối
        fliplr=0.5,
        max_det=300,
        cache="ram",
        workers=2,
        device=0 if torch.cuda.is_available() else "cpu",
        amp=True,
        seed=42,
        plots=True,
        save=True,
        project=str(PROJECT_DIR),
        name=cfg["name"],
        exist_ok=True,
    )

    results = model.train(**train_kwargs)

    save_dir = Path(results.save_dir)
    results_csv = save_dir / "results.csv"
    if results_csv.exists():
        df = pd.read_csv(results_csv)
        df.columns = df.columns.str.strip()
        if "metrics/mAP50-95(B)" in df.columns:
            best_row = df.loc[df["metrics/mAP50-95(B)"].idxmax()]
            summary = pd.DataFrame([{
                "Model": cfg["name"],
                "Best_Epoch": int(best_row["epoch"]),
                "Val_Precision (%)": round(float(best_row["metrics/precision(B)"]) * 100, 2),
                "Val_Recall (%)": round(float(best_row["metrics/recall(B)"]) * 100, 2),
                "Val_mAP50 (%)": round(float(best_row["metrics/mAP50(B)"]) * 100, 2),
                "Val_mAP50-95 (%)": round(float(best_row["metrics/mAP50-95(B)"]) * 100, 2),
            }])
            summary.to_csv(SUMMARY_DIR / f"result_{cfg['name']}.csv", index=False, encoding="utf-8-sig")
            print("\n=== KẾT QUẢ TỐT NHẤT (VALIDATION) ===")
            print(summary.to_string(index=False))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()