from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
WEIGHT_PATH = BASE_DIR / "runs" / "detect" / "YOLOv8s" / "weights" / "best.pt"
DATA_YAML = BASE_DIR / "yolov8" / "data_fixed.yaml"

def main():
    model = YOLO(str(WEIGHT_PATH))
    metrics = model.val(data=str(DATA_YAML), split="val", imgsz=640, batch=8, workers=0)
    print("\n=== CHI TIẾT AP@50 TỪNG LỚP (ĐỂ TÌM LỚP ĐANG KÉO ĐIỂM XUỐNG) ===")
    for idx, ap50, ap in zip(metrics.ap_class_index, metrics.box.ap50, metrics.box.ap):
        name = model.names[int(idx)]
        print(f"  - {name:<10}: mAP@50 = {ap50*100:5.2f}% | mAP@50-95 = {ap*100:5.2f}%")

if __name__ == "__main__":
    main()