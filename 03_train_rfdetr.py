import argparse
import gc
from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "coco_nang_cap"
OUTPUT_DIR = BASE_DIR / "runs" / "rfdetr" / "RF-DETR"


def build_rfdetr_model(size: str):
    import rfdetr

    class_map = {
        "nano": "RFDETRNano",
        "small": "RFDETRSmall",
        "medium": "RFDETRMedium",
        "base": "RFDETRBase",
    }
    cls_name = class_map[size]
    if not hasattr(rfdetr, cls_name):
        raise ImportError(
            f"Phiên bản rfdetr hiện tại chưa có {cls_name}. "
            f"Hãy nâng cấp bằng lệnh: pip install -U rfdetr"
        )
    return cls_name, getattr(rfdetr, cls_name)()


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện RF-DETR tối ưu cho GTX 1650 4GB")
    parser.add_argument("--size", type=str, default="nano", choices=["nano", "small", "medium", "base"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--no-multiscale", action="store_true", help="Tắt phóng to ảnh đa tỷ lệ để tránh tràn 4GB VRAM")
    args = parser.parse_args()

    if not (DATASET_DIR / "train" / "_annotations.coco.json").exists():
        raise FileNotFoundError(
            f"Không tìm thấy {DATASET_DIR / 'train' / '_annotations.coco.json'}. "
            "Hãy chạy 'python tien_xu_ly_coco_clahe.py' trước!"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device_str = "cuda" if torch.cuda.is_available() else "cpu"

    cls_name, model = build_rfdetr_model(args.size)
    (OUTPUT_DIR / "model_variant.txt").write_text(cls_name, encoding="utf-8")

    print("=" * 72)
    print(
        f"HUẤN LUYỆN {cls_name} | data={DATASET_DIR.name} | epochs={args.epochs} | "
        f"batch={args.batch} x grad_accum={args.grad_accum} | multi_scale={not args.no_multiscale}"
    )
    print("=" * 72)

    model.train(
        dataset_dir=str(DATASET_DIR),
        epochs=args.epochs,
        batch_size=args.batch,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        output_dir=str(OUTPUT_DIR),
        num_workers=0,
        device=device_str,
        multi_scale=not args.no_multiscale,
        early_stopping=True,
        early_stopping_patience=args.patience,
        checkpoint_interval=10,
    )

    print(f"\nHOÀN TẤT HUẤN LUYỆN {cls_name}! Trọng số lưu tại: {OUTPUT_DIR / 'checkpoint_best_total.pth'}")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()