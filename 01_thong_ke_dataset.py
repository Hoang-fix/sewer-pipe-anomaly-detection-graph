from pathlib import Path
import yaml
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "yolov8"
DATA_YAML = DATASET_DIR / "data.yaml"
OUT_DIR = BASE_DIR / "ket_qua_thong_ke"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_class_names(yaml_path: Path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    names = cfg["names"]
    if isinstance(names, list):
        return {i: name for i, name in enumerate(names)}
    return {int(k): v for k, v in names.items()}


def find_image_for_label(img_dir: Path, stem: str):
    for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".PNG"):
        p = img_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def classify_size(d_short: float) -> str:
    if d_short < 16:
        return "Rất nhỏ (<16px)"
    elif d_short < 32:
        return "Nhỏ (16-32px)"
    elif d_short < 64:
        return "Trung bình (32-64px)"
    elif d_short < 96:
        return "Lớn (64-96px)"
    else:
        return "Rất lớn (>=96px)"


def main():
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Không tìm thấy {DATA_YAML}. Hãy kiểm tra lại vị trí đặt file code trong Sewer_ML/!")

    class_names = load_class_names(DATA_YAML)
    size_bins = [
        "Rất nhỏ (<16px)",
        "Nhỏ (16-32px)",
        "Trung bình (32-64px)",
        "Lớn (64-96px)",
        "Rất lớn (>=96px)",
    ]

    records = []
    split_image_counts = {}

    for split in ("train", "valid", "test"):
        split_dir = DATASET_DIR / split
        if not split_dir.exists():
            continue

        img_dir = split_dir / "images"
        lbl_dir = split_dir / "labels"
        img_files = [p for p in img_dir.iterdir() if p.is_file()]
        split_image_counts[split] = len(img_files)

        for lbl_path in lbl_dir.glob("*.txt"):
            img_path = find_image_for_label(img_dir, lbl_path.stem)
            if img_path is None:
                continue
            with Image.open(img_path) as im:
                w_img, h_img = im.size

            text = lbl_path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            for line in text.splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                w_px = float(parts[3]) * w_img
                h_px = float(parts[4]) * h_img
                d_short = min(w_px, h_px)

                records.append({
                    "Split": split,
                    "Class": class_names.get(cls_id, str(cls_id)),
                    "W_px": w_px,
                    "H_px": h_px,
                    "D_short": d_short,
                    "Size_Group": classify_size(d_short),
                })

    df = pd.DataFrame(records)
    print("=== TỔNG QUAN TẬP DỮ LIỆU ===")
    for k, v in split_image_counts.items():
        print(f"  - Tập {k:<5}: {v} ảnh")
    print(f"  - Tổng cộng : {sum(split_image_counts.values())} ảnh | {len(df)} Bounding Box\n")

    # BẢNG 1: Thống kê số lượng Bounding Box theo lớp và tập
    bang1 = pd.pivot_table(df, index="Class", columns="Split", values="D_short", aggfunc="count", fill_value=0)
    bang1["Tổng Bounding Box"] = bang1.sum(axis=1)
    bang1["Tỷ lệ (%)"] = (bang1["Tổng Bounding Box"] / bang1["Tổng Bounding Box"].sum() * 100).round(2)
    bang1.to_csv(OUT_DIR / "bang1_so_luong_bbox.csv", encoding="utf-8-sig")
    print("=== BẢNG 1: THỐNG KÊ SỐ LƯỢNG BOUNDING BOX ===")
    print(bang1.to_string(), "\n")

    # BẢNG 2: Thống kê kích thước Bounding Box theo 5 nhóm pixel (%)
    bang2_count = pd.crosstab(df["Class"], df["Size_Group"]).reindex(columns=size_bins, fill_value=0)
    bang2_pct = bang2_count.div(bang2_count.sum(axis=1), axis=0).mul(100).round(2)
    bang2_pct.to_csv(OUT_DIR / "bang2_kich_thuoc_bbox_pct.csv", encoding="utf-8-sig")
    print("=== BẢNG 2: PHÂN BỐ KÍCH THƯỚC BOUNDING BOX (%) ===")
    print(bang2_pct.to_string(), "\n")

    # Vẽ 2 biểu đồ cột trực quan đưa vào Chương 2
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    bang1["Tổng Bounding Box"].sort_values(ascending=False).plot(
        kind="bar", ax=axes[0], color="#2563eb", edgecolor="black"
    )
    axes[0].set_title("Số lượng Bounding Box theo từng lớp bất thường")
    axes[0].set_xlabel("Lớp bất thường")
    axes[0].set_ylabel("Số lượng Bounding Box")
    axes[0].tick_params(axis="x", rotation=0)

    bang2_pct.plot(kind="bar", stacked=True, ax=axes[1], colormap="viridis", edgecolor="white")
    axes[1].set_title("Tỷ lệ phân bố kích thước Bounding Box theo lớp (%)")
    axes[1].set_xlabel("Lớp bất thường")
    axes[1].set_ylabel("Tỷ lệ (%)")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Nhóm kích thước", bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "bieu_do_thong_ke_dataset.png", dpi=200)
    print(f"Đã lưu bảng và biểu đồ tại: {OUT_DIR}")


if __name__ == "__main__":
    main()