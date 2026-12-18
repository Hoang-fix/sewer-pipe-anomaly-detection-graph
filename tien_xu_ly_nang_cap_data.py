import shutil
from pathlib import Path
import cv2
import numpy as np
import yaml

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "yolov8"
DST_DIR = BASE_DIR / "yolov8_nang_cap"

# Giữ rỗng để chỉ áp dụng CLAHE làm rõ Nut_Vo & Can_Bam (không nhân bản thừa Vat_Can)
OVERSAMPLE_RULES = {}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def imread_unicode(path: Path):
    """Đọc ảnh an toàn trên Windows khi đường dẫn có dấu tiếng Việt."""
    try:
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path: Path, img_bgr) -> bool:
    """Ghi ảnh an toàn trên Windows khi đường dẫn có dấu tiếng Việt."""
    ext = path.suffix.lower() if path.suffix else ".jpg"
    ok, buf = cv2.imencode(ext, img_bgr)
    if not ok:
        return False
    path.write_bytes(buf.tobytes())
    return True


def apply_clahe_bgr(img_bgr):
    """Tăng tương phản cục bộ trên kênh sáng L (không gian LAB) cho ảnh cống tối mờ."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def horizontal_flip_yolo_labels(label_text: str) -> str:
    new_lines = []
    for line in label_text.strip().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = parts[0]
        x_c = 1.0 - float(parts[1])
        new_lines.append(f"{cls_id} {x_c:.6f} {parts[2]} {parts[3]} {parts[4]}")
    return "\n".join(new_lines)


def main():
    if DST_DIR.exists():
        shutil.rmtree(DST_DIR)

    total_written = 0
    for split in ("train", "valid", "test"):
        src_img_dir = SRC_DIR / split / "images"
        src_lbl_dir = SRC_DIR / split / "labels"
        if not src_img_dir.exists():
            continue

        dst_img_dir = DST_DIR / split / "images"
        dst_lbl_dir = DST_DIR / split / "labels"
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        count_orig, count_extra = 0, 0
        for img_path in src_img_dir.iterdir():
            if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
                continue

            img = imread_unicode(img_path)
            if img is None:
                continue

            img_clahe = apply_clahe_bgr(img)
            if imwrite_unicode(dst_img_dir / img_path.name, img_clahe):
                count_orig += 1
                total_written += 1

            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            lbl_text = lbl_path.read_text(encoding="utf-8")
            (dst_lbl_dir / lbl_path.name).write_text(lbl_text, encoding="utf-8")

            if split == "train" and OVERSAMPLE_RULES and lbl_text.strip():
                present_classes = {
                    int(float(line.split()[0]))
                    for line in lbl_text.strip().splitlines()
                    if len(line.split()) >= 5
                }
                extra_copies = max((OVERSAMPLE_RULES.get(c, 0) for c in present_classes), default=0)
                for k in range(1, extra_copies + 1):
                    if k == 1:
                        aug_img = cv2.flip(img_clahe, 1)
                        aug_lbl = horizontal_flip_yolo_labels(lbl_text)
                    else:
                        aug_img = cv2.convertScaleAbs(img_clahe, alpha=1.1, beta=8)
                        aug_lbl = lbl_text

                    new_stem = f"{img_path.stem}_os{k}"
                    if imwrite_unicode(dst_img_dir / f"{new_stem}{img_path.suffix}", aug_img):
                        (dst_lbl_dir / f"{new_stem}.txt").write_text(aug_lbl, encoding="utf-8")
                        count_extra += 1

        print(f"Tập {split:<5}: {count_orig} ảnh gốc CLAHE + {count_extra} ảnh nhân bản")

    if total_written == 0:
        raise RuntimeError(f"Không ghi được ảnh nào! Hãy kiểm tra lại thư mục nguồn: {SRC_DIR}")

    with open(SRC_DIR / "data.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["path"] = str(DST_DIR.resolve())
    cfg["train"] = "train/images"
    cfg["val"] = "valid/images"
    if (DST_DIR / "test" / "images").exists():
        cfg["test"] = "test/images"

    out_yaml = DST_DIR / "data.yaml"
    with open(out_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    print(f"\nHOÀN TẤT! Đã tạo tổng cộng {total_written} ảnh CLAHE tại: {DST_DIR}")


if __name__ == "__main__":
    main()