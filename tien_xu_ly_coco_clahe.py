import shutil
from pathlib import Path
import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "coco"
DST_DIR = BASE_DIR / "coco_nang_cap"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def imread_unicode(path: Path):
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, img_bgr) -> bool:
    ext = path.suffix.lower() if path.suffix else ".jpg"
    ok, buf = cv2.imencode(ext, img_bgr)
    if not ok:
        return False
    path.write_bytes(buf.tobytes())
    return True


def apply_clahe_bgr(img_bgr):
    """Đồng bộ 100% thông số CLAHE với tập yolov8_nang_cap."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((cl, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def main():
    if not SRC_DIR.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục COCO gốc: {SRC_DIR}")

    if DST_DIR.exists():
        shutil.rmtree(DST_DIR)

    total_imgs = 0
    for split in ("train", "valid", "test"):
        src_split = SRC_DIR / split
        if not src_split.exists():
            continue

        dst_split = DST_DIR / split
        dst_split.mkdir(parents=True, exist_ok=True)

        n_img = 0
        for item in src_split.iterdir():
            if not item.is_file():
                continue
            if item.suffix.lower() in IMG_EXTS:
                img = imread_unicode(item)
                if img is not None and imwrite_unicode(dst_split / item.name, apply_clahe_bgr(img)):
                    n_img += 1
                    total_imgs += 1
            else:
                # Sao chép nguyên vẹn _annotations.coco.json và các file phụ trợ
                shutil.copy2(item, dst_split / item.name)

        print(f"Tập COCO {split:<5}: đã xử lý CLAHE {n_img} ảnh + sao chép nhãn JSON")

    if total_imgs == 0:
        raise RuntimeError("Không ghi được ảnh nào! Hãy kiểm tra cấu trúc thư mục Sewer_ML/coco/")
    print(f"\nHOÀN TẤT! Tổng cộng {total_imgs} ảnh COCO CLAHE đã lưu tại: {DST_DIR}")


if __name__ == "__main__":
    main()