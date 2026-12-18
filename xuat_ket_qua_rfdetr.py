import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RF_DIR = BASE_DIR / "runs" / "rfdetr" / "RF-DETR"
SUMMARY_DIR = BASE_DIR / "ket_qua_train"
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)


def load_rfdetr_history(rf_dir: Path) -> pd.DataFrame:
    # Ưu tiên 1: đọc metrics.csv do PyTorch Lightning ghi ra
    csv_files = sorted(rf_dir.rglob("metrics.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if csv_files:
        print(f"Đang đọc log từ: {csv_files[0]}")
        df = pd.read_csv(csv_files[0])
        df.columns = [c.strip() for c in df.columns]
        return df

    # Ưu tiên 2: đọc log.txt (dạng JSON lines) nếu phiên bản rfdetr ghi theo chuẩn cũ
    log_files = sorted(rf_dir.rglob("log.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if log_files:
        print(f"Đang đọc log từ: {log_files[0]}")
        rows = []
        for line in log_files[0].read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("{"):
                rows.append(json.loads(line))
        if rows:
            return pd.DataFrame(rows)

    raise FileNotFoundError(
        f"Không tìm thấy metrics.csv hay log.txt trong {rf_dir}. "
        "Hãy kiểm tra danh sách file ở Bước 1."
    )


def find_col(df: pd.DataFrame, candidates: list[str]):
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for col in df.columns:
        cl = col.lower()
        if any(cand.lower() in cl for cand in candidates):
            return col
    return None


def to_pct(val):
    if pd.isna(val):
        return None
    v = float(val)
    return round(v * 100.0 if v <= 1.0 else v, 2)


def main():
    df_raw = load_rfdetr_history(RF_DIR)
    print("Các cột tìm thấy trong log:", list(df_raw.columns))

    # Gộp các dòng cùng epoch (PyTorch Lightning thường tách dòng train và dòng val)
    epoch_col = find_col(df_raw, ["epoch"])
    if epoch_col:
        df = df_raw.groupby(epoch_col, as_index=False).last()
    else:
        df = df_raw.copy()
        df["epoch"] = range(1, len(df) + 1)
        epoch_col = "epoch"

    col_map95 = find_col(df, ["val/ema_mAP_50_95", "ema_mAP_50_95", "val/mAP_50_95", "mAP_50_95", "effective_map", "map_50_95"])
    col_map50 = find_col(df, ["val/ema_mAP_50", "ema_mAP_50", "val/mAP_50", "mAP_50", "map_50", "map50"])
    col_prec  = find_col(df, ["val/ema_precision", "ema_precision", "val/precision", "precision"])
    col_rec   = find_col(df, ["val/ema_recall", "ema_recall", "val/recall", "recall"])

    if col_map95 is None:
        print("\nKhông tự khớp được tên cột mAP50-95. Hãy gửi danh sách cột in ra ở trên để chỉnh chính xác.")
        return

    valid_df = df.dropna(subset=[col_map95]).copy()
    best_idx = valid_df[col_map95].idxmax()
    best_row = valid_df.loc[best_idx]

    summary = pd.DataFrame([{
        "Model": "RF-DETR (Nano)",
        "Best_Epoch": int(best_row[epoch_col]) + (1 if int(valid_df[epoch_col].min()) == 0 else 0),
        "Total_Epochs_Run": int(valid_df[epoch_col].max()) + (1 if int(valid_df[epoch_col].min()) == 0 else 0),
        "Val_Precision (%)": to_pct(best_row[col_prec]) if col_prec else None,
        "Val_Recall (%)": to_pct(best_row[col_rec]) if col_rec else None,
        "Val_mAP50 (%)": to_pct(best_row[col_map50]) if col_map50 else None,
        "Val_mAP50-95 (%)": to_pct(best_row[col_map95]),
    }])

    out_csv = SUMMARY_DIR / "result_RF-DETR.csv"
    summary.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("\n=== ĐÃ XUẤT FILE TÓM TẮT RF-DETR ===")
    print(summary.to_string(index=False))
    print(f"Đã lưu tại: {out_csv}")

    # Vẽ biểu đồ đường cong Validation của RF-DETR cho Chương 3.1
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ep_x = valid_df[epoch_col].astype(int) + (1 if int(valid_df[epoch_col].min()) == 0 else 0)
    if col_map50:
        axes[0].plot(ep_x, valid_df[col_map50].apply(to_pct), marker="o", ms=3, label="Val mAP@50 (%)")
    axes[0].plot(ep_x, valid_df[col_map95].apply(to_pct), marker="s", ms=3, label="Val mAP@50-95 (%)")
    axes[0].set_title("Đường cong mAP của RF-DETR (Nano)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Giá trị (%)")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    if col_prec:
        axes[1].plot(ep_x, valid_df[col_prec].apply(to_pct), marker="o", ms=3, label="Val Precision (%)")
    if col_rec:
        axes[1].plot(ep_x, valid_df[col_rec].apply(to_pct), marker="s", ms=3, label="Val Recall (%)")
    axes[1].set_title("Đường cong Precision & Recall của RF-DETR (Nano)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Giá trị (%)")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    out_png = RF_DIR / "results_rfdetr.png"
    plt.savefig(out_png, dpi=220)
    plt.close()
    print(f"Đã vẽ biểu đồ huấn luyện tại: {out_png}")


if __name__ == "__main__":
    main()