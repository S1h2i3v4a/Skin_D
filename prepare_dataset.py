import os
import json
import shutil
import pandas as pd
from collections import Counter
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, train_test_split
import kagglehub

from config import BASE_DIR, DATASET_DIR, REPORTS_DIR, MODEL_DIR

RAW_DIR = os.path.join(BASE_DIR, "raw_data")
HEALTHY_RAW_DIR = os.path.join(RAW_DIR, "healthy")
VITILIGO_RAW_DIR = os.path.join(RAW_DIR, "vitiligo")

SPLITS = ["train", "val", "test"]
HEALTHY_MAX_PER_SPLIT = 2000
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def find_ham10000_paths():
    ham_root = kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")
    meta_csv = os.path.join(ham_root, "HAM10000_metadata.csv")
    img_dirs = [
        os.path.join(ham_root, "HAM10000_images_part_1"),
        os.path.join(ham_root, "HAM10000_images_part_2"),
    ]
    return meta_csv, img_dirs


def find_image_file(image_id, img_dirs):
    filename = f"{image_id}.jpg"
    for d in img_dirs:
        p = os.path.join(d, filename)
        if os.path.exists(p):
            return p
    return None


def gather_ham10000():
    print("[INFO] Processing HAM10000 metadata...")
    meta_csv, img_dirs = find_ham10000_paths()
    if not os.path.exists(meta_csv):
        raise FileNotFoundError(f"Metadata not found: {meta_csv}")

    df = pd.read_csv(meta_csv)
    df["image_path"] = df["image_id"].apply(lambda x: find_image_file(x, img_dirs))
    df = df.dropna(subset=["image_path"]).reset_index(drop=True)

    # Patient-level split by lesion_id (70% train, 30% temp)
    gss1 = GroupShuffleSplit(n_splits=1, train_size=0.7, random_state=42)
    train_idx, temp_idx = next(gss1.split(df, groups=df["lesion_id"]))
    train_df = df.iloc[train_idx]
    temp_df = df.iloc[temp_idx]

    # Split 30% temp into 15% val and 15% test
    gss2 = GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=42)
    val_idx, test_idx = next(gss2.split(temp_df, groups=temp_df["lesion_id"]))
    val_df = temp_df.iloc[val_idx]
    test_df = temp_df.iloc[test_idx]

    def to_tuples(sub_df):
        return [(row["image_path"], row["dx"]) for _, row in sub_df.iterrows()]

    print(f"[INFO] HAM10000 Split -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    return to_tuples(train_df), to_tuples(val_df), to_tuples(test_df)


def gather_extra_folder(folder_path, class_name, max_per_split=None):
    if not os.path.exists(folder_path):
        print(f"[INFO] '{class_name}' folder not found at {folder_path} (skipping).")
        return [], [], []

    paths = []
    for root, _, files in os.walk(folder_path):
        for f in files:
            if f.lower().endswith(VALID_EXT):
                paths.append(os.path.join(root, f))

    if len(paths) < 10:
        print(f"[WARNING] Very few images ({len(paths)}) for '{class_name}', skipping.")
        return [], [], []

    train_p, temp_p = train_test_split(paths, train_size=0.7, random_state=42)
    val_p, test_p = train_test_split(temp_p, train_size=0.5, random_state=42)

    if max_per_split:
        train_p = train_p[:max_per_split]
        val_p = val_p[:max_per_split]
        test_p = test_p[:max_per_split]

    return (
        [(p, class_name) for p in train_p],
        [(p, class_name) for p in val_p],
        [(p, class_name) for p in test_p],
    )


def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def setup_directories(active_classes):
    if os.path.exists(DATASET_DIR):
        print(f"[INFO] Removing old dataset dir: {DATASET_DIR}")
        shutil.rmtree(DATASET_DIR)

    for split in SPLITS:
        for cls in active_classes:
            os.makedirs(os.path.join(DATASET_DIR, split, cls), exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)


def copy_files(split_name, data_tuples):
    print(f"[INFO] Copying {split_name} ({len(data_tuples)} images)...")
    copied, skipped = 0, 0
    for src, cls in data_tuples:
        if not is_valid_image(src):
            skipped += 1
            continue
        filename = os.path.basename(src)
        dest = os.path.join(DATASET_DIR, split_name, cls, filename)
        if os.path.exists(dest):
            name, ext = os.path.splitext(filename)
            dest = os.path.join(DATASET_DIR, split_name, cls, f"{name}_{copied}{ext}")
        shutil.copy2(src, dest)
        copied += 1
    print(f"[INFO] {split_name} done -> Copied: {copied}, Skipped corrupt: {skipped}")


def generate_report(train_data, val_data, test_data, active_classes):
    tr_c = Counter([c for _, c in train_data])
    va_c = Counter([c for _, c in val_data])
    te_c = Counter([c for _, c in test_data])
    tot_c = tr_c + va_c + te_c
    total_images = sum(tot_c.values())

    lines = [
        "=" * 58,
        "DATASET STATISTICS REPORT",
        "=" * 58,
        f"Total Images: {total_images}\n",
        f"{'Class':<12} | {'Train':<7} | {'Val':<7} | {'Test':<7} | {'Total':<7}",
        "-" * 58,
    ]
    for cls in active_classes:
        lines.append(f"{cls:<12} | {tr_c[cls]:<7} | {va_c[cls]:<7} | {te_c[cls]:<7} | {tot_c[cls]:<7}")
    lines.append("-" * 58)
    lines.append(f"{'TOTAL':<12} | {len(train_data):<7} | {len(val_data):<7} | {len(test_data):<7} | {total_images:<7}")

    report_text = "\n".join(lines)
    print("\n" + report_text)

    report_path = os.path.join(REPORTS_DIR, "dataset_report.txt")
    with open(report_path, "w") as f:
        f.write(report_text)

    # Save active classes list so train.py and predict match automatically
    active_path = os.path.join(MODEL_DIR, "class_names.json")
    with open(active_path, "w") as f:
        json.dump(sorted(active_classes), f, indent=4)
    print(f"\n[INFO] Report saved: {report_path}")
    print(f"[INFO] Active classes saved: {active_path}")


if __name__ == "__main__":
    ham_tr, ham_va, ham_te = gather_ham10000()
    hea_tr, hea_va, hea_te = gather_extra_folder(HEALTHY_RAW_DIR, "healthy", HEALTHY_MAX_PER_SPLIT)
    vit_tr, vit_va, vit_te = gather_extra_folder(VITILIGO_RAW_DIR, "vitiligo")

    train_data = ham_tr + hea_tr + vit_tr
    val_data = ham_va + hea_va + vit_va
    test_data = ham_te + hea_te + vit_te

    active_classes = sorted(list({cls for _, cls in train_data}))
    print(f"[INFO] Active classes ({len(active_classes)}): {active_classes}")

    setup_directories(active_classes)
    copy_files("train", train_data)
    copy_files("val", val_data)
    copy_files("test", test_data)
    generate_report(train_data, val_data, test_data, active_classes)
