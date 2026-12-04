# prepare_dataset.py
import random
import shutil
from collections import defaultdict
from pathlib import Path

SRC_DIR = Path("dataset")            # folderul cu cele 20 de clase
OUT_DIR = Path("dataset_split")      # output: train / validation / test
MAX_GROUPS_PER_CLASS = 500           # ~500 exemple/clasa -> rapid si echilibrat
SPLIT = (0.70, 0.15, 0.15)           # train, validation, test
SEED = 42
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def group_key(class_dir: Path, img_path: Path) -> str:
    rel = img_path.relative_to(class_dir)
    if len(rel.parts) > 1:
        return rel.parts[0]  # subfolder (ex: jiusuoge_0002, 01_4)
    stem = img_path.stem
    for suffix in ("_bg", "_tg"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]  # perechile bg/tg raman in acelasi split
    return stem


def main() -> None:
    rng = random.Random(SEED)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    class_dirs = sorted(p for p in SRC_DIR.iterdir() if p.is_dir())
    print(f"Gasite {len(class_dirs)} foldere-clasa:\n")

    for class_dir in class_dirs:
        groups: dict[str, list[Path]] = defaultdict(list)
        for p in class_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                groups[group_key(class_dir, p)].append(p)

        keys = list(groups.keys())
        rng.shuffle(keys)
        selected = keys[:MAX_GROUPS_PER_CLASS]

        if not selected:
            print(f"  [ATENTIE] {class_dir.name}: 0 imagini (verifica daca e doar text)")
            continue

        n = len(selected)
        n_train = int(n * SPLIT[0])
        n_val = int(n * SPLIT[1])
        splits = {
            "train": selected[:n_train],
            "validation": selected[n_train : n_train + n_val],
            "test": selected[n_train + n_val :],
        }

        total_copied = 0
        for split_name, split_keys in splits.items():
            dst_class = OUT_DIR / split_name / class_dir.name
            dst_class.mkdir(parents=True, exist_ok=True)
            for k in split_keys:
                for idx, src_img in enumerate(groups[k]):
                    dst_name = f"{k}_{idx}{src_img.suffix.lower()}"
                    shutil.copy2(src_img, dst_class / dst_name)
                    total_copied += 1

        print(f"  {class_dir.name:32s} -> {len(selected):4d} grupuri ({total_copied:4d} imagini)")

    archive = shutil.make_archive("dataset_split", "zip", root_dir=OUT_DIR)
    print(f"\nGata! Urca pe RunPod arhiva: {archive}")


if __name__ == "__main__":
    main()