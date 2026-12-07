"""VisDrone2019-DET veri setini indirir ve YOLO formatına çevirir.

Ultralytics'in VisDrone.yaml'ındaki indirme + dönüştürme adımlarının
bağımsız, yolu ayarlanabilir bir sürümüdür.

Kullanım:
    python prepare_data.py                         # ./datasets/VisDrone altına
    python prepare_data.py --root D:/veri/VisDrone --splits train val
    python prepare_data.py --skip-download         # zip'ler zaten açıldıysa sadece dönüştür

Boyutlar (yaklaşık): train ~1.4 GB, val ~78 MB, test-dev ~297 MB.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from common import DEFAULT_DATA_ROOT, ROOT, write_dataset_yaml

BASE_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/"
SPLITS = {
    "train": "VisDrone2019-DET-train",
    "val": "VisDrone2019-DET-val",
    "test": "VisDrone2019-DET-test-dev",
}


def convert_split(split_dir: Path) -> tuple[int, int]:
    """annotations/*.txt (VisDrone) -> labels/*.txt (YOLO, normalize xywh).

    VisDrone satırı: x,y,w,h,score,category,truncation,occlusion
    score==0 -> yok sayılan bölge; category 0 (ignored) ve 11 (others) atlanır.
    """
    ann_dir, img_dir, lbl_dir = split_dir / "annotations", split_dir / "images", split_dir / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    n_img = n_box = 0
    for ann in sorted(ann_dir.glob("*.txt")):
        img_path = img_dir / f"{ann.stem}.jpg"
        with Image.open(img_path) as im:
            W, H = im.size
        dw, dh = 1.0 / W, 1.0 / H
        out = []
        for line in ann.read_text().strip().splitlines():
            row = [v for v in line.strip().split(",") if v != ""]
            if len(row) < 6:
                continue
            x, y, w, h, score, cat = map(int, row[:6])
            if score == 0 or cat in (0, 11) or w <= 0 or h <= 0:
                continue
            cx, cy = (x + w / 2) * dw, (y + h / 2) * dh
            out.append(f"{cat - 1} {cx:.6f} {cy:.6f} {w * dw:.6f} {h * dh:.6f}")
        (lbl_dir / ann.name).write_text("\n".join(out) + ("\n" if out else ""))
        n_img += 1
        n_box += len(out)
    return n_img, n_box


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DEFAULT_DATA_ROOT, help="veri kök klasörü (VISDRONE_ROOT ortam değişkeni de olur)")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=list(SPLITS))
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--yaml", type=Path, default=ROOT / "configs" / "visdrone.yaml", help="yazılacak veri YAML'ı")
    args = ap.parse_args()

    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    if not args.skip_download:
        from ultralytics.utils.downloads import download
        urls = [BASE_URL + SPLITS[s] + ".zip" for s in args.splits]
        download(urls, dir=root, threads=len(urls))  # indirir, açar, zip'i siler

    for s in args.splits:
        d = root / SPLITS[s]
        n_img, n_box = convert_split(d)
        print(f"[{s}] {n_img} görüntü, {n_box} kutu -> {d / 'labels'}")

    test = SPLITS["test"] + "/images" if "test" in args.splits else None
    y = write_dataset_yaml(root, args.yaml, test=test)
    print(f"Veri YAML'ı yazıldı: {y}")


if __name__ == "__main__":
    main()
