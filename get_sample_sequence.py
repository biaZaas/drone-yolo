"""Takip demosu için bir VisDrone-MOT (val) sekansının karelerini indirir.

Kaynak: Hugging Face `Voxel51/visdrone-mot` (VisDrone2019-MOT val bölümü,
veri kartındaki lisans: CC-BY-SA-3.0; orijinal veri: AISKYEYE / Tianjin Üniv.).

Dikkat: bu depodaki dosya adı ekleri (`0000123-2.jpg`) sahneyi GÖSTERMEZ; aynı ek
farklı sahnelere ait kareler içerebilir. Bu yüzden kareler `samples.json`'daki
`scene_id` ve `frame_number` alanlarıyla seçilir ve `000001.jpg, 000002.jpg, ...`
olarak sıralı kaydedilir.

Kullanım:
    python get_sample_sequence.py --list
    python get_sample_sequence.py --scene-id uav0000182_00000_v
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from collections import defaultdict
from pathlib import Path

from common import ROOT

HF = "https://huggingface.co/datasets/Voxel51/visdrone-mot/resolve/main/"
SAMPLES_CACHE = ROOT / "datasets" / "samples" / "visdrone_mot_samples.json"
DEFAULT_SCENE = "uav0000182_00000_v"


def load_samples(cache: Path = SAMPLES_CACHE) -> list[dict]:
    """FiftyOne samples.json (anotasyonlar + meta veri, ~64 MB) indirir/okur."""
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        print("samples.json indiriliyor (~64 MB)...")
        urllib.request.urlretrieve(HF + "samples.json", cache)
    return json.loads(cache.read_text(encoding="utf-8"))["samples"]


def scene_frames(samples: list[dict], scene_id: str, max_frames: int = 0) -> list[dict]:
    fr = sorted((s for s in samples if s.get("scene_id") == scene_id), key=lambda s: s["frame_number"])
    return fr[:max_frames] if max_frames else fr


def detections(sample: dict) -> list[dict]:
    d = sample.get("detections")
    if isinstance(d, dict):
        return d.get("detections") or []
    return d or []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene-id", default=DEFAULT_SCENE)
    ap.add_argument("--max-frames", type=int, default=0, help="0 = tüm sekans")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--list", action="store_true", help="sahneleri listele ve çık")
    args = ap.parse_args()

    samples = load_samples()
    if args.list:
        by = defaultdict(list)
        for s in samples:
            by[s["scene_id"]].append(s)
        for k, v in sorted(by.items()):
            print(f"{k}  {len(v):4d} kare  | {v[0].get('language', '')[:80]}")
        return

    frames = scene_frames(samples, args.scene_id, args.max_frames)
    if not frames:
        ap.error(f"sahne bulunamadı: {args.scene_id} (--list ile bakın)")
    out = args.out or ROOT / "datasets" / "samples" / args.scene_id
    out.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(frames, 1):
        dst = out / f"{s['frame_number']:06d}.jpg"
        if not dst.exists():
            urllib.request.urlretrieve(HF + s["filepath"], dst)
        if i % 50 == 0:
            print(f"{i}/{len(frames)} kare")
    print(f"{len(frames)} kare -> {out}")


if __name__ == "__main__":
    main()
