"""Takip demosundaki sekansta GERÇEK (anotasyon) benzersiz nesne sayısını hesaplar.

VisDrone-MOT anotasyonlarındaki iz kimliği (`index`) kullanılır; böylece
track.py'nin ürettiği benzersiz ID sayısı ile karşılaştırılabilir
(ID değişimi/parçalanma sayıyı ne kadar şişiriyor?).

Kullanım:
    python count_gt_ids.py --scene-id uav0000182_00000_v
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

from common import HUMAN_CLASSES, ROOT, VISDRONE_CLASSES, save_json
from get_sample_sequence import DEFAULT_SCENE, detections, load_samples, scene_frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene-id", default=DEFAULT_SCENE)
    ap.add_argument("--max-frames", type=int, default=0, help="0 = tüm sekans")
    args = ap.parse_args()

    frames = scene_frames(load_samples(), args.scene_id, args.max_frames)
    ids_by_class = defaultdict(set)
    for s in frames:
        for d in detections(s):
            if d["label"] in VISDRONE_CLASSES:
                ids_by_class[d["label"]].add(d["index"])

    all_ids = set().union(*ids_by_class.values()) if ids_by_class else set()
    human_ids = set().union(set(), *(v for k, v in ids_by_class.items() if k in HUMAN_CLASSES))
    out = {
        "scene_id": args.scene_id,
        "frames": len(frames),
        "gt_unique_ids_total": len(all_ids),
        "gt_unique_humans": len(human_ids),
        "gt_unique_vehicles": len(all_ids - human_ids),
        "gt_unique_per_class": dict(sorted(((k, len(v)) for k, v in ids_by_class.items()), key=lambda kv: -kv[1])),
    }
    save_json(out, ROOT / "outputs" / f"gt_ids_{args.scene_id}.json")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
