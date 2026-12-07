"""VisDrone2019-MOT val sekanslarında takip metrikleri (TrackEval): MOTA, IDF1, HOTA, IDSW.

Aynı tespit modeli (best.pt) ile birden çok takipçi (ör. ByteTrack ve BoT-SORT+GMC) çalıştırılır,
çıktılar MOTChallenge biçiminde yazılır ve resmi TrackEval kodu ile puanlanır.

Değerlendirme protokolü (README'de de açıklanır):
- Sınıflar: VisDrone-MOT resmi değerlendirmesindeki 5 sınıf (pedestrian, car, van, truck, bus).
  Takipçi çıktısından da yalnızca bu sınıflarda tahmin edilen kutular alınır; eşleştirme sınıftan
  bağımsızdır (car↔van karışması kimlik takibini cezalandırmaz).
- "ignored_region" alanlarının içinde merkezi kalan GT ve tahmin kutuları atılır.
- GT: Hugging Face `Voxel51/visdrone-mot` (VisDrone2019-MOT val anotasyonları).

Kullanım:
    python eval_tracking.py --weights runs/detect/visdrone_yolo11s_640_e50/weights/best.pt \
        --scenes uav0000137_00458_v uav0000182_00000_v uav0000305_00000_v uav0000339_00001_v \
        --name mot_val4
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from common import ROOT, rel, save_json
from get_sample_sequence import detections, load_samples, scene_frames

EVAL_CLASSES = ["pedestrian", "car", "van", "truck", "bus"]
TRACKERS = {"ByteTrack": ROOT / "trackers" / "bytetrack.yaml",
            "BoT-SORT+GMC": ROOT / "trackers" / "botsort_gmc.yaml"}
TRACKEVAL_DIR = ROOT / "tools" / "TrackEval"


def in_regions(cx, cy, regions):
    return any(x <= cx <= x + w and y <= cy <= y + h for x, y, w, h in regions)


def write_gt(frames, out_file: Path):
    """GT'yi MOTChallenge biçiminde yazar; kare başına ignored_region listesini döndürür."""
    rows, ignored = [], []
    for fi, s in enumerate(frames, start=1):
        W, H = s["metadata"]["width"], s["metadata"]["height"]
        regs, objs = [], []
        for d in detections(s):
            x, y, w, h = d["bounding_box"]
            box = (x * W, y * H, w * W, h * H)
            if d["label"] == "ignored_region":
                regs.append(box)
            elif d["label"] in EVAL_CLASSES:
                objs.append((d["index"] + 1, box))
        ignored.append(regs)
        for tid, (x, y, w, h) in objs:
            if not in_regions(x + w / 2, y + h / 2, regs):
                rows.append(f"{fi},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,1,1")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return ignored


def run_tracker(model, img_dir: Path, cfg: Path, ignored, out_file: Path, imgsz, conf, device):
    """Bir sekansta takip; MOTChallenge biçiminde tahmin dosyası yazar. Kare başına süreyi döndürür."""
    keep = {i for i, n in model.names.items() if n in EVAL_CLASSES}
    imgs = sorted(img_dir.glob("*.jpg"))
    rows, times = [], []
    # her sekans yeni takipçi durumuyla başlar
    if hasattr(model, "predictor") and model.predictor is not None:
        model.predictor = None
    for fi, p in enumerate(imgs, start=1):
        t0 = time.perf_counter()
        r = model.track(str(p), persist=True, tracker=str(cfg), imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        times.append(time.perf_counter() - t0)
        b = r.boxes
        if b.id is None:
            continue
        regs = ignored[fi - 1] if fi - 1 < len(ignored) else []
        for (x1, y1, x2, y2), tid, c, s in zip(b.xyxy.tolist(), b.id.int().tolist(), b.cls.int().tolist(), b.conf.tolist()):
            if c not in keep or in_regions((x1 + x2) / 2, (y1 + y2) / 2, regs):
                continue
            rows.append(f"{fi},{tid},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{s:.4f},-1,-1,-1")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(imgs), float(np.median(times[5:] or times))


def trackeval(gt_root: Path, trk_root: Path, seq_len: dict, tracker_dirs: list[str]):
    # TrackEval (2022) eski numpy takma adlarını kullanır
    for a, t in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, a):
            setattr(np, a, t)
    sys.path.insert(0, str(TRACKEVAL_DIR))
    import trackeval as te

    ev_cfg = te.Evaluator.get_default_eval_config()
    ev_cfg.update(dict(USE_PARALLEL=False, PRINT_RESULTS=False, PRINT_CONFIG=False, TIME_PROGRESS=False,
                       OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False, PRINT_ONLY_COMBINED=True))
    ds_cfg = te.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update(dict(GT_FOLDER=str(gt_root), TRACKERS_FOLDER=str(trk_root), TRACKERS_TO_EVAL=tracker_dirs,
                       CLASSES_TO_EVAL=["pedestrian"], SKIP_SPLIT_FOL=True, DO_PREPROC=False,
                       SEQ_INFO=seq_len, TRACKER_SUB_FOLDER="data", OUTPUT_FOLDER=str(trk_root / "_trackeval")))
    res, _ = te.Evaluator(ev_cfg).evaluate([te.datasets.MotChallenge2DBox(ds_cfg)],
                                           [te.metrics.HOTA(), te.metrics.CLEAR(), te.metrics.Identity()])
    out = {}
    for trk in tracker_dirs:
        out[trk] = {}
        for seq, r in res["MotChallenge2DBox"][trk].items():
            r = r["pedestrian"]
            out[trk][seq] = dict(MOTA=float(r["CLEAR"]["MOTA"]), IDF1=float(r["Identity"]["IDF1"]),
                                 HOTA=float(np.mean(r["HOTA"]["HOTA"])), IDSW=int(r["CLEAR"]["IDSW"]),
                                 FP=int(r["CLEAR"]["CLR_FP"]), FN=int(r["CLEAR"]["CLR_FN"]),
                                 GT_IDs=int(r["Count"]["GT_IDs"]),
                                 pred_IDs=int(r["Count"]["IDs"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--samples-dir", type=Path, default=ROOT / "datasets" / "samples")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.1, help="takipçiye verilen en düşük tespit skoru (ByteTrack ikinci aşaması için)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", required=True, help="çıktı klasörü adı (eski sonuçların üzerine yazılmaz)")
    args = ap.parse_args()

    out_dir = ROOT / "results" / "tracking" / args.name
    if out_dir.exists():
        raise SystemExit(f"{rel(out_dir)} zaten var; yeni bir --name verin")
    work = ROOT / "outputs" / "mot_eval" / args.name
    gt_root, trk_root = work / "gt", work / "trackers"

    from ultralytics import YOLO
    samples = load_samples()
    seq_len, ignored, timing = {}, {}, {}
    for sc in args.scenes:
        frames = scene_frames(samples, sc)
        ignored[sc] = write_gt(frames, gt_root / sc / "gt" / "gt.txt")
        seq_len[sc] = len(frames)

    dirs = {}
    for name, cfg in TRACKERS.items():
        d = name.replace("+", "_").replace("-", "").lower()
        dirs[name] = d
        timing[name] = {}
        for sc in args.scenes:
            model = YOLO(args.weights)  # her sekans/takipçi için temiz durum
            n, t = run_tracker(model, args.samples_dir / sc, cfg, ignored[sc],
                               trk_root / d / "data" / f"{sc}.txt", args.imgsz, args.conf, args.device)
            if n != seq_len[sc]:
                raise SystemExit(f"{sc}: {n} kare var, GT {seq_len[sc]} kare")
            timing[name][sc] = t
            print(f"{name:13s} {sc}: {n} kare, medyan {t * 1000:.1f} ms/kare")

    scores = trackeval(gt_root, trk_root, seq_len, list(dirs.values()))
    results = {"weights": rel(Path(args.weights)), "imgsz": args.imgsz, "conf": args.conf, "eval_classes": EVAL_CLASSES,
               "gt_source": "huggingface.co/datasets/Voxel51/visdrone-mot (VisDrone2019-MOT val)",
               "trackers": {n: rel(c) for n, c in TRACKERS.items()}, "frames": seq_len, "results": {}}
    lines = ["| Sekans | Takipçi | MOTA | IDF1 | HOTA | IDSW | FP | FN | ms/kare |", "|---|---|---|---|---|---|---|---|---|"]
    for name, d in dirs.items():
        results["results"][name] = scores[d]
        for sc in args.scenes + ["COMBINED_SEQ"]:
            m = scores[d][sc]
            ms = f"{timing[name][sc] * 1000:.1f}" if sc in timing[name] else "–"
            lab = "**Toplam**" if sc == "COMBINED_SEQ" else sc
            lines.append(f"| {lab} | {name} | {m['MOTA'] * 100:.1f} | {m['IDF1'] * 100:.1f} | {m['HOTA'] * 100:.1f} | "
                         f"{m['IDSW']} | {m['FP']} | {m['FN']} | {ms} |")
    results["timing_ms_per_frame_median"] = {n: {s: v * 1000 for s, v in t.items()} for n, t in timing.items()}
    out_dir.mkdir(parents=True)
    save_json(results, out_dir / "metrics.json")
    (out_dir / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("Kaydedildi:", rel(out_dir))


if __name__ == "__main__":
    main()
