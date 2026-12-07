"""YOLO tespiti + ByteTrack ile çoklu nesne takibi (MOT).

Girdi bir video dosyası ya da sıralı kare klasörü olabilir. Çıktı: kutulu ve
kimlik (ID) numaralı video, sınıf başına benzersiz nesne sayısı (JSON) ve
README için kısa bir GIF.

Kullanım:
    python track.py --weights runs/detect/<ad>/weights/best.pt \
                    --source datasets/samples/visdrone_mot_val_scene2 --fps 25
"""
from __future__ import annotations

import argparse
import subprocess
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from common import HUMAN_CLASSES, ROOT, VEHICLE_CLASSES, rel, save_json

PALETTE = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207),
           (10, 249, 72), (23, 204, 146), (134, 219, 61), (52, 147, 26), (187, 212, 0),
           (168, 153, 44), (255, 194, 0), (147, 69, 52), (255, 115, 100), (236, 24, 0)]


def color_for(track_id: int):
    return PALETTE[track_id % len(PALETTE)]


def draw(frame, boxes, ids, clss, names, trails, counts_text):
    for (x1, y1, x2, y2), tid, c in zip(boxes, ids, clss):
        col = color_for(tid)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        label = f"#{tid} {names[c]}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw + 2, y1), col, -1)
        cv2.putText(frame, label, (x1 + 1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        pts = trails[tid]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(frame, a, b, col, 2)
    # sol üstte sayaç paneli
    y = 24
    cv2.rectangle(frame, (0, 0), (310, 12 + 22 * len(counts_text)), (0, 0, 0), -1)
    for t in counts_text:
        cv2.putText(frame, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        y += 22
    return frame


def to_h264(src: Path) -> Path:
    """mp4v -> H.264 (tarayıcı/GitHub'da oynatılabilir); ffmpeg yoksa olduğu gibi bırakır."""
    if not shutil.which("ffmpeg"):
        return src
    dst = src.with_name(src.stem + "_h264.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "23", str(dst)])
    if r.returncode == 0:
        src.unlink()
        dst.rename(src)
    return src


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="video dosyası ya da kare klasörü")
    ap.add_argument("--tracker", default="bytetrack.yaml", help="Ultralytics izleyici yapılandırması")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--fps", type=float, default=None, help="kare klasörü için çıktı FPS (varsayılan 25)")
    ap.add_argument("--min-frames", type=int, default=3,
                    help="bir ID'nin sayılması için en az kaç karede görülmesi gerektiği (kısa ömürlü yanlış izleri eler)")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = hepsi")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    ap.add_argument("--gif-seconds", type=float, default=6.0)
    ap.add_argument("--gif-width", type=int, default=640)
    args = ap.parse_args()

    from ultralytics import YOLO

    src = Path(args.source)
    model = YOLO(args.weights)
    names = model.names
    if src.is_dir():
        frames = sorted(p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        fps = args.fps or 25.0
        source_iter = (cv2.imread(str(p)) for p in frames)
        n_total = len(frames)
    else:
        cap = cv2.VideoCapture(str(src))
        fps = args.fps or cap.get(cv2.CAP_PROP_FPS) or 25.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        def _gen():
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                yield f
        source_iter = _gen()

    args.out.mkdir(parents=True, exist_ok=True)
    stem = src.stem
    video_path = args.out / f"track_{stem}.mp4"
    writer = None
    gif_frames, gif_every = [], max(1, int(round(fps / 10)))  # GIF ~10 fps
    gif_max = int(args.gif_seconds * fps)

    seen_frames: dict[int, int] = defaultdict(int)     # id -> kaç karede görüldü
    id_class: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))  # id -> sınıf oyları
    trails: dict[int, list] = defaultdict(list)

    for fi, frame in enumerate(source_iter):
        if args.max_frames and fi >= args.max_frames:
            break
        r = model.track(frame, persist=True, tracker=args.tracker, imgsz=args.imgsz, conf=args.conf,
                        device=args.device, verbose=False)[0]
        boxes, ids, clss = [], [], []
        if r.boxes is not None and r.boxes.id is not None:
            boxes = r.boxes.xyxy.cpu().numpy().astype(int).tolist()
            ids = r.boxes.id.cpu().numpy().astype(int).tolist()
            clss = r.boxes.cls.cpu().numpy().astype(int).tolist()
        for (x1, y1, x2, y2), tid, c in zip(boxes, ids, clss):
            seen_frames[tid] += 1
            id_class[tid][c] += 1
            trails[tid] = (trails[tid] + [((x1 + x2) // 2, (y1 + y2) // 2)])[-20:]

        valid = {t for t, n in seen_frames.items() if n >= args.min_frames}
        humans = sum(1 for t in valid if names[max(id_class[t], key=id_class[t].get)] in HUMAN_CLASSES)
        vehicles = len(valid) - humans
        txt = [f"Kare {fi + 1}/{n_total}", f"Insan ID: {humans}", f"Arac ID: {vehicles}"]
        out = draw(frame.copy(), boxes, ids, clss, names, trails, txt)

        if writer is None:
            h, w = out.shape[:2]
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(out)
        if fi < gif_max and fi % gif_every == 0:
            h, w = out.shape[:2]
            small = cv2.resize(out, (args.gif_width, int(h * args.gif_width / w)), interpolation=cv2.INTER_AREA)
            gif_frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        if (fi + 1) % 50 == 0:
            print(f"{fi + 1}/{n_total} kare işlendi")

    if writer:
        writer.release()
    to_h264(video_path)

    # Sınıf başına benzersiz nesne sayısı (her ID, en çok atanan sınıfına sayılır)
    per_class = defaultdict(int)
    valid = [t for t, n in seen_frames.items() if n >= args.min_frames]
    for t in valid:
        per_class[names[max(id_class[t], key=id_class[t].get)]] += 1
    per_class = dict(sorted(per_class.items(), key=lambda kv: -kv[1]))
    summary = {
        "source": rel(src),
        "weights": rel(args.weights),
        "tracker": args.tracker,
        "frames": fi + 1,
        "fps": fps,
        "min_frames_per_id": args.min_frames,
        "unique_ids_total": len(valid),
        "unique_ids_raw": len(seen_frames),
        "unique_humans": sum(v for k, v in per_class.items() if k in HUMAN_CLASSES),
        "unique_vehicles": sum(v for k, v in per_class.items() if k in VEHICLE_CLASSES),
        "unique_per_class": per_class,
        # Duyarlılık: ID'nin sayılması için gereken en az kare sayısı değişince toplam nasıl değişiyor?
        "unique_ids_by_min_frames": {str(k): sum(1 for n in seen_frames.values() if n >= k)
                                     for k in (1, 3, 10, 25, 50)},
        "id_length_frames_median": float(np.median(list(seen_frames.values()))) if seen_frames else 0.0,
        "video": rel(video_path),
    }
    if gif_frames:
        import imageio.v2 as imageio
        gif_path = args.out / f"track_{stem}.gif"
        imageio.mimsave(gif_path, gif_frames, duration=1000 * gif_every / fps, loop=0)  # ms / kare
        summary["gif"] = rel(gif_path)
    save_json(summary, args.out / f"track_{stem}.json")

    print("\nSınıf başına benzersiz nesne (ID) sayısı:")
    for k, v in per_class.items():
        print(f"  {k:16s} {v}")
    print(f"  {'TOPLAM':16s} {len(valid)}  (insan: {summary['unique_humans']}, araç: {summary['unique_vehicles']})")
    print(f"Video: {video_path}")


if __name__ == "__main__":
    main()
