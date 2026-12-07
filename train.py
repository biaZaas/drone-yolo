"""YOLO modelini VisDrone üzerinde eğitir ve val setinde ölçülen metrikleri kaydeder.

Örnekler:
    python train.py                                      # varsayılanlar (yolo11s, 640px)
    python train.py --model yolo11n.pt --epochs 10 --imgsz 640 --batch 16
    python train.py --eval-only --weights runs/detect/visdrone_y11s/weights/best.pt

Çıktılar (results/<ad>/):
    metrics.json   -> mAP50, mAP50-95, precision, recall, eğitim süresi, donanım, ayarlar
    per_class.csv  -> sınıf bazında P, R, mAP50, mAP50-95
    metrics.md     -> README'ye yapıştırılabilir tablo

Proje 2 (sentetik veri) için: `train_and_evaluate(...)` fonksiyonu farklı
`data` YAML'larıyla çağrılarak gerçek-only / gerçek+sentetik karşılaştırılabilir.
"""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

from common import ROOT, hardware_info, rel, save_json


def evaluate(weights: str | Path, data: str | Path, imgsz: int, batch: int, device, split: str = "val",
             out_dir: Path | None = None, extra: dict | None = None, workers: int = 4) -> dict:
    """Ağırlıkları verilen split üzerinde değerlendirir; ölçülen metrikleri döndürür ve kaydeder."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    m = model.val(data=str(data), imgsz=imgsz, batch=batch, device=device, split=split,
                  workers=workers, plots=True, verbose=True)
    names = m.names
    summary = {
        "split": split,
        "weights": rel(weights),
        "imgsz": imgsz,
        "mAP50": round(float(m.box.map50), 4),
        "mAP50_95": round(float(m.box.map), 4),
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "speed_ms_per_img": {k: round(v, 2) for k, v in m.speed.items()},
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "hardware": hardware_info(),
    }
    per_class = []
    for i, c in enumerate(m.box.ap_class_index):
        p, r, ap50, ap = m.box.class_result(i)
        per_class.append({"class": names[int(c)], "precision": round(float(p), 4), "recall": round(float(r), 4),
                          "mAP50": round(float(ap50), 4), "mAP50_95": round(float(ap), 4)})
    summary["per_class"] = per_class
    if extra:
        summary.update(extra)

    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_json(summary, out_dir / "metrics.json")
        with open(out_dir / "per_class.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["class", "precision", "recall", "mAP50", "mAP50_95"])
            w.writeheader()
            w.writerows(per_class)
        (out_dir / "metrics.md").write_text(to_markdown(summary), encoding="utf-8")
        print(f"Metrikler kaydedildi: {out_dir}")
    return summary


def to_markdown(s: dict) -> str:
    lines = [
        f"| Model | imgsz | Epoch | mAP50 | mAP50-95 | Precision | Recall |",
        f"|---|---|---|---|---|---|---|",
        f"| {s.get('model', Path(s['weights']).name)} | {s['imgsz']} | {s.get('epochs', '-')} | "
        f"{s['mAP50']:.3f} | {s['mAP50_95']:.3f} | {s['precision']:.3f} | {s['recall']:.3f} |",
        "",
        "| Sınıf | Precision | Recall | mAP50 | mAP50-95 |",
        "|---|---|---|---|---|",
    ]
    lines += [f"| {c['class']} | {c['precision']:.3f} | {c['recall']:.3f} | {c['mAP50']:.3f} | {c['mAP50_95']:.3f} |"
              for c in s["per_class"]]
    return "\n".join(lines) + "\n"


def train_and_evaluate(model: str, data: str | Path, epochs: int, imgsz: int, batch: int, device, name: str,
                       workers: int = 4, fraction: float = 1.0, patience: int = 50, seed: int = 0,
                       project: str | Path = ROOT / "runs" / "detect", results_dir: Path = ROOT / "results",
                       **train_kwargs) -> dict:
    from ultralytics import YOLO

    yolo = YOLO(model)
    t0 = time.time()
    yolo.train(data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, device=device, workers=workers,
               fraction=fraction, patience=patience, seed=seed, project=str(project), name=name,
               exist_ok=True, plots=True, **train_kwargs)
    train_seconds = time.time() - t0
    best = Path(yolo.trainer.best)
    # Ayrı ve temiz bir val geçişi: README'deki sayılar buradan gelir.
    return evaluate(best, data, imgsz, batch, device, "val", Path(results_dir) / name, workers=workers,
                    extra={"model": rel(Path(model)) if Path(model).exists() else model, "epochs": epochs,
                           "train_overrides": train_kwargs, "epochs_completed": yolo.trainer.epoch + 1,
                           "batch": batch, "fraction": fraction, "seed": seed,
                           "train_time_min": round(train_seconds / 60, 1),
                           "train_dir": rel(yolo.trainer.save_dir)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo11s.pt", help="önceden eğitilmiş (COCO) ağırlık ya da .yaml mimari")
    ap.add_argument("--data", default=str(ROOT / "configs" / "visdrone.yaml"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0", help="'0' = ilk GPU, 'cpu' = işlemci")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fraction", type=float, default=1.0, help="eğitim verisinin kullanılacak oranı (hızlı deneme için)")
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--optimizer", default=None, help="ör. AdamW (verilmezse Ultralytics 'auto')")
    ap.add_argument("--lr0", type=float, default=None, help="başlangıç öğrenme oranı (ince ayar için düşük tutulur)")
    ap.add_argument("--close-mosaic", type=int, default=None, help="son N epoch'ta mozaik kapalı (varsayılan 10)")
    ap.add_argument("--warmup-epochs", type=float, default=None)
    ap.add_argument("--name", default=None, help="çalıştırma adı (varsayılan: visdrone_<model>_<imgsz>_e<epochs>)")
    ap.add_argument("--eval-only", action="store_true", help="eğitme, sadece --weights'i değerlendir")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    args = ap.parse_args()

    name = args.name or f"visdrone_{Path(args.model).stem}_{args.imgsz}_e{args.epochs}"
    if args.eval_only:
        if not args.weights:
            ap.error("--eval-only için --weights gerekli")
        s = evaluate(args.weights, args.data, args.imgsz, args.batch, args.device, args.split,
                     ROOT / "results" / f"{name}_eval_{args.split}", workers=args.workers)
    else:
        extra = {k: v for k, v in dict(optimizer=args.optimizer, lr0=args.lr0, close_mosaic=args.close_mosaic,
                                       warmup_epochs=args.warmup_epochs).items() if v is not None}
        s = train_and_evaluate(args.model, args.data, args.epochs, args.imgsz, args.batch, args.device, name,
                               workers=args.workers, fraction=args.fraction, patience=args.patience, seed=args.seed,
                               **extra)
    print(f"\nÖLÇÜLEN ({s['split']}): mAP50={s['mAP50']:.4f}  mAP50-95={s['mAP50_95']:.4f}")


if __name__ == "__main__":
    main()
