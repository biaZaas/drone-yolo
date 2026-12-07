"""Hızlandırma: PyTorch, ONNX ve TensorRT FP16 karşılaştırması.

Aynı ağırlıklar ONNX'e ve TensorRT FP16 motoruna dışa aktarılır; her biçim aynı val setinde,
aynı giriş boyutunda ve batch=1 ile değerlendirilir (sahada kamera kareleri tek tek gelir).

Ölçülenler: mAP50, mAP50-95 (Ultralytics val) ve görüntü başına süre (ön işleme, çıkarım,
son işleme). FPS = 1000 / (ön işleme + çıkarım + son işleme).

Not: ONNX ve TensorRT motorları sabit kare girişle (imgsz x imgsz) çalışır. Adil karşılaştırma için
PyTorch da rect=False (kare dolgu) ile ölçülür; README ana tablosundaki değer rect=True iledir.

Kullanım:
  python export_bench.py --weights runs/detect/visdrone_yolo11s_1024_ft15/weights/best.pt --imgsz 1024 --name yolo11s_1024
Çıktı: results/speed/<name>/metrics.json ve metrics.md (var olan ad reddedilir).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from common import ROOT, hardware_info, rel


def val(model_path, data, imgsz, half, label, workers):
    from ultralytics import YOLO

    m = YOLO(str(model_path), task="detect")
    r = m.val(data=str(data), imgsz=imgsz, batch=1, device=0, half=half, rect=False,
              workers=workers, plots=False, verbose=False)
    sp = {k: round(v, 2) for k, v in r.speed.items()}
    total = sp["preprocess"] + sp["inference"] + sp["postprocess"]
    out = {"bicim": label, "dosya": rel(model_path), "mAP50": round(float(r.box.map50), 4),
           "mAP50_95": round(float(r.box.map), 4), "precision": round(float(r.box.mp), 4),
           "recall": round(float(r.box.mr), 4), "ms_goruntu": sp,
           "ms_toplam": round(total, 2), "fps_uctan_uca": round(1000 / total, 1),
           "fps_yalniz_cikarim": round(1000 / sp["inference"], 1)}
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--data", default=str(ROOT / "configs" / "visdrone.yaml"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    out_dir = ROOT / "results" / "speed" / args.name
    if out_dir.exists():
        raise SystemExit(f"{rel(out_dir)} zaten var; yeni bir --name verin")
    from ultralytics import YOLO

    w = Path(args.weights).resolve()
    exp_dir = w.parent / f"export_{args.name}"  # runs/ altında (gitignore)
    exp_dir.mkdir(parents=True, exist_ok=True)
    src = exp_dir / w.name
    shutil.copy2(w, src)  # dışa aktarılan dosyalar orijinal ağırlığın yanına değil buraya yazılsın

    t0 = time.time()
    onnx_path = Path(YOLO(str(src)).export(format="onnx", imgsz=args.imgsz, simplify=True, opset=None))
    onnx_sec = time.time() - t0
    t0 = time.time()
    engine_path = Path(YOLO(str(src)).export(format="engine", imgsz=args.imgsz, half=True, device=0,
                                             workspace=4))
    engine_sec = time.time() - t0

    rows = [
        val(src, args.data, args.imgsz, False, "PyTorch FP32", args.workers),
        val(src, args.data, args.imgsz, True, "PyTorch FP16", args.workers),
        val(onnx_path, args.data, args.imgsz, False, "ONNX Runtime (CUDA, FP32)", args.workers),
        val(engine_path, args.data, args.imgsz, True, "TensorRT FP16", args.workers),
    ]
    import onnxruntime
    import tensorrt

    summary = {
        "agirliklar": rel(w), "imgsz": args.imgsz, "batch": 1, "split": "val",
        "disa_aktarma_sn": {"onnx": round(onnx_sec, 1), "tensorrt": round(engine_sec, 1)},
        "dosya_boyutu_mb": {"pt": round(src.stat().st_size / 1e6, 1), "onnx": round(onnx_path.stat().st_size / 1e6, 1),
                            "engine": round(engine_path.stat().st_size / 1e6, 1)},
        "sonuclar": rows,
        "surumler": {"onnxruntime": onnxruntime.__version__, "tensorrt": tensorrt.__version__},
        "donanim": hardware_info(),
    }
    out_dir.mkdir(parents=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"# Hız karşılaştırması: {args.name} (imgsz {args.imgsz}, batch 1, val)", "",
          "| Biçim | mAP50 | mAP50-95 | Çıkarım ms | Toplam ms | FPS (uçtan uca) |", "|---|---|---|---|---|---|"]
    md += [f"| {r['bicim']} | {r['mAP50']:.3f} | {r['mAP50_95']:.3f} | {r['ms_goruntu']['inference']:.2f} | "
           f"{r['ms_toplam']:.2f} | {r['fps_uctan_uca']:.0f} |" for r in rows]
    (out_dir / "metrics.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print("Kaydedildi:", rel(out_dir / "metrics.json"))


if __name__ == "__main__":
    main()
