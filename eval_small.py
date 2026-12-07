"""Küçük nesne iyileştirmesi, YENİDEN EĞİTİM OLMADAN: aynı best.pt ile farklı çıkarım ayarlarını VisDrone val'de ölçer.

Modlar:
    full  : tüm görüntü tek seferde, --imgsz çözünürlüğünde (ör. 640 ya da 1024)
    sahi  : SAHI ile parçalı çıkarım (görüntü --slice px karolara bölünür, karolar --imgsz'de çalıştırılır,
            isteğe bağlı tam görüntü tahmini eklenir, sonuçlar NMS ile birleştirilir)

Tüm modlar AYNI değerlendiriciyle puanlanır (Ultralytics'in eşleştirme ve AP koduyla: IoU 0.50:0.95,
sınıf başına AP, recall = en iyi F1 noktasında). 640 px "full" modu, train.py'deki model.val() sonucuyla
karşılaştırılarak değerlendiricinin doğruluğu kontrol edilir.

Süre: batch 1, dosya okuma + ön işleme + çıkarım + son işleme (+ SAHI birleştirme) dahil, ilk 10 görüntü
ısınma sayılıp atlandıktan sonra görüntü başına medyan.

Kullanım:
    python eval_small.py --mode full --imgsz 640  --name small_full640
    python eval_small.py --mode full --imgsz 1024 --name small_full1024
    python eval_small.py --mode sahi --imgsz 640 --slice 640 --overlap 0.2 --name small_sahi640
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from common import DEFAULT_DATA_ROOT, ROOT, VISDRONE_CLASSES, hardware_info, rel, save_json

SMALL = ["pedestrian", "people", "bicycle"]


def load_gt(img: Path, w: int, h: int):
    lab = img.parent.parent / "labels" / (img.stem + ".txt")
    if not lab.exists():
        return np.zeros((0,)), np.zeros((0, 4))
    a = np.loadtxt(lab, ndmin=2)
    if not len(a):
        return np.zeros((0,)), np.zeros((0, 4))
    c, xc, yc, bw, bh = a.T
    boxes = np.stack([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h], 1)
    return c.astype(int), boxes


class FullPredictor:
    def __init__(self, weights, imgsz, conf, iou, max_det, device):
        from ultralytics import YOLO
        self.m, self.kw = YOLO(weights), dict(imgsz=imgsz, conf=conf, iou=iou, max_det=max_det, device=device,
                                               verbose=False)

    def __call__(self, path: Path):
        r = self.m.predict(str(path), **self.kw)[0]
        b = r.boxes
        return b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int), r.orig_shape


class SahiPredictor:
    def __init__(self, weights, imgsz, conf, slice_px, overlap, standard, max_det, device):
        from sahi import AutoDetectionModel
        self.dm = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=str(weights),
                                                     confidence_threshold=conf, device=f"cuda:{device}"
                                                     if str(device).isdigit() else device, image_size=imgsz)
        self.slice, self.overlap, self.standard, self.max_det = slice_px, overlap, standard, max_det

    def __call__(self, path: Path):
        from PIL import Image
        from sahi.predict import get_sliced_prediction
        im = Image.open(path).convert("RGB")
        res = get_sliced_prediction(im, self.dm, slice_height=self.slice, slice_width=self.slice,
                                    overlap_height_ratio=self.overlap, overlap_width_ratio=self.overlap,
                                    perform_standard_pred=self.standard, postprocess_type="NMS",
                                    postprocess_match_metric="IOU", postprocess_match_threshold=0.5,
                                    postprocess_class_agnostic=False, verbose=0)
        ops = sorted(res.object_prediction_list, key=lambda o: -o.score.value)[: self.max_det]
        xyxy = np.array([o.bbox.to_xyxy() for o in ops]).reshape(-1, 4)
        return xyxy, np.array([o.score.value for o in ops]), np.array([o.category.id for o in ops], int), \
            (im.height, im.width)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(ROOT / "runs/detect/visdrone_yolo11s_640_e50/weights/best.pt"))
    ap.add_argument("--mode", choices=["full", "sahi"], required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--slice", type=int, default=640, help="SAHI karo boyutu (orijinal görüntü pikseli)")
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--no-standard", action="store_true", help="SAHI'de tam görüntü tahminini ekleme")
    ap.add_argument("--conf", type=float, default=0.001, help="model.val ile aynı")
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU (model.val ile aynı)")
    ap.add_argument("--max-det", type=int, default=300, help="görüntü başına en fazla kutu (model.val ile aynı)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=0, help="hızlı deneme için ilk N görüntü")
    ap.add_argument("--multi-label", action="store_true",
                    help="NMS'i model.val gibi çoklu etiketli yap (yalnızca değerlendirici doğrulaması için)")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    if args.multi_label:  # model.val'deki NMS(multi_label=True) davranışını tahmin yoluna uygula
        from ultralytics.models.yolo.detect import predict as _dp
        from ultralytics.utils import nms as _nms
        _orig = _nms.non_max_suppression

        class _N:
            def __getattr__(self, k):
                return getattr(_nms, k)

            @staticmethod
            def non_max_suppression(*a, **kw):
                kw["multi_label"] = True
                return _orig(*a, **kw)
        _dp.nms = _N()

    out_dir = ROOT / "results" / "small_objects" / args.name
    if out_dir.exists():
        raise SystemExit(f"{rel(out_dir)} zaten var; yeni bir --name verin")
    from ultralytics.engine.validator import _match_iou
    from ultralytics.utils.metrics import ap_per_class, box_iou

    imgs = sorted((DEFAULT_DATA_ROOT / "VisDrone2019-DET-val" / "images").glob("*.jpg"))
    if args.limit:
        imgs = imgs[: args.limit]
    pred = (FullPredictor(args.weights, args.imgsz, args.conf, args.iou, args.max_det, args.device)
            if args.mode == "full" else
            SahiPredictor(args.weights, args.imgsz, args.conf, args.slice, args.overlap, not args.no_standard,
                          args.max_det, args.device))
    iouv = np.linspace(0.5, 0.95, 10)
    stats, times = {"tp": [], "conf": [], "pcls": [], "tcls": []}, []
    for k, p in enumerate(imgs):
        if args.device != "cpu":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        xyxy, conf, cls, (h, w) = pred(p)
        if args.device != "cpu":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        tcls, tbox = load_gt(p, w, h)
        order = np.argsort(-conf)
        xyxy, conf, cls = xyxy[order], conf[order], cls[order]
        if len(cls) and len(tcls):
            iou = box_iou(torch.tensor(tbox, dtype=torch.float32), torch.tensor(xyxy, dtype=torch.float32)).numpy()
            iou = iou * (tcls[:, None] == cls[None, :])
            tp = _match_iou(iou, iouv)
        else:
            tp = np.zeros((len(cls), len(iouv)), bool)
        stats["tp"].append(tp); stats["conf"].append(conf); stats["pcls"].append(cls); stats["tcls"].append(tcls)
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(imgs)}  medyan {np.median(times[10:]) * 1000:.0f} ms/görüntü")

    cat = {k: np.concatenate(v, 0) for k, v in stats.items()}
    _, _, p, r, _, ap, cls_idx, *_ = ap_per_class(cat["tp"], cat["conf"], cat["pcls"], cat["tcls"])
    per_class = []
    for i, c in enumerate(cls_idx):
        per_class.append({"class": VISDRONE_CLASSES[c], "precision": round(float(p[i]), 4),
                          "recall": round(float(r[i]), 4), "mAP50": round(float(ap[i, 0]), 4),
                          "mAP50_95": round(float(ap[i].mean()), 4)})
    res = {
        "mode": args.mode, "weights": rel(Path(args.weights)), "imgsz": args.imgsz,
        "sahi": {"slice": args.slice, "overlap": args.overlap, "standard_pred": not args.no_standard,
                 "postprocess": "NMS IoU 0.5"} if args.mode == "sahi" else None,
        "conf": args.conf, "nms_iou": args.iou, "multi_label_nms": args.multi_label, "max_det": args.max_det, "images": len(imgs),
        "mAP50": round(float(ap[:, 0].mean()), 4), "mAP50_95": round(float(ap.mean()), 4),
        "precision": round(float(p.mean()), 4), "recall": round(float(r.mean()), 4),
        "ms_per_img_median": round(float(np.median(times[10:] or times)) * 1000, 1),
        "small_classes_mAP50": {c["class"]: c["mAP50"] for c in per_class if c["class"] in SMALL},
        "per_class": per_class, "hardware": hardware_info(),
    }
    out_dir.mkdir(parents=True)
    save_json(res, out_dir / "metrics.json")
    print({k: res[k] for k in ("mAP50", "mAP50_95", "precision", "recall", "ms_per_img_median", "small_classes_mAP50")})
    print("Kaydedildi:", rel(out_dir))


if __name__ == "__main__":
    main()
