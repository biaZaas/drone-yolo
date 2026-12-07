"""Projeler arası paylaşılan yardımcılar: sınıf adları, yollar, donanım bilgisi.

Sentetik veri projesi (proje 2) bu modülü doğrudan içe aktarabilir:
    from common import VISDRONE_CLASSES, hardware_info, write_dataset_yaml
"""
from __future__ import annotations

import json
import os
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# VisDrone2019-DET kategori kimlikleri 1..10 -> YOLO sınıfları 0..9
# (0 = "ignored region", 11 = "others" eğitimde kullanılmaz)
VISDRONE_CLASSES = [
    "pedestrian",       # yaya (ayakta/yürüyen)
    "people",           # insan (oturan, eğilen vb.)
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]

# Takipte "insan" ve "araç" gruplarını raporlamak için
HUMAN_CLASSES = {"pedestrian", "people"}
VEHICLE_CLASSES = set(VISDRONE_CLASSES) - HUMAN_CLASSES

DEFAULT_DATA_ROOT = Path(os.environ.get("VISDRONE_ROOT", ROOT / "datasets" / "VisDrone"))


def write_dataset_yaml(data_root: Path, out_path: Path, train=("VisDrone2019-DET-train/images",),
                       val="VisDrone2019-DET-val/images", test="VisDrone2019-DET-test-dev/images",
                       names=VISDRONE_CLASSES) -> Path:
    """Ultralytics veri seti YAML'ı yazar. `train` birden çok klasör alabilir
    (ör. gerçek + sentetik görüntüler) — proje 2 bunu kullanır."""
    data_root = Path(data_root).resolve()
    lines = [f"path: {data_root.as_posix()}"]
    train = list(train)
    if len(train) == 1:
        lines.append(f"train: {Path(train[0]).as_posix()}")
    else:
        lines.append("train:")
        lines += [f"  - {Path(t).as_posix()}" for t in train]
    lines.append(f"val: {Path(val).as_posix()}")
    if test:
        lines.append(f"test: {Path(test).as_posix()}")
    lines.append("names:")
    lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def rel(p) -> str:
    """Proje köküne göre göreli yol (kayıtlara kullanıcı klasörü yazılmasın diye)."""
    p = Path(p).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def hardware_info() -> dict:
    """Eğitimin yapıldığı donanımı/yazılımı kaydetmek için."""
    info = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
    }
    if platform.system() == "Windows":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            info["cpu"] = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = p.name
            info["gpu_mem_gb"] = round(p.total_memory / 1024**3, 1)
        else:
            info["gpu"] = None
    except ImportError:
        pass
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except ImportError:
        pass
    return info


def save_json(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
