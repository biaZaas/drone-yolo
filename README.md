# Drone Görüntülerinde İnsan ve Araç Tespiti + Takibi (YOLO11 + ByteTrack, VisDrone)

Havadan (drone) çekilmiş görüntülerde **insan ve araçları tespit eden** ve videoda **her nesneyi kimlik numarasıyla takip eden** bir bilgisayarlı görü projesi. Derin öğrenme tabanlı, CNN mimarili bir nesne tespiti modeli (Ultralytics YOLO11) VisDrone2019-DET üzerinde ince ayar ile eğitildi. Çoklu nesne takibi (MOT) ByteTrack ile yapıldı.

![Takip örneği](assets/track_demo.gif)

> GIF: VisDrone2019-MOT val sekansında, bu projede eğitilen modelle ByteTrack takibi. Her kutuda `#ID sınıf` yazar, kuyruklar son 20 karedeki hareketi gösterir.

## Neden zor bir problem?

- **Çok küçük nesneler:** Eğitim karelerinin medyan boyutu 1400×1050 px (480–2000 px arası). `pedestrian` kutularının yüksekliği medyan **25 px** (çeyreklikler 17–39 px, 79.337 kutu). 640 px girişe küçültülünce bir yaya ~10 px'e iniyor.
- **Yoğun sahneler:** VisDrone eğitim setinde görüntü başına ortalama ~53 etiketli nesne var (6471 görüntü, 343.204 kutu).
- **Değişken bakış açısı ve irtifa:** Kamera tam tepeden ya da eğik bakabiliyor; ölçek sürekli değişiyor.
- **Benzer sınıflar:** `pedestrian` ile `people`, `car` ile `van`, `tricycle` ile `awning-tricycle` görsel olarak çok yakın.

## Veri seti

[VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) (AISKYEYE, Tianjin Üniversitesi). Veri depoya **dahil değildir**; `prepare_data.py` indirir.

| Bölüm | Görüntü | Kutu (bu projede dönüştürülen) |
|---|---|---|
| train | 6471 | 343.204 |
| val | 548 | 38.759 |
| test-dev | 1610 | 75.102 |

10 sınıf: `pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor`. VisDrone'daki "ignored region" (score=0) ve "others" (kategori 11) kutuları eğitimden çıkarıldı.

Takip demosu için VisDrone2019-**MOT** val'den `uav0000182_00000_v` sekansı (363 kare) kullanıldı ([Hugging Face: Voxel51/visdrone-mot](https://huggingface.co/datasets/Voxel51/visdrone-mot), veri kartındaki lisans CC-BY-SA-3.0). Bu kareler tespit eğitiminde kullanılmadı.

## Yöntem

**1. Nesne tespiti: YOLO11 (CNN)**
- COCO'da önceden eğitilmiş `yolo11s` (~9,4 M parametre) ile transfer öğrenme. Omurga ve boyun evrişimli (CNN) bloklardan (C3k2, SPPF, C2PSA) oluşur. Başlık çapasız (anchor-free) çalışır.
- Kayıp fonksiyonu: kutu regresyonu için CIoU + DFL, sınıflandırma için BCE.
- Veri artırma: Ultralytics varsayılanları (mozaik, HSV, ölçek/öteleme, yatay çevirme). Son 10 epoch'ta mozaik kapalı.
- Ayarlar: 50 epoch, 640 px, batch 16, optimizer `auto` → AdamW (lr 0,000714), AMP (fp16), seed 0, `close_mosaic=10`, 2 dataloader işçisi (8 işçide 15 GB sistem RAM'i yetmedi).

**2. Çoklu nesne takibi: ByteTrack**
- Kalman filtresiyle her izin konumu tahmin edilir. Tespitler IoU ile izlere eşlenir (Hungarian/LAP).
- ByteTrack'in farkı: düşük güvenli tespitleri atmaz, ikinci bir eşleştirme turunda kullanır. Böylece kısa süre kapanan (örtülen) küçük nesnelerin kimliği korunur.
- Benzersiz nesne sayımında her ID, en sık atandığı sınıfa sayılır. En az 3 karede görülmeyen ID'ler (kısa ömürlü yanlış izler) sayılmaz.

## Sonuçlar (VisDrone2019-DET val, 548 görüntü — **ölçülen**)

| Model | Parametre | Giriş | Epoch | **mAP50** | **mAP50-95** | Precision | Recall | Çıkarım (GPU) |
|---|---|---|---|---|---|---|---|---|
| YOLO11s (COCO → VisDrone ince ayar) | 9,43 M | 640 px | 50 | **0.381** | **0.224** | 0.514 | 0.385 | 3.7 ms/görüntü |

Bu değerler eğitim bittikten sonra `best.pt` ile val seti üzerinde ayrı bir `model.val()` geçişiyle ölçüldü (Ultralytics COCO tarzı mAP, IoU 0.50 ve 0.50:0.95). Çıkarım süresi val sırasında batch 16 ile ölçülen saf model süresidir (ön/son işlem hariç: +0.52 / +1.46 ms).

Not: eğitim döngüsünün kendi val ölçümü (`runs/.../results.csv`) en iyi epoch'ta mAP50 0,390 / mAP50-95 0,226 gösteriyordu. Tabloda bundan biraz düşük çıkan, ayrı ve son değerlendirmenin sonucu kullanıldı.

Sınıf bazında:

| Sınıf | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| pedestrian | 0.525 | 0.432 | 0.424 | 0.189 |
| people | 0.572 | 0.285 | 0.302 | 0.112 |
| bicycle | 0.292 | 0.164 | 0.133 | 0.057 |
| car | 0.702 | 0.792 | 0.781 | 0.536 |
| van | 0.550 | 0.422 | 0.427 | 0.296 |
| truck | 0.592 | 0.363 | 0.377 | 0.252 |
| tricycle | 0.419 | 0.294 | 0.261 | 0.141 |
| awning-tricycle | 0.282 | 0.147 | 0.132 | 0.078 |
| bus | 0.689 | 0.495 | 0.537 | 0.383 |
| motor | 0.511 | 0.461 | 0.440 | 0.191 |

Gözlem: büyük ve belirgin sınıflar (`car` 0,781, `bus` 0,537 mAP50) iyi öğreniliyor. Küçük ve birbirine benzeyen sınıflar (`bicycle` 0,133, `awning-tricycle` 0,132, `people` 0,302) zayıf kalıyor. Bu, küçük nesne problemi ve 640 px giriş çözünürlüğüyle tutarlı.

Donanım ve süre: eğitim **71.5 dk** (50 epoch, her epoch sonunda val dahil). NVIDIA GeForce RTX 4060 Laptop GPU (8.0 GB), AMD Ryzen 7 7840HS w/ Radeon 780M Graphics, 15,3 GB RAM, Windows 11, Python 3.12.10, PyTorch 2.11.0+cu128 (CUDA 12.8), Ultralytics 8.4.226.

Ham dosyalar: [`results/visdrone_yolo11s_640_e50/metrics.json`](results/visdrone_yolo11s_640_e50/metrics.json), [`per_class.csv`](results/visdrone_yolo11s_640_e50/per_class.csv). Eğitim eğrileri ve karışıklık matrisi `assets/` altında.

![Eğitim eğrileri](assets/results.png)
![Karışıklık matrisi](assets/confusion_matrix_normalized.png)

### Takip sonucu

Sekans: `uav0000182_00000_v` (VisDrone2019-MOT val), 363 kare, 1344×756 (HF kopyasındaki çözünürlük). Tracker: `bytetrack.yaml` (Ultralytics varsayılan parametreleri), conf ≥ 0,25.

![Takip karesi](assets/track_frame.jpg)

| | Toplam | İnsan (pedestrian+people) | Araç |
|---|---|---|---|
| Takipçinin ürettiği benzersiz ID (≥ 3 kare) | 503 | 145 | 358 |
| Anotasyondaki gerçek benzersiz nesne (GT) | 155 | 24 | 131 |

Sınıf bazında takipçi ID sayısı: `car` 170, `motor` 134, `people` 117, `pedestrian` 28, `van` 25, `awning-tricycle` 19, `tricycle` 5, `truck` 5.
GT: `motor` 54, `car` 46, `van` 15, `pedestrian` 15, `people` 9, `tricycle` 8, `awning-tricycle` 8, `bicycle` 3, `truck` 2.

**Dürüst yorum:** Takipçi, gerçek nesne sayısının ~3.2 katı ID üretti. Bir ID'nin göründüğü kare sayısının medyanı yalnızca **8**. Yani izler sık kopuyor (ID switch / parçalanma) ve bir kısmı yanlış pozitiflerden geliyor. En büyük sapma `people` sınıfında (117'ye karşı GT'de 9). Sayım eşiği büyüdükçe toplam GT'ye yaklaşıyor:

| ID'nin sayılması için en az kare | 1 | 3 | 10 | 25 | 50 |
|---|---|---|---|---|---|
| Benzersiz ID | 652 | 503 | 296 | 179 | 100 |

Bu yüzden ham "benzersiz ID" sayısı **sayım aracı olarak tek başına güvenilir değil**. Doğru değerlendirme için MOTA/IDF1/HOTA gerekir (bkz. Sınırlamalar).

Dosyalar: [`outputs/track_uav0000182_00000_v.json`](outputs/track_uav0000182_00000_v.json), [`outputs/gt_ids_uav0000182_00000_v.json`](outputs/gt_ids_uav0000182_00000_v.json). ID'li tam video `outputs/track_uav0000182_00000_v.mp4` (H.264, ~17 MB) git'e dahil edilmedi, `track.py` ile yeniden üretilir.

## Proje yapısı

```
drone-yolo/
├── common.py               # sınıf adları, veri YAML'ı yazıcı, donanım bilgisi (yeniden kullanılabilir)
├── prepare_data.py         # VisDrone indir + YOLO formatına çevir (--root ile yol ayarlanabilir)
├── train.py                # eğitim + val değerlendirmesi -> results/<ad>/metrics.json
├── track.py                # YOLO + ByteTrack -> ID'li video, GIF, sınıf başına sayım
├── get_sample_sequence.py  # takip demosu için VisDrone-MOT val sekansı (scene_id ile)
├── count_gt_ids.py         # sekanstaki gerçek (anotasyon) benzersiz nesne sayısı
├── train_colab.ipynb       # Colab'da tam/uzun eğitim
├── configs/visdrone.yaml   # prepare_data.py tarafından üretilir
├── results/                # ölçülen metrikler (JSON/CSV/MD)
├── outputs/                # takip çıktısı (json; tam mp4/gif git dışı)
└── assets/                 # README görselleri
```

## Nasıl çalıştırılır

Windows + NVIDIA GPU için (PowerShell). Linux/macOS'ta `.venv\Scripts\python.exe` yerine `.venv/bin/python` kullanın.

```powershell
# 1) Sanal ortam ve paketler (Python 3.10–3.12)
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2) Veri: ~1,8 GB indirir (train ~1,4 GB, val ~78 MB, test-dev ~297 MB)
.\.venv\Scripts\python.exe prepare_data.py                      # varsayılan: .\datasets\VisDrone
# .\.venv\Scripts\python.exe prepare_data.py --root D:\veri\VisDrone   # başka bir yere

# 3) Eğitim + ölçüm
.\.venv\Scripts\python.exe train.py --model yolo11s.pt --imgsz 640 --epochs 50 --batch 16 --workers 2   # bu README'deki sonuçlar (~72 dk, RTX 4060 Laptop)

# 4) Yalnızca değerlendirme (eğitilmiş ağırlıkla)
.\.venv\Scripts\python.exe train.py --eval-only --weights runs\detect\visdrone_yolo11s_640_e50\weights\best.pt --name visdrone_yolo11s_640_e50

# 5) Takip
.\.venv\Scripts\python.exe get_sample_sequence.py --scene-id uav0000182_00000_v   # --list ile diğer sahneler
.\.venv\Scripts\python.exe track.py --weights runs\detect\visdrone_yolo11s_640_e50\weights\best.pt --source datasets\samples\uav0000182_00000_v --fps 25
.\.venv\Scripts\python.exe count_gt_ids.py --scene-id uav0000182_00000_v       # GT ile karşılaştırma
# kendi videonuz için: --source video.mp4
```

GPU yoksa `--device cpu` ile çalışır ama eğitim çok yavaş olur. Bu durumda `train_colab.ipynb` defterini Google Colab'da açın.

## Sınırlamalar

- Eğitim **kısa tutuldu**: 50 epoch, 640 px, küçük model (yolo11s). Val mAP50 40. epoch'tan sonra neredeyse düzleşti (0,389 → 0,390). Bu ayarlarda sadece epoch artırmak büyük kazanç getirmez; asıl etkili olacak şeyler daha yüksek giriş çözünürlüğü ve daha büyük model. Ölçülen 0.381 mAP50, VisDrone için yayımlanan daha büyük/uzun eğitimli modellerin altındadır ve onlarla doğrudan karşılaştırılmamalıdır.
- Eğitim 640 px'te yapıldı. VisDrone'daki küçük nesneler için 1024–1536 px giriş ve daha büyük model (yolo11m/l) mAP'i belirgin artırır, ancak 8 GB VRAM'de yavaş. Colab defteri bu ayarlar için hazırlandı.
- Takip için sadece **görsel çıktı ve ID sayısı** üretildi. MOTA/IDF1/HOTA gibi takip metrikleri hesaplanmadı (VisDrone-MOT anotasyonlarıyla `TrackEval` eklenebilir). Yalnızca benzersiz ID sayısı GT ile karşılaştırıldı; bu karşılaştırma izlerin ~3 kat parçalandığını gösteriyor. Ayrıca GT, VisDrone'un "ignored region" alanlarındaki nesneleri içermez. Bu alanlardaki tespitler de takipçi sayısını artırır.
- Hareketli kamera için kamera hareket telafisi (ör. BoT-SORT'taki GMC) kullanılmadı. Hızlı drone dönüşlerinde ID kopabilir.
- Takip demosu kareleri Hugging Face kopyasından alındı (1344×756). Orijinal VisDrone-MOT çözünürlüğünden düşük olabilir. Ayrıca bu kopyadaki dosya adı ekleri sahneyi göstermiyor, bu yüzden kareler `scene_id` ile seçiliyor.
- `pedestrian`/`people` ayrımı bağlama dayalı ve gürültülü. Takip sayımında ikisi "insan" olarak birleştirilerek de raporlanır.
- VisDrone lisansı akademik/araştırma kullanımına yöneliktir.

## Kaynaklar

- Zhu et al., *Detection and Tracking Meet Drones Challenge*, IEEE TPAMI 2021 — VisDrone.
- Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022.
- Ultralytics YOLO11 — https://docs.ultralytics.com
