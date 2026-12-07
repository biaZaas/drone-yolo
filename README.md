# Drone Görüntülerinde İnsan ve Araç Tespiti + Takibi (YOLO11 + ByteTrack, VisDrone)

Havadan (drone) çekilmiş görüntülerde **insan ve araçları tespit eden** ve videoda **her nesneyi kimlik numarasıyla takip eden** bir bilgisayarlı görü projesi. Derin öğrenme tabanlı, CNN mimarili bir nesne tespiti modeli (Ultralytics YOLO11) VisDrone2019-DET üzerinde ince ayar ile eğitildi. Çoklu nesne takibi (MOT) ByteTrack ile yapıldı; ByteTrack ve kamera hareketi telafili BoT-SORT, VisDrone-MOT val'de TrackEval ile (MOTA, IDF1, HOTA) karşılaştırıldı. Model TensorRT FP16'ya aktarılınca doğruluk değişmeden uçtan uca 2–2,6 kat hızlandı (640 px'te 177 FPS).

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
| + 1024 px'te ince ayar (yukarıdaki `best.pt`'den) | 9,43 M | 1024 px | +15 | **0.490** | **0.297** | 0.584 | 0.484 | 8.6 ms/görüntü |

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

### Küçük nesne iyileştirmesi: yeniden eğitmeden yüksek çözünürlük ve SAHI (**ölçülen**)

Aynı `best.pt` (640 px'te eğitilmiş) yeniden eğitilmeden VisDrone2019-DET val'de (548 görüntü) farklı çıkarım ayarlarıyla ölçüldü. Yöntemler: tüm görüntüyü daha büyük girişle çalıştırmak (1024 / 1280 px) ve [SAHI](https://github.com/obss/sahi) ile parçalı çıkarım. SAHI'de görüntü üst üste binen karolara (%20) bölünür, her karo 640 px'te çalıştırılır, tam görüntü tahmini de eklenir ve kutular NMS ile birleştirilir.

| Çıkarım | mAP50 | mAP50-95 | Recall | pedestrian | people | bicycle | ms/görüntü |
|---|---|---|---|---|---|---|---|
| Tam görüntü, 640 px (eğitim çözünürlüğü) | 0,347 | 0,206 | 0,372 | 0,413 | 0,266 | 0,116 | 25,0 |
| Tam görüntü, 1024 px | 0,435 | 0,262 | 0,455 | 0,540 | 0,366 | 0,194 | 27,0 |
| Tam görüntü, 1280 px | 0,449 | **0,271** | 0,480 | 0,567 | 0,383 | 0,209 | 25,8 |
| SAHI, 640 px karo | 0,435 | 0,255 | 0,468 | 0,560 | 0,372 | 0,198 | 187,5 |
| SAHI, 480 px karo | **0,455** | 0,266 | **0,486** | **0,588** | **0,414** | **0,223** | 237,7 |

Küçük sınıf sütunları o sınıfın mAP50 değeridir.

**Yorum:**
- Yeniden eğitmeden yalnızca giriş çözünürlüğünü 640'tan 1024 px'e çıkarmak mAP50'yi 0,347'den **0,435'e** (+%25) taşıdı. En büyük göreli kazanç küçük sınıflarda: `pedestrian` +%31, `people` +%38, `bicycle` +%68.
- En yüksek mAP50 ve recall'u SAHI (480 px karo) verdi, ama 1280 px tam görüntü neredeyse aynı sonuca (mAP50 0,449; mAP50-95'te daha iyi) çok daha hızlı ulaştı. Bu veri setinde görüntüler zaten 1400 px civarında olduğu için tam görüntüyü yüksek çözünürlükte çalıştırmak, karolara bölmenin kazancının çoğunu veriyor.
- SAHI 7–10 kat yavaş (karo sayısı kadar model çağrısı + birleştirme). Bir drone üzerinde gerçek zamanlı kullanım için 1024–1280 px tam görüntü daha mantıklı. SAHI, çok yüksek çözünürlüklü (4K) karelerde ya da çevrimdışı analizde anlamlı.
- Model 640 px'te eğitildiği hâlde büyük girişte iyileşiyor; demek ki 640 px'te küçük nesneler eğitimde de "görünmüyordu". 1024 px'te eğitim bunu daha da artırabilir (bkz. Sınırlamalar).

Ölçüm notları:
- Tüm satırlar aynı değerlendiriciyle ve tahmin (predict) yoluyla ölçüldü ([`eval_small.py`](eval_small.py)): tek etiketli NMS, conf ≥ 0,001, görüntü başına en fazla 300 kutu, Ultralytics'in eşleştirme ve AP kodu. Recall, en iyi F1 noktasındaki ortalamadır.
- Bu yüzden 640 px satırı (0,347) yukarıdaki ana tablodan (0,381) düşüktür: Ultralytics `model.val()` NMS'i **çoklu etiketli** çalıştırır (bir kutu birden çok sınıfla sayılabilir). Değerlendiriciyi doğrulamak için aynı ayarı açınca 640 px'te 0,379 / 0,222 ölçüldü ([`full640_multilabel_check`](results/small_objects/full640_multilabel_check/metrics.json)), `model.val()` ile neredeyse aynı. Tablodaki tek etiketli ayar, modelin gerçek kullanımdaki davranışını yansıtır.
- `ms/görüntü`: batch 1, dosya okuma + ön işleme + çıkarım + son işleme dahil uçtan uca medyan (ilk 10 görüntü ısınma). Tam görüntü modlarında süre JPEG okuma ve ön işlemeye takıldığı için 640–1280 px arasında neredeyse değişmiyor. Saf model süresi için bkz. ana tablo (640 px'te 3,7 ms).
- SAHI çıktısı da görüntü başına 300 kutuyla sınırlandı (diğer satırlarla aynı); çok kalabalık karelerde bu, SAHI'nin recall'unu biraz kısabilir.

Ham sonuçlar: [`results/small_objects/`](results/small_objects/) (her ayar için sınıf bazında `metrics.json`).

### 1024 px'te ince ayar (**ölçülen**)

Yeniden çıkarım denemesi büyük girişin işe yaradığını gösterince, 640 px modeli (`best.pt`) başlangıç alınıp 1024 px'te 15 epoch daha eğitildi: AdamW, lr0 0,0005, 1 epoch ısınma, son 5 epoch mozaik kapalı, batch 6, 2 işçi. Süre **59,6 dk** (RTX 4060 Laptop, GPU belleği ~4,7 GB). Sıfırdan 1024 px eğitimin (50 epoch) yerine bu yol seçildi; 640 px'te öğrenilen ağırlıklar korunup yalnızca yüksek çözünürlüğe uyarlandı.

Ultralytics `model.val()` (ana tabloyla aynı yöntem, çoklu etiketli NMS):

| Model | Giriş | mAP50 | mAP50-95 | Precision | Recall | pedestrian | people | bicycle |
|---|---|---|---|---|---|---|---|---|
| 640 px eğitim (ana model) | 640 | 0,381 | 0,224 | 0,514 | 0,385 | 0,424 | 0,302 | 0,133 |
| + 1024 px ince ayar | 1024 | **0,490** | **0,297** | **0,584** | **0,484** | **0,579** | **0,423** | **0,252** |

mAP50 +%29, mAP50-95 +%33. Bütün sınıflar iyileşti; `bicycle` neredeyse iki katına çıktı (0,133 → 0,252), `car` 0,781 → 0,852. Eğitim döngüsünün kendi son epoch val ölçümü mAP50 0,500 idi; tabloda ayrı ve son değerlendirme (0,490) kullanıldı.

Tek etiketli değerlendiriciyle (yukarıdaki tabloyla doğrudan karşılaştırılabilir):

| Model ve çıkarım | mAP50 | mAP50-95 | Recall | pedestrian | people | bicycle | ms/görüntü |
|---|---|---|---|---|---|---|---|
| 640 px model, 1024 px çıkarım (yeniden eğitimsiz) | 0,435 | 0,262 | 0,455 | 0,540 | 0,366 | 0,194 | 27,0 |
| 1024 px model, 1024 px çıkarım | 0,459 | 0,281 | 0,471 | 0,561 | 0,401 | 0,229 | 21,3 |
| 1024 px model, 1280 px çıkarım | 0,485 | 0,297 | 0,500 | 0,607 | 0,435 | 0,280 | 23,2 |
| 1024 px model + SAHI (768 px karo, 1024 px'te) | **0,516** | **0,313** | **0,536** | **0,654** | **0,477** | **0,307** | 98,6 |

**Yorum:** Yüksek çözünürlükte eğitmek, yalnızca yüksek çözünürlükte çıkarım yapmanın üstüne ek kazanç sağladı. Bu projede ölçülen en iyi sonuç, 1024 px'te ince ayar yapılmış model + SAHI (mAP50 0,516; başlangıçtaki 640 px ayarına göre +%49), ama ~100 ms/görüntü ile gerçek zamanlıdan uzak. Hız/doğruluk dengesi için 1024 px model + 1280 px tam görüntü çıkarım (0,485, ~23 ms) daha uygun.

Ham sonuçlar: [`results/visdrone_yolo11s_1024_ft15/`](results/visdrone_yolo11s_1024_ft15/metrics.json), [`results/small_objects/ft1024_*`](results/small_objects/).

### Hızlandırma: ONNX ve TensorRT FP16 (**ölçülen**)

**Neden önemli:** Drone üzerinde görüntüyü işleyecek bilgisayarlar (ör. NVIDIA Jetson gibi küçük, düşük güçlü kartlar) bu dizüstü GPU'sundan çok daha zayıf olduğu için, modeli aynı doğrulukla birkaç kat hızlı çalıştırmak, uçuş sırasında gerçek zamanlı tespitin mümkün olup olmamasını belirler.

Aynı ağırlıklar ONNX'e ve TensorRT FP16 motoruna dışa aktarıldı ([`export_bench.py`](export_bench.py)). Her biçim aynı val setinde (548 görüntü), aynı giriş boyutunda ve **batch 1** ile ölçüldü (sahada kareler tek tek gelir). Toplam süre = ön işleme + çıkarım + son işleme (NMS); FPS = 1000 / toplam. RTX 4060 Laptop, TensorRT 10.16, ONNX Runtime 1.26 (CUDA).

**1024 px ince ayarlı model, 1024 px giriş:**

| Biçim | mAP50 | mAP50-95 | Çıkarım (ms) | Toplam (ms) | FPS |
|---|---|---|---|---|---|
| PyTorch FP32 | 0,489 | 0,297 | 11,58 | 15,63 | 64 |
| PyTorch FP16 | 0,487 | 0,295 | 12,76 | 16,77 | 60 |
| ONNX Runtime (CUDA, FP32) | 0,488 | 0,297 | 12,36 | 16,69 | 60 |
| **TensorRT FP16** | **0,489** | **0,297** | **3,38** | **7,75** | **129** |

**640 px model, 640 px giriş:**

| Biçim | mAP50 | mAP50-95 | Çıkarım (ms) | Toplam (ms) | FPS |
|---|---|---|---|---|---|
| PyTorch FP32 | 0,379 | 0,222 | 11,56 | 14,42 | 69 |
| PyTorch FP16 | 0,378 | 0,221 | 12,69 | 15,84 | 63 |
| ONNX Runtime (CUDA, FP32) | 0,379 | 0,222 | 7,73 | 10,79 | 93 |
| **TensorRT FP16** | **0,379** | **0,222** | **2,25** | **5,66** | **177** |

- **TensorRT FP16 doğruluğu korudu** (mAP50 farkı ≤ 0,001) ve çıkarım süresini 1024 px'te **3,4 kat**, 640 px'te **5,1 kat** kısalttı. Uçtan uca FPS 64 → 129 ve 69 → 177 (2,0 ve 2,6 kat).
- TensorRT ile toplam sürenin yarıdan fazlası artık modelin kendisi değil, ön işleme ve NMS (~3,4–4,4 ms). Daha fazla hız için bu adımların da GPU'ya taşınması gerekir.
- PyTorch'un çıkarım süresi 640 ve 1024 px'te neredeyse aynı (~11,6 ms). Batch 1'de GPU'nun hesap gücü değil, katman katman çağrı yükü sınırlıyor gibi görünüyor; PyTorch FP16'nın hızlandırmaması da bununla uyumlu. TensorRT katmanları birleştirip bu yükü azaltıyor.
- ONNX Runtime 640 px'te 1,5 kat hızlı, 1024 px'te PyTorch ile aynı. Asıl kazanç TensorRT'de.
- TensorRT motoru oluşturmak ~4 dk sürdü; motor yalnızca aynı GPU + TensorRT sürümünde çalışır, hedef cihazda (ör. Jetson) yeniden oluşturulması gerekir. **Jetson üzerinde ölçüm yapılmadı.**
- Kare giriş (rect=False) kullanıldığı için PyTorch satırları ana tablodan çok az farklı (0,489 / 0,490 ve 0,379 / 0,381).
- Tüm sayılar tek ölçümdür; masaüstünde GPU'yu kullanan başka uygulamalar açıktı, ms değerlerinde küçük oynama beklenir.
- ONNX Runtime 1.32 (PyPI'daki son sürüm) CUDA 13 ile derlenmiş; bu ortamda (CUDA 12.8) GPU'yu kullanamayıp CPU'ya düştü. Bu yüzden 1.26.0 kullanıldı.

Ham sonuçlar: [`results/speed/`](results/speed/).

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

### Takip metrikleri: ByteTrack ve BoT-SORT + GMC (TrackEval, **ölçülen**)

Aynı tespit modeli (`best.pt`, 640 px, tespit skoru ≥ 0,1) ile iki takipçi, VisDrone2019-MOT val'deki 4 sekansta (toplam 1055 kare) çalıştırıldı ve resmi [TrackEval](https://github.com/JonathonLuiten/TrackEval) koduyla puanlandı. İki takipçinin eşikleri aynı ([`trackers/`](trackers/)); BoT-SORT'ta kamera hareketi telafisi (GMC, seyrek optik akış) açık, ReID kapalı.

| Sekans | Kare | Takipçi | MOTA | IDF1 | HOTA | IDSW | ms/kare |
|---|---|---|---|---|---|---|---|
| uav0000137_00458_v | 233 | ByteTrack | 38,6 | 58,7 | 48,7 | 248 | 51,1 |
| | | BoT-SORT + GMC | 39,1 | 67,5 | 55,7 | 82 | 91,1 |
| uav0000182_00000_v | 363 | ByteTrack | 28,1 | 55,6 | 43,7 | 111 | 28,8 |
| | | BoT-SORT + GMC | 24,6 | 61,4 | 46,7 | 80 | 40,4 |
| uav0000305_00000_v | 184 | ByteTrack | 44,9 | 72,2 | 56,6 | 47 | 40,8 |
| | | BoT-SORT + GMC | 52,6 | 74,5 | 60,9 | 29 | 48,0 |
| uav0000339_00001_v | 275 | ByteTrack | 41,2 | 47,2 | 42,3 | 117 | 30,5 |
| | | BoT-SORT + GMC | 43,3 | 66,5 | 54,4 | 58 | 48,1 |
| **Toplam (4 sekans)** | 1055 | ByteTrack | 37,2 | 57,7 | 47,5 | 523 | – |
| | | **BoT-SORT + GMC** | **38,1** | **66,6** | **53,9** | **249** | – |

Toplamda takipçilerin ürettiği kimlik sayısı: ByteTrack 1092, BoT-SORT + GMC 929 (GT'de 248 nesne). Yanlış pozitif / kaçırılan kutu: ByteTrack 9821 / 9779, BoT-SORT + GMC 11.788 / 7807.

**Yorum:**
- Kamera hareketi telafisi kimlik korumayı belirgin iyileştirdi: kimlik değişimi (IDSW) 523'ten **249'a** indi (%52 azalma), IDF1 57,7 → **66,6**, HOTA 47,5 → **53,9**. İyileşme dört sekansın hepsinde görülüyor; en büyük fark drone'un hareket ettiği `uav0000339` sekansında (IDF1 +19,3).
- MOTA neredeyse değişmedi (37,2 → 38,1). MOTA'ya tespit hataları (FP/FN) hâkim, ve BoT-SORT izleri daha uzun yaşattığı için hem kaçırılan kutu azaldı hem de yanlış pozitif arttı. `uav0000182` sekansında bu yüzden MOTA düştü (28,1 → 24,6), IDF1 ise yine yükseldi.
- Darboğaz takipçi değil tespit: kimlik sayısı hâlâ GT'nin ~3,7 katı ve yanlış pozitifler yüksek. Tespit kalitesini artırmak (yüksek çözünürlük, daha büyük model) takip metriklerini de yukarı çeker.
- Bedeli hız: GMC her karede tam çözünürlükte optik akış hesapladığı için kare başı süre ~%20–80 arttı.

Değerlendirme protokolü (VisDrone resmi takip değerlendirmesiyle **birebir aynı değildir**):
- GT: Hugging Face `Voxel51/visdrone-mot` kopyasındaki VisDrone2019-MOT val anotasyonları.
- Sınıflar: VisDrone-MOT değerlendirmesindeki 5 sınıf (`pedestrian, car, van, truck, bus`). Takipçi çıktısından da yalnızca bu sınıflarda tahmin edilen kutular alındı. Eşleştirme sınıftan bağımsız yapıldı, sınıf başına ayrı puan verilmedi.
- "ignored region" alanlarının içinde merkezi kalan GT ve tahmin kutuları atıldı. IoU eşiği 0,5 (CLEAR ve Identity).
- `ms/kare`: kare okuma, tespit ve takip dahil uçtan uca medyan süre (RTX 4060 Laptop). Sekansların çözünürlüğü farklı olduğu için (1344×756 ile 2688×1512 arası) sekanslar arasında doğrudan karşılaştırılmamalı.
- 7 val sekansından 4'ü kullanıldı (en uzun sekans `uav0000268`, 978 kare, dahil değil).

Ham sonuçlar: [`results/tracking/mot_val4_640/metrics.json`](results/tracking/mot_val4_640/metrics.json), [`metrics.md`](results/tracking/mot_val4_640/metrics.md).

## Proje yapısı

```
drone-yolo/
├── common.py               # sınıf adları, veri YAML'ı yazıcı, donanım bilgisi (yeniden kullanılabilir)
├── prepare_data.py         # VisDrone indir + YOLO formatına çevir (--root ile yol ayarlanabilir)
├── train.py                # eğitim + val değerlendirmesi -> results/<ad>/metrics.json
├── track.py                # YOLO + ByteTrack -> ID'li video, GIF, sınıf başına sayım
├── get_sample_sequence.py  # takip demosu için VisDrone-MOT val sekansı (scene_id ile)
├── count_gt_ids.py         # sekanstaki gerçek (anotasyon) benzersiz nesne sayısı
├── eval_tracking.py        # ByteTrack / BoT-SORT+GMC -> TrackEval ile MOTA, IDF1, HOTA, IDSW
├── trackers/               # karşılaştırmada kullanılan takipçi ayarları (YAML)
├── eval_small.py           # yeniden eğitmeden 640/1024/1280 px ve SAHI karşılaştırması (küçük nesne)
├── export_bench.py         # ONNX ve TensorRT FP16 dışa aktarma, mAP50 + FPS karşılaştırması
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

# 6) Takip metrikleri (TrackEval tools\ altına klonlanır; scipy gerekir)
git clone https://github.com/JonathonLuiten/TrackEval.git tools\TrackEval
.\.venv\Scripts\python.exe -m pip install scipy
foreach ($s in "uav0000137_00458_v","uav0000305_00000_v","uav0000339_00001_v") { .\.venv\Scripts\python.exe get_sample_sequence.py --scene-id $s }
.\.venv\Scripts\python.exe eval_tracking.py --weights runs\detect\visdrone_yolo11s_640_e50\weights\best.pt --scenes uav0000137_00458_v uav0000182_00000_v uav0000305_00000_v uav0000339_00001_v --name mot_val4_640

# 7) Küçük nesne: yeniden eğitmeden yüksek çözünürlük ve SAHI
.\.venv\Scripts\python.exe -m pip install sahi
.\.venv\Scripts\python.exe eval_small.py --mode full --imgsz 1024 --name full1024
.\.venv\Scripts\python.exe eval_small.py --mode sahi --imgsz 640 --slice 480 --overlap 0.2 --name sahi_slice480

# 8) 1024 px ince ayar (~60 dk) ve değerlendirme
.\.venv\Scripts\python.exe train.py --model runs\detect\visdrone_yolo11s_640_e50\weights\best.pt --imgsz 1024 --epochs 15 --batch 6 --workers 2 --optimizer AdamW --lr0 0.0005 --warmup-epochs 1 --close-mosaic 5 --name visdrone_yolo11s_1024_ft15
.\.venv\Scripts\python.exe eval_small.py --weights runs\detect\visdrone_yolo11s_1024_ft15\weights\best.pt --mode sahi --imgsz 1024 --slice 768 --overlap 0.2 --name ft1024_sahi768

# 9) ONNX / TensorRT FP16 hız karşılaştırması (TensorRT ~2,2 GB; motor ~4 dk'da oluşturulur)
.\.venv\Scripts\python.exe -m pip install onnx onnxslim onnxruntime-gpu==1.26.0
.\.venv\Scripts\python.exe -m pip install tensorrt-cu12==10.16.1.11 --extra-index-url https://pypi.nvidia.com
.\.venv\Scripts\python.exe export_bench.py --weights runs\detect\visdrone_yolo11s_1024_ft15\weights\best.pt --imgsz 1024 --name yolo11s_1024
.\.venv\Scripts\python.exe export_bench.py --weights runs\detect\visdrone_yolo11s_640_e50\weights\best.pt --imgsz 640 --name yolo11s_640
```

GPU yoksa `--device cpu` ile çalışır ama eğitim çok yavaş olur. Bu durumda `train_colab.ipynb` defterini Google Colab'da açın.

## Sınırlamalar

- Eğitim **kısa tutuldu**: 50 epoch, 640 px, küçük model (yolo11s). Val mAP50 40. epoch'tan sonra neredeyse düzleşti (0,389 → 0,390). Bu ayarlarda sadece epoch artırmak büyük kazanç getirmez; asıl etkili olacak şeyler daha yüksek giriş çözünürlüğü ve daha büyük model. Ölçülen 0.381 mAP50, VisDrone için yayımlanan daha büyük/uzun eğitimli modellerin altındadır ve onlarla doğrudan karşılaştırılmamalıdır.
- 1024 px modeli sıfırdan değil, 640 px modelden 15 epoch'luk ince ayarla elde edildi. Sıfırdan 1024 px (ya da 1280 px) eğitim, daha büyük model (yolo11m/l) ve uzun eğitim bu sonuçları muhtemelen daha da artırır ama denenmedi. Colab defteri bu ayarlar için hazırlandı.
- Takip metrikleri (MOTA/IDF1/HOTA) 7 val sekansından 4'ünde, sınıftan bağımsız ve 5 sınıfla hesaplandı; resmi VisDrone-MOT protokolüyle birebir aynı değil (ayrıntı yukarıda). Demo sayımındaki (benzersiz ID) karşılaştırmada ise "ignored region" alanları ayıklanmadı. Bu alanlardaki tespitler orada takipçi sayısını artırır.
- BoT-SORT yalnızca GMC ile denendi; görünüm tabanlı ReID kapalı. ReID, kimlik korumayı daha da iyileştirebilir ama ek model ve süre gerektirir.
- Takip demosu kareleri Hugging Face kopyasından alındı (1344×756). Orijinal VisDrone-MOT çözünürlüğünden düşük olabilir. Ayrıca bu kopyadaki dosya adı ekleri sahneyi göstermiyor, bu yüzden kareler `scene_id` ile seçiliyor.
- `pedestrian`/`people` ayrımı bağlama dayalı ve gürültülü. Takip sayımında ikisi "insan" olarak birleştirilerek de raporlanır.
- VisDrone lisansı akademik/araştırma kullanımına yöneliktir.

## Kaynaklar

- Zhu et al., *Detection and Tracking Meet Drones Challenge*, IEEE TPAMI 2021 — VisDrone.
- Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022.
- Aharon et al., *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*, arXiv 2206.14651, 2022.
- Luiten et al., *HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking*, IJCV 2021 (TrackEval).
- Ultralytics YOLO11 — https://docs.ultralytics.com
