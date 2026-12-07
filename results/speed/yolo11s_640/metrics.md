# Hız karşılaştırması: yolo11s_640 (imgsz 640, batch 1, val)

| Biçim | mAP50 | mAP50-95 | Çıkarım ms | Toplam ms | FPS (uçtan uca) |
|---|---|---|---|---|---|
| PyTorch FP32 | 0.379 | 0.222 | 11.56 | 14.42 | 69 |
| PyTorch FP16 | 0.378 | 0.221 | 12.69 | 15.84 | 63 |
| ONNX Runtime (CUDA, FP32) | 0.379 | 0.222 | 7.73 | 10.79 | 93 |
| TensorRT FP16 | 0.379 | 0.222 | 2.25 | 5.66 | 177 |
