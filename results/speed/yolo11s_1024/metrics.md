# Hız karşılaştırması: yolo11s_1024 (imgsz 1024, batch 1, val)

| Biçim | mAP50 | mAP50-95 | Çıkarım ms | Toplam ms | FPS (uçtan uca) |
|---|---|---|---|---|---|
| PyTorch FP32 | 0.489 | 0.297 | 11.58 | 15.63 | 64 |
| PyTorch FP16 | 0.487 | 0.295 | 12.76 | 16.77 | 60 |
| ONNX Runtime (CUDA, FP32) | 0.488 | 0.297 | 12.36 | 16.69 | 60 |
| TensorRT FP16 | 0.489 | 0.297 | 3.38 | 7.75 | 129 |
