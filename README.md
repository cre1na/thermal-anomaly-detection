# Anomaly Detection (Fire/People) in Thermal Camera Images
İSTÜN – Görüntü İşleme Dersi Final Projesi · **Deep Learning kullanılmamıştır.**

| Üye | No | Dosya |
|---|---|---|
| Cansu Ergün | 240610010 | `src/preprocessing.py` (Modül 1), `src/temporal.py` (Modül 3) |
| Asya Fıçıcı | 240610016 | `src/features.py` (Modül 2) |
| İlknur Armutoğlu | 240610045 | `src/evaluation.py` (Modül 4 + metrikler) |

## Kurulum
```powershell
pip install -r requirements.txt
```

## Klasör yapısı
```
proje/
├── main_pipeline.ipynb        # ortak notebook (proje kökünden açın)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py       # CLAHE, Otsu, Multi-Otsu, yükleme, sentetik veri
│   ├── temporal.py            # absdiff, motion history, ensemble
│   ├── features.py            # morfoloji, CCA, kontur, Fire/Human kuralları, bbox çizimi
│   └── evaluation.py          # IoU/P/R/F1, FPS, AlarmPanel, alerts.csv
├── data/
│   ├── fire-samples/          # FLIR / Kaggle yangın görüntüleri (640x512)
│   │   └── masks/             # (opsiyonel) aynı dosya adıyla GT maskeleri
│   └── pedestrian-seq/        # OSU kareleri (doğrudan veya 00001/ gibi alt klasörde)
│                              # + groundTruth.txt (varsa otomatik okunur)
└── outputs/
    ├── figures/               # notebook'un kaydettiği tüm figürler
    ├── logs/alerts.csv        # alarm kayıtları
    ├── metrics_comparison.csv # Pipeline A vs B tablosu
    └── alarm_demo.mp4         # sunumda gösterilecek demo video
```

## Çalıştırma
1. Veri setlerini `data/` altına koyun. **Klasörler boşsa notebook sentetik termal veriyle çalışır** (sonuçlar yalnızca demo amaçlıdır).
2. Jupyter'i proje kökünde açın ve `main_pipeline.ipynb` içinde **Kernel → Restart & Run All** yapın.
3. OSU kutuları yanlış yerde görünürse `parse_osu_groundtruth(..., box_format="xyxy")` deneyin.
4. Eşikler: notebook'taki `CFG` sözlüğü ve `src/features.py` içindeki `ClassificationRules`.
