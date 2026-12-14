# Dropout Bir CNN'e Ne Zaman Yardım Eder?

Fashion-MNIST üzerinde küçük bir CNN'de dropout'un **konumunun** (konvolüsyon katmanları sonrası / dense katman sonrası) ve **oranının** (%20, %30, %50) test başarısına ve aşırı öğrenmeye (eğitim–test farkı) etkisini inceleyen deney. Her ayar 3 farklı tohum (17, 42, 91) ile çalıştırılıp ortalaması alınmıştır.

## Sonuçlar (3 tohum ortalaması)

| Ayar | Test doğruluğu (%) | Eğitim–test farkı (puan) |
|---|---|---|
| Dropout yok | 90.24 ± 0.10 | 2.57 |
| Conv sonrası %20 | 90.27 ± 0.33 | 2.35 |
| Conv sonrası %30 | 90.35 ± 0.22 | 2.20 |
| Conv sonrası %50 | 90.08 ± 0.18 | 1.90 |
| Dense sonrası %20 | **90.43** ± 0.17 | 2.40 |
| Dense sonrası %30 | 90.23 ± 0.03 | 2.24 |
| Dense sonrası %50 | 89.79 ± 0.11 | **1.71** |

**Özet:** Dropout oranı arttıkça eğitim–test farkı (aşırı öğrenme) düzenli olarak azalıyor; ancak test doğruluğundaki değişim küçük (±0.5 puan). Ilımlı oranlar (%20–30) doğruluğu az da olsa artırırken, %50 doğruluğu düşürüyor.

## Klasörler

- `1_Sunum/` — sunum (PPTX + PDF)
- `2_Notebook/Fashion_MNIST_Dropout.ipynb` — deneylerin tamamı
- `3_Sonuclar/` — deney tabloları (CSV) ve grafikler
- `4_Kod/` — notebook'u üreten, çalıştıran ve doğrulayan yardımcı scriptler
- `5_Proje_Onerisi/` — proje öneri formu
