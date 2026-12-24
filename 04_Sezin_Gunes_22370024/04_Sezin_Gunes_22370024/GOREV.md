# Sezin Güneş — 22370024

## Ara rapordaki sorumluluk

- Ortak afet/bağımlılık etkisinin incelenmesi
- Bireysel bağımsızlık varsayımı sapmasının ölçülmesi
- Stres şokları ve yüzde 99 kuyruk örneklem belirsizliği

## Bu klasördeki teslimler

- `HD03_analiz.py`: ortak olay ve bootstrap hesaplama kodu
- `ortak_olay_ozeti.csv`: ortak olay yoğunlaşması ölçüleri
- `bootstrap_guven_araligi.csv`: P99 ve beklenen maliyet güven aralıkları
- `validation.json`: hesap doğrulama özeti

## Kontrol noktaları

- Olay anahtarlarının senaryo içinde doğru kullanılması
- Geniş afet senaryo sayısı
- 5000 yeniden örneklemli bootstrap tekrarlanabilirliği
- P99 belirsizliğinin sınırlı örneklem nedeniyle açıklanması
