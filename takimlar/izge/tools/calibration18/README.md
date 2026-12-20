# Barn-v1 için kör kalibrasyon

Eşleşmeyen veya üzerinde uzlaşılamayan kutuları eğitim dışında tutun. Her iki etiketleme sürümünü de saklayın. Atlanan bir kutuyu arka plan örneği olarak kullanmayın.

| Kalibrasyon | İlk etiketleme | Kör etiketleme | Eşleşme | Tüm işaretler aynı | Yalnız ilk | Yalnız kör |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 19 | 16 | 14 | 0 | 3 |
| 2 | 8 | 11 | 8 | 7 | 0 | 3 |
| 3 | 27 | 26 | 24 | 23 | 3 | 2 |
| 4 | 12 | 14 | 11 | 11 | 1 | 3 |

Dördüncü kontrolde eşleşen 11 çiftin tamamında üç işaret de aynıydı. İlk etiketlemedeki 12 kutudan biri, kesişimin birleşime oranı (IoU) için belirlenen 0,50 eşiğinde eşleşmedi. Bu yüzden karenin tamamı eğitime alınmadı. O kutuyu eğitim dışında bırakmak, ilk hesabın paydasını değiştirmez.

Dört kontrolde eşleşen 59 çiftin 55’inde tüm işaretler aynıydı. Yalnız ilk etiketlemede bulunan 4 kutu ile yalnız kör etiketlemede bulunan 11 kutu ayrıca incelenmeli. İki etiketleme de insan tarafından doğrulanmış referans olarak kullanılamaz. Doğruluk ve duyarlılık ölçülmedi. Kalibrasyondan üretim kümesine hiçbir kare eklenmedi.

Deponun kök dizininde `python3 takimlar/izge/tools/calibration18/verify.py` komutunu çalıştırın. Satırlarda sırasıyla kontrol numarası, ilk ve kör etiketlemedeki kutu sayıları, eşleşme sayısı, tam uzlaşma sayısı ve üretim kümesine eklenen kare sayısı tutulur. Özet, toplam eşleşmeyi, uzlaşılan ve ayrışan çiftleri ve her iki etiketlemede yalnız o sürümde görülen kutuları sayar. Testler hesapları ve yinelenen kimlikleri denetler. Kutuların geometrik eşleşmesini yeniden hesaplamaz.
