# Yapılacaklar — Game of Stones (Faz 1)

Bu klasördeki planlama ve teslim belgeleri `docs/` altında tutulur:

- **Görev listesi ve iş yükü:** [docs/GOREVLER.md](docs/GOREVLER.md) (makine okunur sürüm: [docs/gorevler.json](docs/gorevler.json))
- **Teslim kontrol listesi (20 Aralık 2026, iç hedef 12.00 / resmi 23.59):** [docs/KONTROL-LISTESI.md](docs/KONTROL-LISTESI.md)

## Çalışma kuralları

1. **Görev başına tek dal:** Her görev için `gorev/G-xx-kisa-ad` biçiminde kısa ömürlü bir dal açılır; `main` dalına doğrudan push yapılmaz.
2. **İncelemeli PR:** `main` dalına her değişiklik Pull Request ile açılır, en az bir başka rol tarafından incelenir ve `python3 olcum/kontrol.py --takim game-of-stones` 0 hata vermeden birleştirilmez.
3. **Klasör sınırı:** `takimlar/game-of-stones/` dışındaki hiçbir dosya değiştirilmez.

## Görev panosu

Güncel durum (ne bitti, ne hemen başlanabilir, kim neyi bekliyor): https://ebubekirrcihangirr6060.github.io/game-of-stones-pano/
Pano issue durumlarından 10 dakikada bir otomatik güncellenir. Görevi bitirince ilgili issue'yu kapat.
