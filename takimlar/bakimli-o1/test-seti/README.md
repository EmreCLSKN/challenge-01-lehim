# test-seti/

Bu klasör, Jüri Heyeti değerlendirmesi için tamamen eğitim dışı bırakılmış **3 HP (1730 RPM)** motor yüküne ait ham 1B titreşim pencerelerini (`.npy`, 2048 örnek, float32) içerir.

- Eğitimde yalnızca **0 HP (1797 RPM)**, **1 HP (1772 RPM)** ve **2 HP (1750 RPM)** kayıtları kullanılmıştır.
- `ornekler/` altında her biri 100 örtüşmesiz pencereden oluşan 4 sınıf vardır (toplam 400 örnek):
  - `normal`
  - `ic_bilezik`
  - `dis_bilezik`
  - `bilya`
- Hiçbir kişisel veri içermez; kaynak: Case Western Reserve University (CWRU) Bearing Dataset.
