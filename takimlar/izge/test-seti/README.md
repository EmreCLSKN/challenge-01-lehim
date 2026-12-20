# Jüri test kümesi

Bu test, hayvanın konumu bilindiğinde modelin duruşu ne kadar iyi ayırt ettiğini ölçer. Her girdi, tek bir hayvanın bulunduğu bölgeden alınmış 80 × 80 piksellik gri tonlu bir PNG görüntüsüdür.

| Sınıf sırası | `siniflar.txt` içindeki ad | Duruş | Görüntü sayısı |
|---:|---|---|---:|
| 0 | `ayakta` | Ayakta | 278 |
| 1 | `yatiyor` | Yatıyor | 222 |

Veriyi kayıt oturumlarına göre ayırdık ve tekrarları eledik. Kaynak veri kümesinde işaretlenmiş kutuları kırpıp gri tonlara dönüştürdük. Sınıfları kaynaktaki etiketlerden aldık. Test için ayrılan 979 kırpımdan 500'ünü, modeli puanlamadan önce 17 tohum değeriyle oluşturduğumuz sabit özet sıralamasına göre seçtik. Bu örneklerde hayvan bulma ve kimlik takibi değerlendirilmez.

**Kaynak ve lisans.** Nilmini Pusweli (2026), [Dataset for “A Computer Vision - based system for dairy cow behaviour monitoring in a barn environment”](https://doi.org/10.5281/zenodo.20426189), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Uyarlanan görüntüler de aynı lisans kapsamındadır.
