# Yapılacaklar (son teslim: 20 Aralık 2026 23.59)

- [ ] Gerçek fotoğraflar: ışık kutusunda çekim, dosya adı `<sinif>-<nesneid>_<n>.jpg`
- [ ] `training/bolme.py` ile nesne-grubu bölme; yakın-kopya raporu temiz
- [ ] Test seti kilitle: `test-seti/goruntuler/<sinif>/` (küçük harf/rakam/-/_ dosya adları, <=500 örnek, eğitimden ayrı nesneler)
- [ ] MobileNetV2 eğitimi (`training/` altına betik), ONNX dışa aktarma
- [ ] TIDL int8 PTQ derlemesi -> `model/artifacts/`; model `model/model.onnx` (100 MB üstüyse HuggingFace + `model/indir.txt` + SHA256)
- [ ] `model/esik.json`: sıcaklık T ve enerji eşiği kalibrasyonu (doğrulama setinde)
- [ ] Kartta `sudo python3 olcum/calistir.py --takim <game-of-stones>`; TIDL sağlayıcısı kullanıldığını (`tidl_kullanildi`=1) doğrula
- [ ] README'deki `TODO:` sayılarını doldur; düzenek fotoğrafı `docs/duzenek.jpg`
- [ ] Canlı demo (`src/canli.py` TODO'ları), 30-90 sn kesintisiz video, YouTube bağlantısı README'ye
- [ ] README'ye üye GitHub kullanıcı adları (kişisel veri kuralı: ad soyad yazma)
- [ ] `python3 olcum/kontrol.py --takim <game-of-stones>` hatasız
- [ ] Takım adı belli olunca yeniden adlandır (tek komut):
      `git mv takimlar/game-of-stones takimlar/<yeni-ad> && sed -i 's/game-of-stones/<yeni-ad>/g' takimlar/<yeni-ad>/LICENSE takimlar/<yeni-ad>/README.md`
- [ ] Fork'a geç: `git remote set-url origin https://github.com/<kullanici>/<fork>.git`, Actions'ı etkinleştir, başvuru formu
