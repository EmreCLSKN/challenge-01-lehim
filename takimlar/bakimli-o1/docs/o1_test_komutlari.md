# T3 Gemstone O1 Uzaktan / Fiziksel Kart Doğrulama Adımları

Uzaktan erişim veya fiziksel T3 Gemstone O1 kartına bağlandığınızda aşağıdaki adımları sırayla çalıştırın:

```bash
# 1. Repoyu klonlayın
git clone https://github.com/ismailkelemm/challenge-01.git
cd challenge-01

# 2. Ortam, TIDL hızlandırıcısı, ICM-20948 IMU ve LED'leri 2 saniyede kontrol edin
sudo su
source /opt/t3-edgeai-env
python3 takimlar/bakimli-o1/src/ortam_kontrol.py

# 3. Birim testlerini çalıştırın
python3 -m unittest discover -s takimlar/bakimli-o1/src -p "test_*.py" -v

# 4. Resmi Jüri değerlendirme betiği (internetsiz, TIDL hızlandırıcılı)
python3 olcum/calistir.py --takim bakimli-o1

# 5. Yalnız CPU karşılaştırma ölçümü (README tablosu için)
BAKIMLI_SAGLAYICI=cpu python3 olcum/calistir.py --takim bakimli-o1

# 6. Canlı paneli başlatın (demo videosu için)
cd takimlar/bakimli-o1
# Kart üstü ICM-20948 canlı akışı:
python3 src/canli_panel.py --kaynak imu --saglayici tidl --port 8080
# Alternatif: 4 sınıfın tamamını dönüşümlü gösteren 3 HP akışı:
# python3 src/canli_panel.py --kaynak test-akisi --saglayici tidl --port 8080 --aralik-sn 2.0
```
