# O1 üzerinde A0 ölçümü

15 Aralık 2026 tarihinde AM67A üzerinde alınmış CPU ölçümü. HEVC kaynak 2560×1440 ve 25 kare/sn. Açık prova klibinin 525 karesinden 2 Hz sıklıkla 42 hedef belirlendi. 12 farklı görüntü bulundu. Tekrarlar bağımsız doğruluk örnekleri sayılmadı.

İlk üç ısınma çağrısı hariç tutuldu. Aynı sıradaki 42 kare, gecikme olsa da atlanmadan işlendi. YOLOX-S ve HEVC için iş parçacığı sayıları birlikte değişti. Bu yüzden fark yalnızca bir aşamaya atfedilemez.

| A0, YOLOX / HEVC iş parçacığı | P50 (ms) | P95 (ms) | P99 (ms) | Etkin kare/sn | ≤500 ms |
|---|---:|---:|---:|---:|---:|
| 3 / 2 | 3.601,29 | 3.644,07 | 3.858,37 | 0,277 | 0/42 |
| 4 / 4 | 2.821,02 | 2.860,87 | 3.230,85 | 0,352 | 0/42 |

P95 783,20 ms azaldı. 500 ms hedefi yine aşıldı. 4 / 4 düzeninde yalnız YOLOX-S çıkarımının P50 süresi 2.398,12 ms. Üç modelin toplam çıkarım P50 süresi 2.516,10 ms. Uçtan uca ölçüm kare edinimi öncesinden olay mantığının bitimine kadar uzanır. Tek kare komutu yalnız model yolunu içerir.

**900 saniyelik akış** · 4 / 4 düzeninde 1.800 hedeften 306’sı işlendi, 1.494’ü atlandı. Sıralı koşudaki 42/42 işleme, canlı akışın tüm hedefleri zamanında karşıladığı anlamına gelmez.

**Hızlandırma sınırı** · Ayrı bir kart oturumunda YOLOX-M INT8 için 340 düğüm tek alt grafa atandı. İlk çıkarım öncesinde IPC başlatması durdu. Gerçek TIDL yürütme süresi ve çift çekirdek kazancı ölçülmedi. Ayrı Wave5 çözme deneyinde ön akış, 500 ms içindeki hedefleri 40/42’den 42/42’ye çıkardı. Başlangıç maliyeti 435,66 ms arttı. Bu değerler yalnız video çözmeye aittir.
