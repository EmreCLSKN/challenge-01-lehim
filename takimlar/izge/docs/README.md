# O1 işlemcisinde uçtan uca performans

<a id="o1-cpu-performance"></a>

G5 kaydını yeniden oynatırken 12 farklı girdiyle 42 işlem adımı planladık. Ölçüm, görüntünün alınmasından olay kararına kadar mevcut işlem hattının tamamını ve model çıkarımlarını kapsıyor.

| İş parçacığı sayısı (dedektör / video çözücü) | P50 (ms) | P95 (ms) | P99 (ms) | Kare/sn (FPS) | 500 ms içinde tamamlanan |
|---|---:|---:|---:|---:|---:|
| 3 / 2 | 3601.29 | 3644.07 | 3858.37 | 0.277 | 0/42 |
| 4 / 4 | 2821.02 | 2860.87 | 3230.85 | 0.352 | 0/42 |

**4 / 4 ayarında sürenin en büyük bölümünü YOLOX-S aldı.** Üç modelin toplam çıkarım süresinin ortancası 2516,10 ms, YOLOX-S çıkarımının ortancası 2398,12 ms idi. Ayrı bir 900 saniyelik akışta planlanan 1.800 adımdan 306’sı çalıştı, 1.494’ü atlandı. Bu deneyde 2 Hz hedefine ulaşılamadı.

Başka bir kartta YOLOX-M INT8 modelinin 340 düğümü tek bir alt çizgeye atandı. Süreçler arası iletişim (IPC) çıkarımdan önce kesildiği için TIDL ile hız kazanımı ölçülemedi.

Yalnızca Wave5 ile video çözme aşamasını ölçtüğümüzde ön ısıtma sayesinde zamanında tamamlanan adım sayısı 42 adımda 40’tan 42’ye çıktı. Ön ısıtma, başlangıç süresine 435,66 ms ekledi.

![G5 kaydında A0 işlem hattının O1 işlemcisinde ölçülen gecikme yüzdelikleri](cpu_latency.svg)

*Şekil, dedektöre üç ve video çözücüye iki iş parçacığı ayrıldığında uçtan uca gecikmenin nasıl dağıldığını gösteriyor. Bu ayarda ortanca gecikme bile deneyin süre hedefini aşıyor.*
