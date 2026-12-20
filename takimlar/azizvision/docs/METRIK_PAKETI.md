# AzizVision metrik paketi

Otomatik uretildi: `src/metrik_paketi.py` (saglayici `TIDLExecutionProvider`, 20 FPS, iz bazli kume bootstrap B=2000). Degerler N-MPJPE (govde boyuna gore normalize ortalama eklem hatasi, dusuk daha iyi); koseli parantez %95 guven araligi. Pencereler `degerlendir.py` ile aynidir (20 kare gecmis, 40 kare gelecek, 5 kare adim).

## Tum test seti (118 pencere, 30 yaya izi)

| Yontem | @0.5 s | @1.0 s | @2.0 s |
|---|---:|---:|---:|
| Son kare tutma | 0.799 [0.623, 0.998] | 1.579 [1.208, 1.978] | 3.271 [2.519, 4.000] |
| Sabit hiz (CV) | 0.322 [0.286, 0.363] | 0.564 [0.441, 0.688] | 1.374 [0.972, 1.831] |
| Sabit ivme (CA) | 0.628 [0.508, 0.745] | 1.674 [1.257, 2.072] | 5.566 [4.157, 6.900] |
| Singer Kalman | 0.300 [0.267, 0.335] | 0.523 [0.408, 0.636] | 1.319 [0.936, 1.743] |
| Yalniz DCT-MLP | 0.789 [0.609, 0.997] | 1.589 [1.215, 1.993] | 3.294 [2.531, 4.032] |
| AzizVision hibrit | 0.248 [0.214, 0.285] | 0.475 [0.384, 0.571] | 1.257 [0.941, 1.605] |
| **Hibrit - Kalman (eslesmis)** | -0.052 [-0.069, -0.031] hibrit daha iyi | -0.048 [-0.101, +0.015] ayirt edilemez | -0.062 [-0.232, +0.138] ayirt edilemez |

## Kaynak kirilimi (@1.0 s)

| Kaynak | Pencere / iz | Son kare | Sabit hiz | Kalman | Hibrit | Hibrit - Kalman |
|---|---:|---:|---:|---:|---:|---|
| jaad_gercek | 88 / 24 | 1.776 [1.318, 2.246] | 0.657 [0.546, 0.777] | 0.597 [0.493, 0.713] | 0.508 [0.421, 0.613] | -0.089 [-0.139, -0.025] hibrit daha iyi |
| sentetik | 30 / 6 | 1.000 [0.816, 1.196] | 0.292 [0.101, 0.487] | 0.304 [0.098, 0.516] | 0.377 [0.167, 0.633] | +0.074 [+0.008, +0.142] Kalman daha iyi |

## Rejim kirilimi (@0.5 s)

| Rejim | Pencere / iz | Son kare | Sabit hiz | Sabit ivme | Kalman | Hibrit | Hibrit - Kalman |
|---|---:|---:|---:|---:|---:|---:|---|
| Duran (gecmis ve gelecek hareketsiz) (az ornek) | 13 / 3 | 0.162 [0.123, 0.175] | 0.250 [0.231, 0.276] | 0.522 [0.418, 0.833] | 0.208 [0.167, 0.286] | 0.167 [0.132, 0.182] | -0.041 [-0.154, -0.004] hibrit daha iyi |
| Yuruyen (yon sabit) | 89 / 24 | 0.962 [0.797, 1.146] | 0.313 [0.272, 0.361] | 0.613 [0.462, 0.766] | 0.292 [0.259, 0.328] | 0.234 [0.200, 0.276] | -0.058 [-0.076, -0.032] hibrit daha iyi |
| Donen (yon degisimi > 30 derece) (az ornek) | 6 / 4 | 0.548 [0.362, 0.642] | 0.504 [0.372, 0.675] | 0.945 [0.526, 1.711] | 0.454 [0.360, 0.500] | 0.466 [0.293, 0.568] | +0.012 [-0.100, +0.073] ayirt edilemez |
| Kalkan (duruyordu, harekete geciyor) (az ornek) | 5 / 3 | 0.422 [0.372, 0.446] | 0.403 [0.262, 0.452] | 0.857 [0.479, 1.019] | 0.439 [0.355, 0.598] | 0.390 [0.307, 0.497] | -0.049 [-0.101, -0.032] hibrit daha iyi |
| Durma (yuruyordu, duruyor) (az ornek) | 5 / 3 | 0.245 [0.229, 0.269] | 0.378 [0.212, 0.487] | 0.558 [0.375, 0.719] | 0.368 [0.169, 0.485] | 0.298 [0.128, 0.428] | -0.070 [-0.097, -0.041] hibrit daha iyi |

## Rejim kirilimi (@1.0 s)

| Rejim | Pencere / iz | Son kare | Sabit hiz | Sabit ivme | Kalman | Hibrit | Hibrit - Kalman |
|---|---:|---:|---:|---:|---:|---:|---|
| Duran (gecmis ve gelecek hareketsiz) (az ornek) | 13 / 3 | 0.310 [0.268, 0.336] | 0.467 [0.394, 0.632] | 1.452 [1.134, 2.322] | 0.384 [0.285, 0.641] | 0.314 [0.292, 0.351] | -0.069 [-0.290, +0.008] ayirt edilemez |
| Yuruyen (yon sabit) | 89 / 24 | 1.894 [1.539, 2.275] | 0.508 [0.376, 0.635] | 1.606 [1.043, 2.128] | 0.469 [0.353, 0.575] | 0.425 [0.337, 0.524] | -0.044 [-0.098, +0.025] ayirt edilemez |
| Donen (yon degisimi > 30 derece) (az ornek) | 6 / 4 | 1.037 [0.587, 1.340] | 0.983 [0.727, 1.270] | 2.497 [1.324, 4.559] | 0.881 [0.547, 1.024] | 0.986 [0.476, 1.241] | +0.104 [-0.202, +0.286] ayirt edilemez |
| Kalkan (duruyordu, harekete geciyor) (az ornek) | 5 / 3 | 1.184 [0.587, 1.360] | 1.099 [0.341, 1.342] | 2.699 [2.143, 2.997] | 1.189 [0.960, 1.303] | 1.047 [0.731, 1.178] | -0.143 [-0.229, -0.108] hibrit daha iyi |
| Durma (yuruyordu, duruyor) (az ornek) | 5 / 3 | 0.313 [0.269, 0.427] | 0.771 [0.489, 1.092] | 1.457 [1.052, 2.023] | 0.741 [0.384, 1.086] | 0.598 [0.292, 1.048] | -0.143 [-0.282, -0.038] hibrit daha iyi |

## Rejim kirilimi (@2.0 s)

| Rejim | Pencere / iz | Son kare | Sabit hiz | Sabit ivme | Kalman | Hibrit | Hibrit - Kalman |
|---|---:|---:|---:|---:|---:|---:|---|
| Duran (gecmis ve gelecek hareketsiz) (az ornek) | 13 / 3 | 1.233 [0.404, 2.583] | 1.466 [1.061, 2.927] | 4.830 [3.804, 7.518] | 1.362 [0.806, 2.917] | 1.255 [0.723, 2.494] | -0.107 [-0.424, -0.022] hibrit daha iyi |
| Yuruyen (yon sabit) | 89 / 24 | 3.801 [3.109, 4.535] | 1.200 [0.853, 1.556] | 5.392 [3.518, 7.144] | 1.149 [0.834, 1.471] | 1.089 [0.826, 1.398] | -0.060 [-0.242, +0.176] ayirt edilemez |
| Donen (yon degisimi > 30 derece) (az ornek) | 6 / 4 | 1.978 [0.814, 2.650] | 1.894 [1.073, 2.314] | 7.559 [4.036, 14.042] | 1.758 [0.758, 2.110] | 2.208 [1.163, 2.753] | +0.450 [-0.045, +0.697] ayirt edilemez |
| Kalkan (duruyordu, harekete geciyor) (az ornek) | 5 / 3 | 3.539 [0.524, 4.730] | 3.366 [0.209, 4.658] | 9.482 [7.603, 10.208] | 3.494 [1.096, 4.595] | 3.099 [0.557, 4.181] | -0.395 [-0.539, -0.195] hibrit daha iyi |
| Durma (yuruyordu, duruyor) (az ornek) | 5 / 3 | 0.429 [0.269, 0.654] | 1.611 [0.700, 2.415] | 4.273 [2.415, 6.558] | 1.526 [0.496, 2.402] | 1.268 [0.552, 2.287] | -0.258 [-0.558, +0.056] ayirt edilemez |

Rejim tanimi (gercek kok hareketi, govde boyu/sn, esik 0.5): gecmis hiz = son 10 kare, gelecek hiz = ilk 1 sn. Iz sayisi 5'ten az olan satirlarda bootstrap yalniz birkac yayayi yeniden orneklediginden guven araligi guvenilir degildir; bu satirlar egilim gosterir, kanit sayilmaz.
