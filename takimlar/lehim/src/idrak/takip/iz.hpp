#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace takip {

struct Kutu {
    int sinif;
    float skor, x1, y1, x2, y2;
};

// Her video akışı için bir örnek. Kutular sabit bir görüntü ölçeğinde olmalı.
class Izleyici {
    // Merkez x, merkez y, genişlik ve yükseklik için bağımsız 2×2 Kalman
    // filtreleri. Konum ve hız kovaryansının yalnızca üst üçgeni saklanır.
    struct Eksen {
        double x, v, pxx, pxv, pvv;

        Eksen(double konum, double boy)
            : x(konum), v(0), pxx(0.01*boy*boy), pxv(0), pvv(0.0625*boy*boy) {}

        void kestir(double dt, double boy) {
            // Sabit hız ve bir adım boyunca sabit rastgele ivme.
            const double q = 0.0004*boy*boy, t = dt*dt*0.5;
            x += dt*v;
            pxx += 2*dt*pxv + dt*dt*pvv + t*t*q;
            pxv += dt*pvv + t*dt*q;
            pvv += dt*dt*q;
        }

        void duzelt(double olcum, double boy) {
            const double r = 0.0049*boy*boy;
            const double s = pxx+r, hata = olcum-x;
            x += (pxx/s)*hata;
            v += (pxv/s)*hata;
            pvv -= pxv*pxv/s;
            pxx *= r/s;
            pxv *= r/s;
        }
    };

    struct Iz {
        int id, sinif;
        double yas = 0;  // Son eşleşmeden beri geçen kare süresi.
        Eksen x, y, w, h;

        Iz(int no, const Kutu &k)
            : id(no), sinif(k.sinif),
              x((k.x1+k.x2)/2, k.x2-k.x1), y((k.y1+k.y2)/2, k.y2-k.y1),
              w(k.x2-k.x1, k.x2-k.x1), h(k.y2-k.y1, k.y2-k.y1) {}

        void kestir(double dt) {
            x.kestir(dt, w.x);
            y.kestir(dt, h.x);
            w.kestir(dt, w.x);
            h.kestir(dt, h.x);
            w.x = std::max(1., w.x);
            h.x = std::max(1., h.x);
        }

        void duzelt(const Kutu &k) {
            x.duzelt((k.x1+k.x2)/2, w.x);
            y.duzelt((k.y1+k.y2)/2, h.x);
            w.duzelt(k.x2-k.x1, w.x);
            h.duzelt(k.y2-k.y1, h.x);
            yas = 0;
        }

        double iou(const Kutu &k) const {
            if (sinif != k.sinif) return 0;
            const double en = std::min(x.x+w.x/2, double(k.x2)) -
                              std::max(x.x-w.x/2, double(k.x1));
            const double boy = std::min(y.x+h.x/2, double(k.y2)) -
                               std::max(y.x-h.x/2, double(k.y1));
            if (en <= 0 || boy <= 0) return 0;
            const double ortak = en*boy;
            return ortak / (w.x*h.x + (k.x2-k.x1)*(k.y2-k.y1) - ortak);
        }
    };

    std::vector<Iz> izler;
    int siradaki = 1;

    // Dikdörtgen Macar algoritması. Satırlar kutular, sütunlar izler.
    // İzin verilmeyen ve boş eşleşmeler 0, geçerli maliyetler -IoU.
    // Böylece toplam IoU en yüksek olan bire bir eşleme elde edilir.
    static std::vector<int> ata(const std::vector<double> &m, int n, int s) {
        std::vector<double> u(n+1), v(s+1), en_az(s+1);
        std::vector<int> es(s+1), onceki(s+1);
        std::vector<char> ziyaret(s+1);
        const auto sonsuz = std::numeric_limits<double>::infinity();
        for (int i = 1; i <= n; ++i) {
            std::fill(en_az.begin(), en_az.end(), sonsuz);
            std::fill(ziyaret.begin(), ziyaret.end(), false);
            es[0] = i;
            int j = 0;
            do {
                ziyaret[j] = true;
                const int a = es[j];
                double fark = sonsuz;
                int b = 0;
                for (int k = 1; k <= s; ++k) {
                    if (ziyaret[k]) continue;
                    const double d = m[(a-1)*s+k-1] - u[a] - v[k];
                    if (d < en_az[k]) {
                        en_az[k] = d;
                        onceki[k] = j;
                    }
                    if (en_az[k] < fark) {
                        fark = en_az[k];
                        b = k;
                    }
                }
                for (int k = 0; k <= s; ++k) {
                    if (ziyaret[k]) {
                        u[es[k]] += fark;
                        v[k] -= fark;
                    } else {
                        en_az[k] -= fark;
                    }
                }
                j = b;
            } while (es[j]);
            do {
                const int k = onceki[j];
                es[j] = es[k];
                j = k;
            } while (j);
        }
        return es;
    }

    void esle(const std::vector<Kutu> &kutular, const std::vector<int> &aday,
              std::vector<int> &sonuc, double esik, double yas_siniri) {
        if (aday.empty() || izler.empty()) return;
        std::vector<int> uygun;
        for (int j = 0; j < int(izler.size()); ++j)
            if (izler[j].yas > 0 && izler[j].yas <= yas_siniri) uygun.push_back(j);
        if (uygun.empty()) return;

        const int n = int(aday.size()), s = std::max(n, int(uygun.size()));
        std::vector<double> m(n*s, 0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < int(uygun.size()); ++j) {
                const auto oran = izler[uygun[j]].iou(kutular[aday[i]]);
                if (oran >= esik) m[i*s+j] = -oran;
            }
        }
        const auto es = ata(m, n, s);
        for (int j = 0; j < int(uygun.size()); ++j) {
            const int i = es[j+1]-1;
            if (i < 0 || m[i*s+j] == 0) continue;
            auto &iz = izler[uygun[j]];
            iz.duzelt(kutular[aday[i]]);
            sonuc[aday[i]] = iz.id;
        }
    }

public:
    static constexpr float dusuk = 0.20f, yuksek = 0.40f;
    static constexpr int kayip_siniri = 12;

    // Gövde hareketinin görüntüye düşen payı, nesnenin Kalman hızına girmesin.
    void kamera_kaymasi(int id, double dx, double dy) {
        if (!std::isfinite(dx) || !std::isfinite(dy)) return;
        for (auto &iz : izler) if (iz.id == id) {
            iz.x.x += dx;
            iz.y.x += dy;
            break;
        }
    }

    // dt saniye değil, kare dönemi cinsinden iki örnek arasındaki süre.
    // Dönen kimlikler kutularla aynı sırada. 0, kabul edilmeyen kutuyu gösterir.
    std::vector<int> guncelle(const std::vector<Kutu> &kutular, double dt = 1.0, float esik = yuksek) {
        if (!(dt > 0) || !std::isfinite(dt)) throw std::invalid_argument("Geçersiz kare süresi");
        for (auto &iz : izler) iz.yas += dt;
        izler.erase(std::remove_if(izler.begin(), izler.end(), [](const Iz &iz) {
            return iz.yas > kayip_siniri + 1.;
        }), izler.end());
        for (auto &iz : izler) iz.kestir(dt);

        std::vector<int> sonuc(kutular.size()), guclu, zayif;
        for (int i = 0; i < int(kutular.size()); ++i) {
            const auto &k = kutular[i];
            if (k.sinif < 0 || !(k.skor >= dusuk && k.skor <= 1) ||
                !(k.x2 > k.x1 && k.y2 > k.y1) ||
                !std::isfinite(k.x2-k.x1) || !std::isfinite(k.y2-k.y1)) continue;
            (k.skor >= esik ? guclu : zayif).push_back(i);
        }
        esle(kutular, guclu, sonuc, 0.25, kayip_siniri + 1.);
        // Düşük skorlu kutular yalnızca önceki karede görülen izleri sürdürebilir.
        esle(kutular, zayif, sonuc, 0.40, dt);
        for (int i : guclu) {
            if (sonuc[i]) continue;
            sonuc[i] = siradaki++;
            izler.emplace_back(sonuc[i], kutular[i]);
        }
        return sonuc;
    }
};

}  // namespace takip
