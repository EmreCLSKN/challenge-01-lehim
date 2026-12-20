#include "vo.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>

#include <opencv2/imgproc.hpp>

namespace {

using merlin_stereo::GorselOdometri;
using merlin_stereo::VoDurum;
using cv::Matx33f;
using cv::Vec3f;

constexpr int w = 640, h = 480, dw = 960, dh = 720;
constexpr float f = 530.0f, cx = 319.5f, cy = 239.5f, z = 4.0f, fxb = 32.0f;
constexpr float c45 = 0.70710678f;
const Matx33f K(f, 0, cx, 0, f, cy, 0, 0, 1);
// Kameranin ENU sistemindeki ilk yonu, montaj acisi -45 derece.
const Matx33f R0(1, 0, 0, 0, -c45, c45, 0, -c45, -c45);

Matx33f donus(float derece) {
    const float a = derece * CV_PI / 180;
    const float c = std::cos(a), s = std::sin(a);
    return Matx33f(c, 0, s, 0, 1, 0, -s, 0, c);
}

int hata = 0;
double cpu_ms() {
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

void kontrol(bool kosul, const char *ne) {
    if (!kosul) {
        ++hata;
        std::printf("HATA %s\n", ne);
    }
}

struct Deney {
    cv::Mat doku = cv::Mat(h, w, CV_8U);
    cv::Mat derinlik = cv::Mat(dh, dw, CV_16S);
    GorselOdometri vo;
    float ms = 0;
    double cpu = 0;
    int n = 0;

    Deney() {
        cv::RNG rng(4082);
        rng.fill(doku, cv::RNG::UNIFORM, 0, 256);
        cv::GaussianBlur(doku, doku, cv::Size(5, 5), 1.1);
        vo.ayarla(f, f, cx, cy);
    }
    // Anahtar kamera eksenindeki Z=z duvarini yeni merkez ve yon ile gor.
    cv::Mat gorsel(Vec3f C = {}, Matx33f R = Matx33f::eye()) {
        const Matx33f T(1, 0, -C[0] / z, 0, 1, -C[1] / z, 0, 0, 1 - C[2] / z);
        cv::Mat sol;
        cv::warpPerspective(doku, sol, K * R.t() * T * K.inv(), doku.size(), cv::INTER_LINEAR,
                            cv::BORDER_CONSTANT, cv::Scalar(128));
        for (int y = 0; y < dh; ++y) {
            auto *row = derinlik.ptr<int16_t>(y);
            for (int x = 0; x < dw; ++x) {
                const float u = ((x + 0.5f) * w / dw - 0.5f - cx) / f;
                const float v = ((y + 0.5f) * h / dh - 0.5f - cy) / f;
                const float d = fxb * (R(2, 0) * u + R(2, 1) * v + R(2, 2)) / (z - C[2]);
                row[x] = static_cast<int16_t>((cvRound(d * 16) << 3) | 7);
            }
        }
        return sol;
    }
    VoDurum isle(const cv::Mat &gri, Matx33f R = Matx33f::eye(),
                 const std::vector<cv::Rect2f> &maske = {}) {
        const Matx33f Rwc = R0 * R;
        std::array<float, 9> r{};
        std::copy_n(Rwc.val, 9, r.begin());
        const double t0 = cpu_ms();
        auto sonuc = vo.isle(gri.data, w, h, derinlik.ptr<int16_t>(), dw, dh, fxb, 3, 8, r, maske);
        cpu += cpu_ms() - t0;
        ms += sonuc.ms;
        ++n;
        return sonuc;
    }
};

void hareket(Deney &d, float aci, const Vec3f &adim) {
    d.vo.sifirla();
    const auto bas = d.isle(d.gorsel());
    kontrol(bas.yeni_anahtar && !bas.gecerli, "Tek kare henuz yer degistirme olcumu veremez");
    double en_kotu = 0;
    int gecerli = 0;
    const float t0 = d.ms;
    for (int i = 1; i <= 10; ++i) {
        const auto R = donus(i * aci);
        const auto C = i * adim;
        const auto v = d.isle(d.gorsel(C, R), R);
        gecerli += v.gecerli;
        kontrol(!v.yeniden_basladi, "Normal anahtar tazelemede kayip sinyali verme");
        const double sapma = cv::norm(Vec3f(v.pos_enu.data()) - R0 * C);
        en_kotu = std::max(en_kotu, sapma);
    }
    std::printf("Donus %.1f derece/adim, hareket %.3f m/adim: %d/10, en buyuk hata %.2f mm, VO %.2f ms/kare\n",
                aci, cv::norm(adim), gecerli, en_kotu * 1000, (d.ms - t0) / 10);
    kontrol(gecerli == 10 && en_kotu < 0.02, "Doku varken hareketi izle");
}

void kayip(Deney &d) {
    d.vo.sifirla();
    const cv::Mat gri = d.gorsel();
    d.isle(gri);
    const auto son = d.isle(d.gorsel({0.1f, 0, 0}));
    kontrol(son.gecerli, "Kayip oncesi referans");
    const cv::Mat bos(h, w, CV_8U, cv::Scalar(128));
    for (int i = 0; i < 3; ++i) {
        const auto v = d.isle(bos);
        kontrol(!v.gecerli && son.pos_enu == v.pos_enu, "Doku kaybinda konumu koru");
    }
    const auto yeni = d.isle(gri);
    kontrol(!yeni.gecerli && yeni.pos_enu == son.pos_enu, "Donuste tek kareyle hareket uydurma");
    const auto sabit = d.isle(gri);
    kontrol(sabit.gecerli && sabit.yeniden_basladi &&
            cv::norm(Vec3f(sabit.pos_enu.data()) - Vec3f(son.pos_enu.data())) < 0.005,
            "Yeni anahtari son gecerli konumdan baslat");
    const auto devam = d.isle(gri);
    kontrol(devam.gecerli && !devam.yeniden_basladi, "Tekrar baslama sinyalini yalnizca bir kare ver");
    const auto yanlis = d.isle(gri, donus(12));
    kontrol(!yanlis.gecerli && yanlis.pos_enu == devam.pos_enu, "IMU ile uyusmayan cozumu reddet");
    d.vo.sifirla();
    d.derinlik.setTo(0);
    const auto z_yok = d.isle(gri);
    kontrol(!z_yok.gecerli && !z_yok.yeni_anahtar, "Guvensiz SDE ile anahtar kurma");
}

void on_plan(Deney &d) {
    d.vo.sifirla();
    const auto sol = d.gorsel();
    const cv::Rect a(200, 135, 220, 210), b(214, 135, 220, 210);
    cv::Mat ilk(h, w, CV_8U, cv::Scalar(128)), son = ilk.clone();
    sol(a).copyTo(ilk(a));
    sol(a).copyTo(son(b));
    d.isle(ilk);
    auto v = d.isle(son);
    kontrol(!v.gecerli && cv::norm(Vec3f(v.pos_enu.data())) == 0, "Sadece hareketli kucuk bolgeden konum cikarma");

    d.vo.sifirla();
    d.isle(sol);
    son = sol.clone();
    sol(a).copyTo(son(b));
    v = d.isle(son);
    kontrol(v.gecerli && cv::norm(Vec3f(v.pos_enu.data())) < 0.005, "Sabit arka plani izle");

    // Alanin cogunu kaplayan hareketli bir nesne RANSAC cogunlugunu da alabilir.
    // Sol ve sag kenardaki sabit arka plani tespit maskesiyle koru.
    d.vo.sifirla();
    const cv::Rect buyuk(100, 0, 420, h), kayan(112, 0, 420, h);
    son = sol.clone();
    sol(buyuk).copyTo(son(kayan));
    d.isle(sol, Matx33f::eye(), {cv::Rect2f(buyuk)});
    v = d.isle(son, Matx33f::eye(), {cv::Rect2f(kayan)});
    kontrol(v.gecerli && cv::norm(Vec3f(v.pos_enu.data())) < 0.005, "Cogunluktaki hareketli nesneyi maskele");
    const auto kapali = d.isle(son, Matx33f::eye(), {{0, 0, w, h}});
    kontrol(!kapali.gecerli && kapali.pos_enu == v.pos_enu, "Tam maskeli karede konumu koru");
}

} // namespace

int main() {
    cv::setNumThreads(1);
    Deney d;
    hareket(d, 0, {});
    hareket(d, 0, {0.025f, -0.015f, 0.02f});
    hareket(d, 3.5f, {});
    hareket(d, -2.5f, {0.035f, -0.005f, 0.005f});
    kayip(d);
    on_plan(d);
    std::printf("VO sentetik test: %d hata, %d kare, ortalama %.2f ms, CPU %.2f ms/kare\n",
                hata, d.n, d.ms / d.n, d.cpu / d.n);
    return hata != 0;
}
