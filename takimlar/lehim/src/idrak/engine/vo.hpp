#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

namespace merlin_stereo {

struct VoDurum {
    bool gecerli = false;       // bu karede konum guncellendi
    bool yeni_anahtar = false;  // yeni anahtar kare kuruldu
    bool yeniden_basladi = false;  // kayip sonrasi ilk dogrulanmis konum, eski dunya izleriyle birlestirme
    int izlenen = 0;            // takip edilen nokta sayisi
    int inlier = 0;             // PnP'yi dogrulayan nokta sayisi
    float ms = 0.0f;            // islem suresi
    std::array<float, 3> pos_enu{0.0f, 0.0f, 0.0f};
};

// Stereo gorsel odometri (anahtar kare tabanli, 2026-12-20):
//   anahtar karede sol goruntude FAST koseleri (izgara ile dagitilmis) -> SDE derinligiyle 3B nokta
//   -> sonraki karelerde Lucas-Kanade ile takip -> solvePnPRansac -> kameranin anahtar kareye gore yeri.
// Donus IMU'dan gelir (ArduPilot ATTITUDE), yer degistirme buradan: GPS olmayan kapali alanda
// drone'u elle tasiyinca/ucunca sabit nesneler (sandalye vb.) haritada yerinde kalir.
// Uzun bir kayipta aradaki hareket olculemez. Yeni referans son konumdan baslar.
class GorselOdometri {
public:
    // gri goruntu cozunurlugundeki kamera ic parametreleri
    void ayarla(float fx, float fy, float cx, float cy);

    // gri: gw x gh (Y duzlemi), disp: dw x dh ham SDE (ayni cekim ani), fxb_disp: fx(disp cozunurlugu) * taban.
    // R_wc: kamera -> dunya (ENU) donusu (satir oncelikli), bu karenin cekim anindaki IMU yonelimi.
    // maske: sol gri karede hareketli olabilecek nesnelerin piksel cinsinden kutulari.
    VoDurum isle(const uint8_t *gri, int gw, int gh,
                 const int16_t *disp, int dw, int dh,
                 float fxb_disp, int min_conf, float z_max,
                 const std::array<float, 9> &R_wc,
                 const std::vector<cv::Rect2f> &maske = {});

    void sifirla();
    std::array<float, 3> konum() const { return pos_; }

private:
    void anahtar_kur(const cv::Mat &gri, const int16_t *disp, int dw, int dh,
                     float fxb_disp, int min_conf, float z_max, const std::array<float, 9> &R_wc,
                     const std::vector<cv::Rect2f> &maske);

    float fx_ = 530.0f, fy_ = 530.0f, cx_ = 320.0f, cy_ = 240.0f;
    std::vector<cv::Mat> onceki_pyr_;      // onceki karenin LK piramidi (her kare bir kez kurulur)
    std::vector<cv::Point2f> onceki_pt_;   // noktalarin onceki karedeki yeri
    std::vector<cv::Point3f> anahtar_3b_;  // ayni noktalarin anahtar kamera eksenindeki 3B yeri
    std::array<float, 3> anahtar_pos_{0.0f, 0.0f, 0.0f};
    std::array<float, 9> anahtar_R_{1, 0, 0, 0, 1, 0, 0, 0, 1};
    std::array<float, 9> onceki_R_{};
    std::array<float, 3> pos_{0.0f, 0.0f, 0.0f};
    bool anahtar_var_ = false;
    bool cozum_var_ = false;
    bool kayip_ = false;
    cv::Mat rvec_, tvec_;                  // son PnP cozumu (bir sonraki icin baslangic)
};

} // namespace merlin_stereo
