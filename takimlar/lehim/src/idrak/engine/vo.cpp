#include "vo.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/video/tracking.hpp>

namespace merlin_stereo {

namespace {

bool maskeli(const cv::Point2f &p, const std::vector<cv::Rect2f> &maske) {
    // LK'nin 21x21 yamasi da hareketli bolgeye degmesin.
    for (const auto &k : maske) {
        if (p.x >= k.x - 10 && p.x < k.x + k.width + 10 &&
            p.y >= k.y - 10 && p.y < k.y + k.height + 10) return true;
    }
    return false;
}

// Dar bir nesne veya tek cizgi uzerindeki cok sayida kose tek basina
// kamera hareketi icin guvenilir degil. Normalize koordinat kovaryansinin
// kucuk ozdegeri en dar dogrultudaki yayilimi verir.
bool yaygin(const std::vector<cv::Point2f> &pt, int w, int h) {
    if (pt.size() < 12) return false;
    double sx = 0, sy = 0, xx = 0, yy = 0, xy = 0;
    for (const auto &p : pt) {
        const double x = p.x / w;
        const double y = p.y / h;
        sx += x;
        sy += y;
        xx += x * x;
        yy += y * y;
        xy += x * y;
    }
    const double n = pt.size();
    xx = (xx - sx * sx / n) / n;
    yy = (yy - sy * sy / n) / n;
    xy = (xy - sx * sy / n) / n;
    const double fark = std::hypot(xx - yy, 2 * xy);
    // Iki ana eksende en az %8 ve %15 standart sapma.
    return (xx + yy - fark) >= 2 * 0.08 * 0.08 && (xx + yy + fark) >= 2 * 0.15 * 0.15;
}

// SDE ham disparitesi: 3x3 komsulukta tutarli ise medyan (px), degilse -1 (derinlik siniri / guvensiz)
float disp_oku(const int16_t *disp, int dw, int dh, float ux, float uy, int min_conf) {
    const int x = static_cast<int>(std::lround(ux));
    const int y = static_cast<int>(std::lround(uy));
    if (x < 1 || y < 1 || x >= dw - 1 || y >= dh - 1) return -1.0f;
    float v[9];
    int n = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        const int16_t *row = disp + static_cast<size_t>(y + dy) * dw;
        for (int dx = -1; dx <= 1; ++dx) {
            const uint16_t raw = static_cast<uint16_t>(row[x + dx]);
            if (static_cast<int>(raw & 0x7) < min_conf) continue;
            const int d16 = raw >> 3;
            if (d16 <= 4 || d16 >= 2048) continue;
            v[n++] = static_cast<float>(d16) * (1.0f / 16.0f);
        }
    }
    if (n < 7) return -1.0f;
    std::sort(v, v + n);
    if (v[n - 1] - v[0] > 1.0f) return -1.0f;
    return v[n / 2];
}

} // namespace

void GorselOdometri::ayarla(float fx, float fy, float cx, float cy) {
    fx_ = fx;
    fy_ = fy;
    cx_ = cx;
    cy_ = cy;
}

void GorselOdometri::sifirla() {
    anahtar_var_ = false;
    kayip_ = cozum_var_ = false;
    pos_ = {0.0f, 0.0f, 0.0f};
    onceki_pt_.clear();
    anahtar_3b_.clear();
    onceki_pyr_.clear();
}

void GorselOdometri::anahtar_kur(const cv::Mat &gri, const int16_t *disp, int dw, int dh,
                                 float fxb_disp, int min_conf, float z_max,
                                 const std::array<float, 9> &R_wc,
                                 const std::vector<cv::Rect2f> &maske) {
    std::vector<cv::KeyPoint> kp;
    cv::FAST(gri, kp, 12, true);

    // 32x32 px izgara: her hucrede en guclu kose -> noktalar goruntuye yayilir (PnP icin iyi geometri)
    constexpr int H = 32;
    const int gx = (gri.cols + H - 1) / H;
    const int gy = (gri.rows + H - 1) / H;
    std::vector<int> en_iyi(static_cast<size_t>(gx) * gy, -1);
    for (int i = 0; i < static_cast<int>(kp.size()); ++i) {
        const auto &k = kp[i];
        const int c = std::min(gx - 1, static_cast<int>(k.pt.x) / H) +
                      std::min(gy - 1, static_cast<int>(k.pt.y) / H) * gx;
        if ((en_iyi[c] < 0 || kp[en_iyi[c]].response < k.response) && !maskeli(k.pt, maske))
            en_iyi[c] = i;
    }

    onceki_pt_.clear();
    anahtar_3b_.clear();
    const float sx = static_cast<float>(dw) / static_cast<float>(gri.cols);
    const float sy = static_cast<float>(dh) / static_cast<float>(gri.rows);
    // Yakin noktalar (<= 5 m, 4 cm tabanda derinlik hatasi <~20 cm) yeterliyse yalnizca onlar; havada yer
    // uzaklasinca (irtifa > ~3,5 m) z_max'a (8 m) kadar olanlar da alinir: daha gurultulu ama takip kopmaz.
    const float z_yakin = std::min(5.0f, z_max);
    std::vector<cv::Point2f> aday_pt;
    std::vector<cv::Point3f> aday_3b;
    int yakin = 0;
    for (int idx : en_iyi) {
        if (idx < 0) continue;
        const cv::Point2f p = kp[idx].pt;
        const float d = disp_oku(disp, dw, dh, (p.x + 0.5f) * sx - 0.5f, (p.y + 0.5f) * sy - 0.5f, min_conf);
        if (d <= 0.0f) continue;
        const float Z = fxb_disp / d;
        if (Z < 0.3f || Z > z_max) continue;
        aday_3b.emplace_back((p.x - cx_) * Z / fx_, (p.y - cy_) * Z / fy_, Z);
        aday_pt.push_back(p);
        if (Z <= z_yakin) ++yakin;
    }
    // Yalnizca yakin on plan dokuluysa uzaktaki sabit zemini kaybetme.
    std::vector<cv::Point2f> yakin_pt;
    if (yakin >= 40) {
        for (size_t i = 0; i < aday_3b.size(); ++i)
            if (aday_3b[i].z <= z_yakin) yakin_pt.push_back(aday_pt[i]);
    }
    const bool sadece_yakin = yaygin(yakin_pt, gri.cols, gri.rows);
    // Yogun dokuda LK maliyetini sinirla. Izgara boyunca esit aralikla ornekle.
    const int adet = sadece_yakin ? yakin : static_cast<int>(aday_3b.size());
    int kalan = 0;
    for (size_t i = 0; i < aday_3b.size(); ++i) {
        if (sadece_yakin && aday_3b[i].z > z_yakin) continue;
        kalan += std::min(150, adet);
        if (kalan < adet) continue;
        kalan -= adet;
        anahtar_3b_.push_back(aday_3b[i]);
        onceki_pt_.push_back(aday_pt[i]);
    }
    anahtar_pos_ = pos_;
    anahtar_R_ = R_wc;
    anahtar_var_ = anahtar_3b_.size() >= 15 && yaygin(onceki_pt_, gri.cols, gri.rows);
    rvec_ = cv::Mat::zeros(3, 1, CV_64F);
    tvec_ = cv::Mat::zeros(3, 1, CV_64F);
}

VoDurum GorselOdometri::isle(const uint8_t *gri_ptr, int gw, int gh,
                             const int16_t *disp, int dw, int dh,
                             float fxb_disp, int min_conf, float z_max,
                             const std::array<float, 9> &R_wc,
                             const std::vector<cv::Rect2f> &maske) {
    const auto t0 = std::chrono::steady_clock::now();
    VoDurum r;

    auto bitir = [&]() {
        r.pos_enu = pos_;
        r.ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return r;
    };

    if (!gri_ptr || !disp || gw <= 0 || gh <= 0 || dw < 3 || dh < 3 ||
        !(fxb_disp > 0.0f) || !std::isfinite(fxb_disp) ||
        !std::all_of(R_wc.begin(), R_wc.end(), [](float a) { return std::isfinite(a); })) {
        kayip_ = cozum_var_;
        anahtar_var_ = false;
        return bitir();
    }
    const cv::Mat gri(gh, gw, CV_8UC1, const_cast<uint8_t *>(gri_ptr));
    std::vector<cv::Mat> pyr;
    auto piramit_kur = [&]() {
        // Disaridaki tampon degisebilir. Piramit kendi kopyasini tutsun.
        cv::buildOpticalFlowPyramid(gri, pyr, cv::Size(21, 21), 3, true,
                                    cv::BORDER_REFLECT_101, cv::BORDER_CONSTANT, false);
    };
    if (!anahtar_var_ || onceki_pyr_.empty() || onceki_pyr_.front().size() != gri.size()) {
        kayip_ = cozum_var_;
        anahtar_kur(gri, disp, dw, dh, fxb_disp, min_conf, z_max, R_wc, maske);
        r.yeni_anahtar = anahtar_var_;
        if (anahtar_var_) {
            piramit_kur();
            onceki_pyr_.swap(pyr);
            onceki_R_ = R_wc;
        }
        // Bir anahtar tek basina henuz yer degistirme olcumu degildir.
        return bitir();
    }

    piramit_kur();
    // Onceki kameradan bugunkune saf donus. ATTITUDE ile baslatmak LK'nin
    // hizli donuste yanlis yamaya oturmasini azaltir. Oteleme hala goruntuden.
    const cv::Matx33f R_cw = cv::Matx33f(R_wc.data()).t();
    const cv::Matx33f R_delta = R_cw * cv::Matx33f(onceki_R_.data());
    std::vector<cv::Point2f> yeni;
    yeni.reserve(onceki_pt_.size());
    for (const auto &p : onceki_pt_) {
        const auto q = R_delta * cv::Vec3f((p.x - cx_) / fx_, (p.y - cy_) / fy_, 1.0f);
        if (q[2] > 0.5f) yeni.emplace_back(fx_ * q[0] / q[2] + cx_, fy_ * q[1] / q[2] + cy_);
        else yeni.push_back(p);
    }
    std::vector<uchar> st;
    std::vector<float> err;
    cv::calcOpticalFlowPyrLK(onceki_pyr_, pyr, onceki_pt_, yeni, st, err, cv::Size(21, 21), 3,
                             cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 20, 0.03),
                             cv::OPTFLOW_USE_INITIAL_FLOW);

    std::vector<cv::Point3f> o3;
    std::vector<cv::Point2f> o2;
    o3.reserve(yeni.size());
    o2.reserve(yeni.size());
    for (size_t i = 0; i < yeni.size(); ++i) {
        if (!st[i] || !(err[i] <= 24.0f)) continue;
        const auto &p = yeni[i];
        if (p.x < 2.0f || p.y < 2.0f || p.x > gw - 3.0f || p.y > gh - 3.0f) continue;
        if (maskeli(p, maske)) continue;
        o3.push_back(anahtar_3b_[i]);
        o2.push_back(p);
    }
    r.izlenen = static_cast<int>(o2.size());

    bool ok = false;
    bool yenile = false;
    if (yaygin(o2, gw, gh)) {
        const cv::Mat K = (cv::Mat_<double>(3, 3) << fx_, 0, cx_, 0, fy_, cy_, 0, 0, 1);
        std::vector<int> inl;
        cv::Mat rv = rvec_.clone(), tv = tvec_.clone();
        bool cozuldu = false;
        try {
            cozuldu = cv::solvePnPRansac(o3, o2, K, cv::noArray(), rv, tv, true, 80, 2.0f, 0.99, inl,
                                         cv::SOLVEPNP_ITERATIVE);
        } catch (const cv::Exception &) {
            cozuldu = false;
        }
        r.inlier = static_cast<int>(inl.size());
        if (cozuldu && r.inlier >= 12 && r.inlier * 2 > static_cast<int>(o2.size())) {
            cv::Mat R;
            cv::Rodrigues(rv, R);
            // PnP anahtardan guncele donusu verir. IMU ile 3 dereceden
            // fazla celisiyorsa hareketli on plan / yanlis eslesme olabilir.
            const cv::Matx33f beklenen = R_cw * cv::Matx33f(anahtar_R_.data());
            double iz = 0;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) iz += R.at<double>(i, j) * beklenen(i, j);
            const bool yon_uygun = iz >= 1.0 + 2.0 * std::cos(3.0 * CV_PI / 180.0);
            const cv::Mat c = -R.t() * tv;  // simdiki kamera merkezi, anahtar kamera ekseninde
            const double c0 = c.at<double>(0), c1 = c.at<double>(1), c2 = c.at<double>(2);
            const double uzak = std::sqrt(c0 * c0 + c1 * c1 + c2 * c2);
            std::array<float, 3> p{};
            for (int i = 0; i < 3; ++i) {
                p[i] = anahtar_pos_[i] + static_cast<float>(anahtar_R_[i * 3 + 0] * c0 +
                                                            anahtar_R_[i * 3 + 1] * c1 +
                                                            anahtar_R_[i * 3 + 2] * c2);
            }
            const float adim = std::sqrt((p[0] - pos_[0]) * (p[0] - pos_[0]) +
                                         (p[1] - pos_[1]) * (p[1] - pos_[1]) +
                                         (p[2] - pos_[2]) * (p[2] - pos_[2]));
            std::vector<cv::Point2f> k2;
            k2.reserve(inl.size());
            for (int i : inl) k2.push_back(o2[i]);
            if (yon_uygun && std::isfinite(uzak) && uzak < 3.0 && adim < 1.0f && yaygin(k2, gw, gh)) {
                ok = true;
                pos_ = p;
                rvec_ = rv;
                tvec_ = tv;
                // yalnizca dogrulanan noktalar takipte kalir (hareketli insan vb. elenir)
                std::vector<cv::Point3f> k3;
                k3.reserve(inl.size());
                for (int i : inl) k3.push_back(o3[i]);
                anahtar_3b_.swap(k3);
                onceki_pt_.swap(k2);
                const double aci = cv::norm(rv) * 180.0 / CV_PI;
                yenile = anahtar_3b_.size() < 40 || uzak > 0.6 || aci > 20.0;
            }
        }
    }

    r.gecerli = ok;
    r.yeniden_basladi = ok && kayip_;
    cozum_var_ = cozum_var_ || ok;
    kayip_ = !ok && cozum_var_;
    if (!ok || yenile) {
        // kaybolduysa konum korunur; her iki durumda simdiki kare yeni anahtar olur
        anahtar_kur(gri, disp, dw, dh, fxb_disp, min_conf, z_max, R_wc, maske);
        r.yeni_anahtar = anahtar_var_;
    }
    onceki_R_ = R_wc;
    onceki_pyr_.swap(pyr);
    return bitir();
}

} // namespace merlin_stereo
