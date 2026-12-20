#pragma once
#include "common.hpp"
#include "vo.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <mutex>

namespace merlin_stereo {

// VO ve YOLO farkli hizlarda. Gecerlilik, kare cekildiginde mevcut cozumle
// sinirli. Kayip bir ornek uzerinden hiz kestirimi yapma.
class VoPaylasim {
    struct Ornek { double t; VoDurum r; };
    std::mutex m;
    std::deque<Ornek> gecmis;
public:
    void temizle() {
        std::lock_guard<std::mutex> l(m);
        gecmis.clear();
    }
    void ekle(double t, const VoDurum &r) {
        std::lock_guard<std::mutex> l(m);
        if (r.yeniden_basladi || (!gecmis.empty() && t <= gecmis.back().t)) gecmis.clear();
        gecmis.push_back({t, r});
        while (gecmis.size() > 30) gecmis.pop_front();
    }
    void uygula(PoseSnapshot &p, double t) {
        if (!p.connected || p.pose_mode != "attitude") return;
        std::lock_guard<std::mutex> l(m);
        if (gecmis.empty()) return;
        p.pose_mode = "vo-kayip";
        p.vo_inlier = 0;
        auto son = std::upper_bound(gecmis.begin(), gecmis.end(), t + 1e-5,
            [](double ts, const Ornek &o){ return ts < o.t; });
        if (son == gecmis.begin()) return;
        const auto &a = *std::prev(son);
        p.vo_ms = a.r.ms;
        p.cam_pos_enu = p.pos_enu = a.r.pos_enu;
        const double yas = t - a.t;
        p.vo_age_ms = std::max(0., yas * 1000.);
        if (!a.r.gecerli || a.r.inlier <= 0 || yas > 0.175) {
            // Kisa kopma (<= 2 sn): son gecerli konumu tut, "konum kayip" gosterme, harita dolmaya devam etsin.
            for (auto it = son; it != gecmis.begin();) {
                --it;
                if (it->r.gecerli && it->r.inlier > 0) {
                    if (t - it->t <= 2.0) {
                        p.cam_pos_enu = p.pos_enu = it->r.pos_enu;
                        p.pose_mode = "vo";
                        p.vo_inlier = it->r.inlier;
                    }
                    break;
                }
            }
            return;
        }
        // Iki olcum arasinda dogrusal aradeger. Yeni olcum henuz gelmediyse
        // en fazla 120 ms ve bir VO adimi kadar ileri git.
        const Ornek *b = nullptr;
        if (son != gecmis.end()) {
            if (son->r.gecerli && son->t - a.t <= 0.22) b = &*son;
        } else if (gecmis.size() >= 2) {
            const auto &once = gecmis[gecmis.size()-2];
            if (once.r.gecerli && a.t - once.t <= 0.22) b = &once;
        }
        if (b && std::abs(b->t - a.t) > 0.01) {
            const float k = std::clamp(std::min(yas, b->t < a.t ? .12 : .175) / (b->t - a.t), -1., 1.);
            for (int i = 0; i < 3; ++i)
                p.pos_enu[i] += k * (b->r.pos_enu[i] - a.r.pos_enu[i]);
            p.cam_pos_enu = p.pos_enu;
        }
        p.pose_mode = "vo";
        p.vo_inlier = a.r.inlier;
    }
};
} // namespace merlin_stereo
