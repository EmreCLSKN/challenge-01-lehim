#pragma once

#include "common.hpp"
#include "../takip/iz.hpp"
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace merlin_stereo {

class FusionEngine {
public:
    FusionEngine() = default;

    // Verilen 2D tespitler + donanim SDE derinlik haritasi + drone pozu birlesiminden 3D hedefler uretir.
    std::vector<Track3D> update(
        const std::vector<takip::Kutu> &detections,
        int det_w,
        int det_h,
        const int16_t *disp_raw,
        int dw,
        int dh,
        const CalibConfig &calib,
        float baseline_m,
        int min_conf,
        float z_min_m,
        float z_max_m,
        int disp_max,
        const PoseSnapshot &pose,
        double now_sec,
        const std::vector<std::string> &names,
        const std::vector<int> &coco_ids,
        float &out_center_depth_m, float skor_esik = 0.50f);

    void reset();
    void sifirla_3b();

private:
    struct SmoothTrack {
        bool valid = false;
        std::array<float, 3> world_enu{0.0f, 0.0f, 0.0f};
        float distance_m = 0.0f;
        float sigma_z_m = 0.5f;
        int jump_confirm = 0;
        double last_seen = 0.0;
    };

    std::mutex mtx_;
    takip::Izleyici tracker_;
    PoseSnapshot onceki_;
    double last_det_sec_ = 0.0;
    std::unordered_map<int, SmoothTrack> smooth_;
    // Teyit: bir iz ancak kRequiredHits tespitte gorulunce disari verilir (tek karelik yanlis alarmlar elenir)
    static constexpr int kRequiredHits = 4;
    std::unordered_map<int, std::pair<int, double>> hits_;  // id -> (tespit sayisi, son gorulme)
};

} // namespace merlin_stereo
