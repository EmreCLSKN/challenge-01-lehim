#include "fusion.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace merlin_stereo {

namespace {

struct DispSample {
    float disp;
    int conf;
};

float median_of(std::vector<float> &vals) {
    if (vals.empty()) return 0.0f;
    const size_t n = vals.size();
    const size_t mid = n / 2;
    std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
    const float m = vals[mid];
    if (n % 2 == 1) return m;
    const float lo = *std::max_element(vals.begin(), vals.begin() + mid);
    return 0.5f * (lo + m);
}

// On plan / arka plan ayirici disparity tahmini:
// Kucuk ama yakin (yuksek disparity) mod varsa arka plan duvarina kaymayi onler.
bool estimate_foreground_disparity(
    const std::vector<DispSample> &samples,
    int disp_max,
    float &out_disp,
    float &out_mad,
    float &out_conf_avg) {
    if (samples.size() < 6) return false;

    const int bins = std::max(32, disp_max + 2);
    std::vector<float> hist(bins, 0.0f);
    double conf_sum = 0.0;
    for (const auto &s : samples) {
        const int b = std::clamp(static_cast<int>(std::floor(s.disp)), 0, bins - 1);
        hist[b] += static_cast<float>(s.conf + 1);
        conf_sum += s.conf;
    }
    out_conf_avg = static_cast<float>(conf_sum / samples.size());

    std::vector<float> smooth(bins, 0.0f);
    float max_w = 0.0f;
    for (int i = 0; i < bins; ++i) {
        const float w0 = (i > 0) ? hist[i - 1] : 0.0f;
        const float w1 = hist[i];
        const float w2 = (i + 1 < bins) ? hist[i + 1] : 0.0f;
        smooth[i] = 0.25f * w0 + 0.5f * w1 + 0.25f * w2;
        if (smooth[i] > max_w) max_w = smooth[i];
    }

    // En yuksek disparity'li (en yakin) anlamli tepeyi ara
    int chosen_bin = -1;
    std::vector<float> cluster;
    if (max_w > 0.0f) {
        for (int b = bins - 2; b >= 1; --b) {
            if (smooth[b] < 0.35f * max_w) continue;
            if (smooth[b] < smooth[b - 1] || smooth[b] < smooth[b + 1]) continue;

            cluster.clear();
            const float center = static_cast<float>(b) + 0.5f;
            for (const auto &s : samples) {
                if (std::abs(s.disp - center) <= 2.5f) cluster.push_back(s.disp);
            }
            if (cluster.size() >= std::max<size_t>(5, samples.size() * 15 / 100)) {
                chosen_bin = b;
                break;
            }
        }
    }

    if (chosen_bin < 0) {
        // Yedek: IQR [Q25..Q75] kirpilmis medyan
        std::vector<float> all;
        all.reserve(samples.size());
        for (const auto &s : samples) all.push_back(s.disp);
        std::sort(all.begin(), all.end());
        const size_t q25 = all.size() / 4;
        const size_t q75 = std::max(q25 + 1, all.size() * 3 / 4);
        cluster.assign(all.begin() + q25, all.begin() + q75);
    }

    out_disp = median_of(cluster);
    std::vector<float> dev;
    dev.reserve(cluster.size());
    for (float d : cluster) dev.push_back(std::abs(d - out_disp));
    out_mad = std::max(0.25f, 1.4826f * median_of(dev));
    return out_disp >= 0.5f;
}

float compute_center_depth(
    const int16_t *disp_raw, int dw, int dh,
    const CalibConfig &calib, float baseline_m, int min_conf,
    float z_min_m, float z_max_m) {
    if (!disp_raw || dw <= 0 || dh <= 0) return 0.0f;
    const float fx_b = calib.fx * baseline_m;
    const float min_d = std::max(0.5f, fx_b / std::max(1.0f, z_max_m));
    const float max_d = fx_b / std::max(0.25f, z_min_m);
    const int cx = dw / 2, cy = dh / 2;
    std::vector<float> vals;
    vals.reserve(400);
    for (int y = std::max(0, cy - 12); y < std::min(dh, cy + 12); ++y) {
        const int16_t *row = disp_raw + y * dw;
        for (int x = std::max(0, cx - 12); x < std::min(dw, cx + 12); ++x) {
            const int16_t raw = row[x];
            if ((raw & 0x7) < min_conf) continue;
            const float d = static_cast<float>(raw >> 3) * (1.0f / 16.0f);
            if (d >= min_d && d <= max_d) vals.push_back(d);
        }
    }
    if (vals.size() < 8) return 0.0f;
    const float med = median_of(vals);
    return (med > 0.1f) ? (fx_b / med) : 0.0f;
}

} // namespace

void FusionEngine::reset() {
    std::lock_guard<std::mutex> lock(mtx_);
    tracker_ = takip::Izleyici{};
    smooth_.clear();
    hits_.clear();
    onceki_ = {};
    last_det_sec_ = 0.0;
}

void FusionEngine::sifirla_3b() {
    std::lock_guard<std::mutex> lock(mtx_);
    smooth_.clear();
    onceki_ = {};
}

std::vector<Track3D> FusionEngine::update(
    const std::vector<takip::Kutu> &detections,
    int det_w, int det_h,
    const int16_t *disp_raw, int dw, int dh,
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
    float &out_center_depth_m, float skor_esik) {
    out_center_depth_m = compute_center_depth(disp_raw, dw, dh, calib, baseline_m, min_conf, z_min_m, z_max_m);

    std::lock_guard<std::mutex> lock(mtx_);
    double dt_frames = 1.0;
    if (last_det_sec_ > 0.0 && now_sec > last_det_sec_) {
        dt_frames = std::clamp((now_sec - last_det_sec_) * 20.0, 0.25, 10.0);  // kamera 20 fps
    }
    // Ayni sabit dunya noktasini iki kameraya geri yansit. Boylece kamera
    // hareketi kutu eslemesine girer ama nesnenin kendi hizina eklenmez.
    const double dt = now_sec - last_det_sec_;
    if (!pose.konum_var() || onceki_.pose_mode != pose.pose_mode || dt <= 0 || dt > .25) {
        smooth_.clear();
    } else {
        for (const auto &[id, st] : smooth_) {
            if (!st.valid || now_sec - st.last_seen > .30) continue;
            auto yansit = [&](const PoseSnapshot &p, float &u, float &v) {
                float c[3]{};
                for (int j = 0; j < 3; ++j) for (int i = 0; i < 3; ++i)
                    c[j] += p.cam_R_enu[i*3+j] * (st.world_enu[i] - p.cam_pos_enu[i]);
                if (c[2] <= .25f) return false;
                u = c[0] / c[2] * calib.fx * det_w / calib.width;
                v = c[1] / c[2] * calib.fy * det_h / calib.height;
                return true;
            };
            float x, y, u, v;
            if (yansit(onceki_, x, y) && yansit(pose, u, v) &&
                    std::abs(u-x) < .35f*det_w && std::abs(v-y) < .35f*det_h)
                tracker_.kamera_kaymasi(id, u-x, v-y);
        }
    }
    onceki_ = pose;
    last_det_sec_ = now_sec;
    const auto ids = tracker_.guncelle(detections, dt_frames, skor_esik);
    std::vector<Track3D> out;
    out.reserve(detections.size());

    const float fx_b = calib.fx * baseline_m;
    const float min_d = std::max(0.5f, fx_b / std::max(1.0f, z_max_m));
    const float max_d = fx_b / std::max(0.25f, z_min_m);

    for (size_t i = 0; i < detections.size(); ++i) {
        const auto &b = detections[i];
        const int tid = (i < ids.size()) ? ids[i] : 0;
        if (tid <= 0) continue;
        auto &hs = hits_[tid];
        if (b.skor >= skor_esik) {
            if (now_sec - hs.second > .30 && hs.first < kRequiredHits) hs.first = 0;
            ++hs.first;
        }
        hs.second = now_sec;


        Track3D tr;
        tr.track_id = tid;
        tr.class_id = b.sinif;
        tr.coco_id = (b.sinif >= 0 && b.sinif < static_cast<int>(coco_ids.size())) ? coco_ids[b.sinif] : -1;
        tr.label = (b.sinif >= 0 && b.sinif < static_cast<int>(names.size())) ? names[b.sinif] : "object";
        tr.score = b.skor;
        tr.nx1 = std::clamp(b.x1 / det_w, 0.0f, 1.0f);
        tr.ny1 = std::clamp(b.y1 / det_h, 0.0f, 1.0f);
        tr.nx2 = std::clamp(b.x2 / det_w, 0.0f, 1.0f);
        tr.ny2 = std::clamp(b.y2 / det_h, 0.0f, 1.0f);

        if (disp_raw && dw > 0 && dh > 0 && baseline_m > 0.005f) {
            const float bx1 = tr.nx1 * dw;
            const float by1 = tr.ny1 * dh;
            const float bx2 = tr.nx2 * dw;
            const float by2 = tr.ny2 * dh;
            const float bw = bx2 - bx1;
            const float bh = by2 - by1;

            auto gather = [&](float rx1, float ry1, float rx2, float ry2, int min_req) {
                const int ix1 = std::clamp(static_cast<int>(rx1), 0, dw - 1);
                const int ix2 = std::clamp(static_cast<int>(rx2), ix1 + 1, dw);
                const int iy1 = std::clamp(static_cast<int>(ry1), 0, dh - 1);
                const int iy2 = std::clamp(static_cast<int>(ry2), iy1 + 1, dh);
                std::vector<DispSample> s;
                s.reserve((ix2 - ix1) * (iy2 - iy1) / 4 + 8);
                for (int y = iy1; y < iy2; y += 2) {
                    const int16_t *row = disp_raw + y * dw;
                    for (int x = ix1; x < ix2; x += 2) {
                        const int16_t raw = row[x];
                        const int conf = raw & 0x7;
                        if (conf < min_conf) continue;
                        const float d = static_cast<float>(raw >> 3) * (1.0f / 16.0f);
                        if (d >= min_d && d <= max_d) {
                            s.push_back({d, conf});
                        }
                    }
                }
                if (static_cast<int>(s.size()) < min_req) s.clear();
                return s;
            };

            std::vector<DispSample> samples;
            if (b.sinif == 0) {
                // Insan govdesi ic bolgesi (bacak ve yan arka plani disla)
                samples = gather(bx1 + 0.30f * bw, by1 + 0.20f * bh,
                                 bx2 - 0.30f * bw, by1 + 0.62f * bh, 12);
                if (samples.empty()) {
                    samples = gather(bx1 + 0.20f * bw, by1 + 0.15f * bh,
                                     bx2 - 0.20f * bw, by2 - 0.15f * bh, 6);
                }
            } else {
                samples = gather(bx1 + 0.25f * bw, by1 + 0.25f * bh,
                                 bx2 - 0.25f * bw, by2 - 0.25f * bh, 6);
            }

            float disp_med = 0.0f, disp_mad = 0.5f, conf_avg = 0.0f;
            if (estimate_foreground_disparity(samples, disp_max, disp_med, disp_mad, conf_avg)) {
                const float zc = fx_b / disp_med;
                const float u_mid = 0.5f * (bx1 + bx2);
                const float v_mid = (b.sinif == 0) ? (by1 + 0.45f * bh) : (0.5f * (by1 + by2));
                const float xc = (u_mid - calib.cx) * zc / calib.fx;
                const float yc = (v_mid - calib.cy) * zc / calib.fy;
                const float sigma_z = (zc * zc) / fx_b * disp_mad;

                float xw, yw, zw;
                pose.cam_to_world(xc, yc, zc, xw, yw, zw);

                // Zaman icinde 3D konum suzgeci (sicrama korumali EMA)
                auto &st = smooth_[tid];
                if (!st.valid || now_sec - st.last_seen > .30 || !pose.konum_var()) {
                    st.valid = true;
                    st.world_enu = {xw, yw, zw};
                    st.distance_m = zc;
                    st.sigma_z_m = sigma_z;
                    st.jump_confirm = 0;
                } else {
                    const float dx = xw - st.world_enu[0];
                    const float dy = yw - st.world_enu[1];
                    const float dz = zw - st.world_enu[2];
                    const float jump = std::sqrt(dx * dx + dy * dy + dz * dz);
                    const float gate = std::clamp(0.24f + 3.5f * static_cast<float>(now_sec - st.last_seen) +
                                                  0.75f * std::max(st.sigma_z_m, sigma_z), .45f, 1.25f);
                    if (jump > gate && st.jump_confirm < 2) {
                        ++st.jump_confirm;
                        if (hs.first >= kRequiredHits) out.push_back(std::move(tr));
                        continue;
                    } else if (jump > gate) {
                        st.jump_confirm = 0;
                        st.world_enu = {xw, yw, zw};
                        st.distance_m = zc;
                        st.sigma_z_m = sigma_z;
                    } else {
                        st.jump_confirm = 0;
                        const float tau = .07f + std::min(.12f, .13f * sigma_z);
                        const float alpha = 1.f - std::exp(-static_cast<float>(now_sec - st.last_seen) / tau);
                        st.world_enu[0] += alpha * (xw - st.world_enu[0]);
                        st.world_enu[1] += alpha * (yw - st.world_enu[1]);
                        st.world_enu[2] += alpha * (zw - st.world_enu[2]);
                        st.distance_m += alpha * (zc - st.distance_m);
                        st.sigma_z_m = sigma_z;
                    }
                }
                st.last_seen = now_sec;

                tr.has_depth = true;
                tr.disp_px = disp_med;
                tr.distance_m = zc;
                tr.sigma_z_m = st.sigma_z_m;
                tr.conf_avg = conf_avg;
                tr.disp_samples = static_cast<int>(samples.size());
                tr.cam_xyz = {xc, yc, zc};
                tr.world_enu = st.world_enu;
            }
        }

        // Son bilinen 3B nokta yeni stereo olcumu degildir. Derinlik yoksa yalniz kutu goster.
        if (hs.first >= kRequiredHits) out.push_back(std::move(tr));
    }

    // Eski izleri temizle
    for (auto it = hits_.begin(); it != hits_.end();) {
        if (now_sec - it->second.second > 2.5) it = hits_.erase(it);
        else ++it;
    }
    for (auto it = smooth_.begin(); it != smooth_.end();) {
        if (now_sec - it->second.last_seen > 2.5) it = smooth_.erase(it);
        else ++it;
    }

    return out;
}

} // namespace merlin_stereo
