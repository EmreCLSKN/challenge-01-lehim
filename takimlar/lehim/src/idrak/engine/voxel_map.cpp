#include "voxel_map.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

namespace merlin_stereo {

namespace {

inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

inline void append_u32(std::vector<uint8_t> &out, uint32_t v) {
    uint8_t b[4];
    std::memcpy(b, &v, 4);
    out.insert(out.end(), b, b + 4);
}

inline void append_i16(std::vector<uint8_t> &out, int16_t v) {
    uint8_t b[2];
    std::memcpy(b, &v, 2);
    out.insert(out.end(), b, b + 2);
}

inline void append_f32(std::vector<uint8_t> &out, float v) {
    uint8_t b[4];
    std::memcpy(b, &v, 4);
    out.insert(out.end(), b, b + 4);
}

inline void sample_nv12_rgb(const uint8_t *nv12, int nw, int nh, int x, int y,
                            uint8_t &r, uint8_t &g, uint8_t &b) {
    const int cx = std::clamp(x, 0, nw - 1);
    const int cy = std::clamp(y, 0, nh - 1);
    const int yy = static_cast<int>(nv12[cy * nw + cx]);
    const uint8_t *uv = nv12 + nw * nh + (cy >> 1) * nw + (cx & ~1);
    const int u = static_cast<int>(uv[0]) - 128;
    const int v = static_cast<int>(uv[1]) - 128;
    // ITU-R BT.601 full-range YUV->RGB
    r = clamp_u8(yy + ((359 * v) >> 8));
    g = clamp_u8(yy - ((88 * u + 183 * v) >> 8));
    b = clamp_u8(yy + ((454 * u) >> 8));
}

} // namespace

VoxelMap::VoxelMap(float voxel_size_m, size_t max_voxels)
    : voxel_size_(std::max(0.03f, voxel_size_m)),
      inv_voxel_(1.0f / std::max(0.03f, voxel_size_m)),
      max_voxels_(std::max<size_t>(1000, max_voxels)) {
    voxels_.reserve(std::min<size_t>(max_voxels_, 32768));
    index_by_key_.reserve(std::min<size_t>(max_voxels_, 32768));
}

int64_t VoxelMap::pack_key(int16_t ix, int16_t iy, int16_t iz) {
    return (static_cast<int64_t>(static_cast<uint16_t>(ix)) << 32) |
           (static_cast<int64_t>(static_cast<uint16_t>(iy)) << 16) |
           static_cast<int64_t>(static_cast<uint16_t>(iz));
}

void VoxelMap::evict_oldest_locked(size_t target_keep) {
    if (voxels_.size() <= target_keep) return;
    std::vector<uint32_t> order(voxels_.size());
    for (uint32_t i = 0; i < voxels_.size(); ++i) order[i] = i;
    const size_t drop_n = voxels_.size() - target_keep;
    std::nth_element(order.begin(), order.begin() + drop_n, order.end(),
        [&](uint32_t a, uint32_t b) {
            const bool a_weak = voxels_[a].hits < 2;
            const bool b_weak = voxels_[b].hits < 2;
            if (a_weak != b_weak) return a_weak;
            return voxels_[a].last_seen < voxels_[b].last_seen;
        });

    std::vector<char> dead(voxels_.size(), 0);
    for (size_t i = 0; i < drop_n; ++i) dead[order[i]] = 1;

    std::vector<Voxel> kept;
    kept.reserve(target_keep);
    index_by_key_.clear();
    for (size_t i = 0; i < voxels_.size(); ++i) {
        if (!dead[i]) {
            const uint32_t idx = static_cast<uint32_t>(kept.size());
            kept.push_back(voxels_[i]);
            index_by_key_.emplace(pack_key(kept.back().ix, kept.back().iy, kept.back().iz), idx);
        }
    }
    voxels_.swap(kept);
}

void VoxelMap::integrate(
    const int16_t *disp_raw, int dw, int dh,
    const uint8_t *left_nv12, int nw, int nh,
    const CalibConfig &calib,
    float baseline_m,
    int min_conf,
    float z_min_m,
    float z_max_m,
    int min_hits_filter,
    const PoseSnapshot &pose,
    int stride) {
    if (!pose.konum_var() || !disp_raw || !left_nv12 || dw <= 0 || dh <= 0 || baseline_m <= 0.005f) return;

    const float fx_b = calib.fx * baseline_m;
    const float inv_fx = 1.0f / calib.fx;
    const float inv_fy = 1.0f / calib.fy;
    const float min_disp = std::max(0.5f, fx_b / std::max(z_min_m + 0.1f, z_max_m));
    const float max_disp = fx_b / std::max(0.25f, z_min_m);
    const int step = std::max(2, stride);
    const int margin = 12;

    std::lock_guard<std::mutex> lock(mtx_);
    ++frame_id_;

    if (voxels_.size() >= max_voxels_) {
        evict_oldest_locked(max_voxels_ * 9 / 10);
    }

    for (int v = margin; v < dh - margin; v += step) {
        const int16_t *row = disp_raw + v * dw;
        const int nv_y = (v * nh) / dh;
        for (int u = margin; u < dw - margin; u += step) {
            const int16_t raw = row[u];
            const int conf = raw & 0x7;
            if (conf < min_conf) continue;
            const float disp = static_cast<float>(raw >> 3) * (1.0f / 16.0f);
            if (disp < min_disp || disp > max_disp) continue;

            // Tekil eslesmelerden olusan isinlari azalt. En az iki komsu
            // ayni yuzeyin paralaksini dogrulamali (goruntu kenari 12 px).
            int destek = 0;
            const int tolerans = std::clamp((raw >> 3) / 16, 12, 32);
            for (int ofset : {-2, 2, -2*dw, 2*dw}) {
                const int16_t q = disp_raw[v * dw + u + ofset];
                if ((q & 7) >= min_conf && (q >> 3) > 0 &&
                    std::abs((q >> 3) - (raw >> 3)) <= tolerans) ++destek;
            }
            if (destek < 2) continue;
            const float zc = fx_b / disp;
            const float xc = (static_cast<float>(u) - calib.cx) * zc * inv_fx;
            const float yc = (static_cast<float>(v) - calib.cy) * zc * inv_fy;

            float xw, yw, zw;
            pose.cam_to_world(xc, yc, zc, xw, yw, zw);

            const float gx = std::round(xw * inv_voxel_);
            const float gy = std::round(yw * inv_voxel_);
            const float gz = std::round(zw * inv_voxel_);
            if (std::abs(gx) > 32000.0f || std::abs(gy) > 32000.0f || std::abs(gz) > 32000.0f) continue;

            const auto ix = static_cast<int16_t>(gx);
            const auto iy = static_cast<int16_t>(gy);
            const auto iz = static_cast<int16_t>(gz);

            uint8_t r, g, b;
            sample_nv12_rgb(left_nv12, nw, nh, (u * nw) / dw, nv_y, r, g, b);

            const int64_t key = pack_key(ix, iy, iz);
            auto it = index_by_key_.find(key);
            if (it == index_by_key_.end()) {
                if (voxels_.size() >= max_voxels_) continue;
                Voxel vx;
                vx.ix = ix;
                vx.iy = iy;
                vx.iz = iz;
                vx.r = r;
                vx.g = g;
                vx.b = b;
                vx.hits = 1;
                vx.last_seen = frame_id_;
                vx.win_frame = frame_id_;
                vx.win_hits = vx.best_hits = 1;
                vx.confirmed_at = frame_id_;
                vx.win_sent = (min_hits_filter <= 1);
                vx.seq = vx.win_sent ? ++global_seq_ : 0;
                const uint32_t idx = static_cast<uint32_t>(voxels_.size());
                voxels_.push_back(vx);
                index_by_key_.emplace(key, idx);
            } else {
                Voxel &vx = voxels_[it->second];
                // Zamansal tutarlilik: gercek yuzey ardisik karelerde tekrar gorulur, gurultu rastgele
                // vokselleri tek tuk vurur. Her 12 karelik pencerede voksel en az min_hits_filter farkli
                // karede gorulurse (bir kez) tarayiciya gonderilir; canli harita bunu tazelik olarak kullanir.
                constexpr uint32_t kPencere = 12;
                if (vx.last_seen != frame_id_) {
                    if (frame_id_ - vx.win_frame >= kPencere) {
                        vx.win_frame = frame_id_;
                        vx.win_hits = 0;
                        vx.win_sent = false;
                    }
                    if (vx.win_hits < 255) ++vx.win_hits;
                    if (vx.hits < 250) ++vx.hits;
                    vx.best_hits = std::max(vx.best_hits, vx.win_hits);
                }
                vx.last_seen = frame_id_;
                // Renk yumusatma (EMA 1/4)
                vx.r = static_cast<uint8_t>((static_cast<int>(vx.r) * 3 + r) >> 2);
                vx.g = static_cast<uint8_t>((static_cast<int>(vx.g) * 3 + g) >> 2);
                vx.b = static_cast<uint8_t>((static_cast<int>(vx.b) * 3 + b) >> 2);
                const uint32_t gerek = static_cast<uint32_t>(std::clamp(min_hits_filter, 1, static_cast<int>(kPencere)));
                if (vx.win_hits >= gerek) vx.confirmed_at = frame_id_;
                if (!vx.win_sent && vx.win_hits >= gerek) {
                    vx.win_sent = true;
                    vx.seq = ++global_seq_;
                }
            }
        }
    }
}

std::vector<uint8_t> VoxelMap::serialize_delta(
    uint32_t since_seq, uint32_t max_count, int min_hits_filter, bool live) const {
    std::lock_guard<std::mutex> lock(mtx_);
    std::vector<uint8_t> out;
    const uint32_t cap = std::clamp<uint32_t>(max_count, 1, 15000);
    out.reserve(24 + std::min<size_t>(cap, 4096) * 12);

    // Reserve header first
    out.insert(out.end(), {'M', 'V', 'X', '1'});
    append_u32(out, 0); // placeholder for latest_seq_sent
    append_u32(out, 0); // placeholder for total_visible
    append_u32(out, 0); // placeholder for count
    append_u32(out, reset_epoch_);
    append_f32(out, voxel_size_);

    // Collect indices with seq > since_seq & hits >= min_hits_filter, ordered by seq ascending
    // so paginated polling catches up cleanly without skipping.
    std::vector<uint32_t> pending;
    uint32_t visible = 0;
    for (uint32_t i = 0; i < voxels_.size(); ++i) {
        const auto &vx = voxels_[i];
        if (!vx.seq || vx.best_hits < min_hits_filter) continue;
        if (live && frame_id_ - vx.confirmed_at > 16) continue;
        ++visible;
        if (vx.seq > since_seq) pending.push_back(i);
    }

    if (pending.size() > cap) {
        std::nth_element(pending.begin(), pending.begin() + cap, pending.end(),
            [&](uint32_t a, uint32_t b) { return voxels_[a].seq < voxels_[b].seq; });
        pending.resize(cap);
    }
    std::sort(pending.begin(), pending.end(),
        [&](uint32_t a, uint32_t b) { return voxels_[a].seq < voxels_[b].seq; });

    uint32_t last_seq = since_seq;
    for (uint32_t idx : pending) {
        const auto &vx = voxels_[idx];
        append_i16(out, vx.ix);
        append_i16(out, vx.iy);
        append_i16(out, vx.iz);
        out.push_back(vx.r);
        out.push_back(vx.g);
        out.push_back(vx.b);
        out.push_back(vx.hits);
        out.push_back(0);
        out.push_back(0);
        if (vx.seq > last_seq) last_seq = vx.seq;
    }

    const uint32_t count = static_cast<uint32_t>(pending.size());
    std::memcpy(out.data() + 4, &last_seq, 4);
    std::memcpy(out.data() + 8, &visible, 4);
    std::memcpy(out.data() + 12, &count, 4);
    return out;
}

std::vector<uint8_t> VoxelMap::serialize_ply(int min_hits_filter) const {
    std::lock_guard<std::mutex> lock(mtx_);
    std::vector<uint32_t> vis;
    vis.reserve(voxels_.size());
    for (uint32_t i = 0; i < voxels_.size(); ++i) {
        if (voxels_[i].seq && voxels_[i].best_hits >= min_hits_filter) vis.push_back(i);
    }

    std::ostringstream hdr;
    hdr << "ply\nformat binary_little_endian 1.0\n"
        << "comment Merlin T3 Stereo 3D Map\n"
        << "element vertex " << vis.size() << "\n"
        << "property float x\nproperty float y\nproperty float z\n"
        << "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        << "end_header\n";
    const std::string hs = hdr.str();

    std::vector<uint8_t> out;
    out.reserve(hs.size() + vis.size() * 15);
    out.insert(out.end(), hs.begin(), hs.end());
    for (uint32_t idx : vis) {
        const auto &vx = voxels_[idx];
        append_f32(out, vx.ix * voxel_size_);
        append_f32(out, vx.iy * voxel_size_);
        append_f32(out, vx.iz * voxel_size_);
        out.push_back(vx.r);
        out.push_back(vx.g);
        out.push_back(vx.b);
    }
    return out;
}

void VoxelMap::reset() {
    std::lock_guard<std::mutex> lock(mtx_);
    voxels_.clear();
    index_by_key_.clear();
    frame_id_ = 0;
    global_seq_ = 0;
    ++reset_epoch_;
}

uint32_t VoxelMap::visible_count(int min_hits_filter) const {
    std::lock_guard<std::mutex> lock(mtx_);
    uint32_t n = 0;
    for (const auto &vx : voxels_) {
        if (vx.seq && vx.best_hits >= min_hits_filter) ++n;
    }
    return n;
}

uint32_t VoxelMap::reset_epoch() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return reset_epoch_;
}

} // namespace merlin_stereo
