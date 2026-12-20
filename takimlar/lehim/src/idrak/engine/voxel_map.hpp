#pragma once

#include "common.hpp"
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace merlin_stereo {

struct Voxel {
    int16_t ix = 0;
    int16_t iy = 0;
    int16_t iz = 0;
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
    uint8_t hits = 0;
    uint32_t seq = 0;
    uint32_t last_seen = 0;
    uint32_t confirmed_at = 0;
    uint8_t best_hits = 0;
    uint32_t win_frame = 0;   // tutarlilik penceresinin basladigi haritalama karesi
    uint8_t win_hits = 0;     // bu pencerede kac farkli karede goruldu
    bool win_sent = false;    // bu pencerede tarayiciya gonderildi mi
};

class VoxelMap {
public:
    VoxelMap(float voxel_size_m = 0.10f, size_t max_voxels = 100000);

    void integrate(
        const int16_t *disp_raw, int dw, int dh,
        const uint8_t *left_nv12, int nw, int nh,
        const CalibConfig &calib,
        float baseline_m,
        int min_conf,
        float z_min_m,
        float z_max_m,
        int min_hits_filter,
        const PoseSnapshot &pose,
        int stride = 4);

    // "MVX1" ikili delta paketi uretir (yapi sonu: 24 B baslik + N*12 B voksel)
    std::vector<uint8_t> serialize_delta(uint32_t since_seq, uint32_t max_count, int min_hits_filter, bool live = false) const;

    // Gorunur voksellerden ikili little-endian PLY uretir
    std::vector<uint8_t> serialize_ply(int min_hits_filter) const;

    void reset();
    uint32_t visible_count(int min_hits_filter) const;
    uint32_t reset_epoch() const;
    float voxel_size() const { return voxel_size_; }

private:
    static int64_t pack_key(int16_t ix, int16_t iy, int16_t iz);
    void evict_oldest_locked(size_t target_keep);

    mutable std::mutex mtx_;
    float voxel_size_ = 0.10f;
    float inv_voxel_ = 10.0f;
    size_t max_voxels_ = 100000;
    uint32_t frame_id_ = 0;
    uint32_t global_seq_ = 0;
    uint32_t reset_epoch_ = 1;
    std::vector<Voxel> voxels_;
    std::unordered_map<int64_t, uint32_t> index_by_key_;
};

} // namespace merlin_stereo
