#pragma once

#include "../takip/iz.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace merlin_stereo {

class Detector {
public:
    // model_kind: "s" (YOLOX-S 640x640) veya "nano" (YOLOX-Nano 416x416)
    explicit Detector(const std::string &model_kind = "s", int core_number = 1);
    ~Detector();

    Detector(const Detector &) = delete;
    Detector &operator=(const Detector &) = delete;

    int model_side() const;
    const std::string &model_kind() const;
    const std::string &label_name(int class_id) const;
    int coco_id(int class_id) const;

    // NV12 (src_w x src_h) girisini BGR NCHW uint8 paylaşımlı belleğe doldurur ve calistirir.
    // Donen Kutu koordinatlari [0, src_w] x [0, src_h] olcegindedir.
    std::vector<takip::Kutu> detect_nv12(
        const uint8_t *nv12,
        int src_w,
        int src_h,
        float threshold,
        bool person_only);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace merlin_stereo
