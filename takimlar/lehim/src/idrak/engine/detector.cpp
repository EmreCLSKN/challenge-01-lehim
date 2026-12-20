#include "detector.hpp"

#include <arm-tidl/rt/inc/itidl_rt.h>
#include <edgeai-apps-utils/edgeai_dl_pre_proc_armv8_utils.h>
#include <onnxruntime_cxx_api.h>
#include <tidl_provider_factory.h>
#include <yaml-cpp/yaml.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <unistd.h>

namespace merlin_stereo {

namespace {

constexpr int kOutRows = 200;

std::string resolve_model_dir(const std::string &kind) {
    if (kind == "nano" || kind == "yolox-nano") {
        return "/opt/model_zoo/ONR-OD-8200-yolox-nano-lite-mmdet-coco-416x416";
    }
    if (kind == "s" || kind == "yolox-s") {
        return "/opt/model_zoo/ONR-OD-8220-yolox-s-lite-mmdet-coco-640x640";
    }
    if (std::filesystem::is_directory(kind)) {
        return kind;
    }
    throw std::invalid_argument("Bilinmeyen model turu: " + kind);
}

void verify_tidl_profile(const std::string &path) {
    if (path.empty()) throw std::runtime_error("ORT profil dosyasi olusturulamadi");
    const auto events = YAML::LoadFile(path);
    unsigned tidl = 0;
    for (const auto &ev : events) {
        if (ev["cat"].as<std::string>("") != "Node") continue;
        const auto args = ev["args"];
        if (!args || !args["provider"]) continue;
        const auto provider = args["provider"].as<std::string>();
        if (provider != "TIDLExecutionProvider") {
            std::filesystem::remove(path);
            throw std::runtime_error("TIDL disi dugum bulundu (CPU fallback yasak): " + provider);
        }
        ++tidl;
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    if (!tidl) throw std::runtime_error("Isinma profilinde hic TIDL dugumu yok");
    std::fprintf(stderr, "YOLOX TIDL dogrulandi: dugum=%u, CPU=0\n", tidl);
}

// TI ARMv8 optimize NV12 -> BGR NCHW uint8 donusturucu (tiovxdlpreproc ile birebir uyumlu)
void nv12_to_bgr_nchw_ti(const uint8_t *nv12, int src_w, int src_h, uint8_t *dst_nchw, int side) {
    dlPreProcessImageParams p{};
    p.channel_order = DL_PRE_PROC_ARMV8_CHANNEL_ORDER_NCHW;
    p.tensor_format = DL_PRE_PROC_ARMV8_TENSOR_FORMAT_BGR;
    p.tensor_data_type = 3; // VX_TYPE_UINT8
    p.input_width = src_w;
    p.input_height = src_h;
    p.in_stride_y = src_w;
    p.in_img_target_ptr[0] = const_cast<uint8_t *>(nv12);
    p.in_img_target_ptr[1] = const_cast<uint8_t *>(nv12 + static_cast<size_t>(src_w) * src_h);
    p.output_dimensions[0] = side;
    p.output_dimensions[1] = side;
    p.output_dimensions[2] = 3;
    p.output_dimensions[3] = 1;
    p.out_tensor_target_ptr = dst_nchw;
    p.scale[0] = p.scale[1] = p.scale[2] = 1.0f;
    dlPreProcess_NV12_image(&p);
}

} // namespace

struct Detector::Impl {
    std::string kind;
    int side = 640;
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "merlin-stereo-yolox"};
    // Ters yikim sirasi: input -> shared -> session (TIDLRT bellegi session'dan once serbest kalir).
    Ort::Session session{nullptr};
    std::unique_ptr<void, decltype(&TIDLRT_freeSharedMem)> shared{nullptr, TIDLRT_freeSharedMem};
    uint8_t *pixels = nullptr;
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input{nullptr};
    std::array<int, 80> coco{};
    std::array<std::string, 80> names{};
    std::vector<uint8_t> resize_tmp;

    Impl(const std::string &model_kind, int core_number) : kind(model_kind) {
        const std::string root = resolve_model_dir(model_kind);
        const auto config = YAML::LoadFile(root + "/param.yaml");
        const auto categories = YAML::LoadFile(root + "/dataset.yaml")["categories"];

        const auto in_shape = config["session"]["input_details"][0]["shape"];
        side = in_shape[2].as<int>();
        if (side != in_shape[3].as<int>() || (side != 416 && side != 640)) {
            throw std::runtime_error("Beklenmeyen YOLOX giris boyutu: " + std::to_string(side));
        }

        std::map<int, std::string> labels;
        for (const auto &entry : categories) {
            labels.emplace(entry["id"].as<int>(), entry["name"].as<std::string>());
        }
        const auto ids = config["metric"]["label_offset_pred"];
        for (int i = 0; i < 80; ++i) {
            coco[i] = ids[i].as<int>();
            names[i] = labels.at(coco[i]);
        }

        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(1).SetInterOpNumThreads(1);
        so.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
        const std::string prof_prefix = "/tmp/merlin_stereo_ort_" + std::to_string(getpid());
        so.EnableProfiling(prof_prefix.c_str());

        c_api_tidl_options ti{};
        Ort::ThrowOnError(OrtSessionsOptionsSetDefault_Tidl(&ti));
        const std::string folder = root + "/artifacts";
        if (folder.size() >= sizeof(ti.artifacts_folder)) {
            throw std::runtime_error("TIDL artifacts yolu cok uzun");
        }
        std::memcpy(ti.artifacts_folder, folder.c_str(), folder.size() + 1);
        ti.core_number = core_number;
        Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_Tidl(so, &ti));

        const std::string model_path = root + "/" + config["session"]["model_path"].as<std::string>();
        session = Ort::Session(env, model_path.c_str(), so);

        const size_t total_bytes = static_cast<size_t>(3) * side * side;
        shared.reset(TIDLRT_allocSharedMem(128, total_bytes));
        if (!shared || !TIDLRT_isSharedMem(shared.get())) {
            throw std::runtime_error("TIDLRT_allocSharedMem basarisiz");
        }
        pixels = static_cast<uint8_t *>(shared.get());
        const int64_t dims[4] = {1, 3, side, side};
        input = Ort::Value::CreateTensor<uint8_t>(memory, pixels, total_bytes, dims, 4);

        // Isinma calistirmasi + sifir-CPU node dogrulamasi
        std::fill_n(pixels, total_bytes, uint8_t{114});
        run();
        Ort::AllocatorWithDefaultOptions alloc;
        const auto profile_file = session.EndProfilingAllocated(alloc);
        verify_tidl_profile(profile_file.get() ? profile_file.get() : "");
        std::fill_n(pixels, total_bytes, uint8_t{114});
        std::fprintf(stderr, "YOLOX-%s (%dx%d, C7x core=%d) hazir.\n",
                     kind.c_str(), side, side, core_number);
    }

    std::vector<Ort::Value> run() {
        const char *in_names[] = {"inputNet_IN"};
        const char *out_names[] = {"dets", "labels"};
        auto values = session.Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 2);
        const auto boxes = values.at(0).GetTensorTypeAndShapeInfo();
        const auto labels = values.at(1).GetTensorTypeAndShapeInfo();
        if (boxes.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            boxes.GetShape() != std::vector<int64_t>{kOutRows, 5} ||
            labels.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
            labels.GetShape() != std::vector<int64_t>{kOutRows}) {
            throw std::runtime_error("YOLOX cikis tensor bicimi beklenen degil");
        }
        return values;
    }
};

Detector::Detector(const std::string &model_kind, int core_number)
    : impl(std::make_unique<Impl>(model_kind, core_number)) {}

Detector::~Detector() = default;

int Detector::model_side() const { return impl->side; }
const std::string &Detector::model_kind() const { return impl->kind; }
const std::string &Detector::label_name(int class_id) const {
    static const std::string unknown = "unknown";
    if (class_id < 0 || class_id >= 80) return unknown;
    return impl->names[class_id];
}
int Detector::coco_id(int class_id) const {
    if (class_id < 0 || class_id >= 80) return -1;
    return impl->coco[class_id];
}

std::vector<takip::Kutu> Detector::detect_nv12(
    const uint8_t *nv12, int src_w, int src_h, float threshold, bool person_only) {
    const int side = impl->side;
    const size_t plane = static_cast<size_t>(side) * side;
    uint8_t *b = impl->pixels;
    uint8_t *g = impl->pixels + plane;
    uint8_t *r = impl->pixels + 2 * plane;

    // Kenar dolgulu olcek: en-boy oranini koruyarak sol-ust koseye yerlestir
    const float scale = std::min(static_cast<float>(side) / src_w, static_cast<float>(side) / src_h);
    const int rw = std::max(2, static_cast<int>(std::lround(src_w * scale)) & ~1);
    const int rh = std::max(2, static_cast<int>(std::lround(src_h * scale)) & ~1);

    if (src_w == rw && src_h == rh && src_w == side) {
        nv12_to_bgr_nchw_ti(nv12, src_w, src_h, impl->pixels, side);
    } else {
        // Y ve UV'yi ayri boyutlandirmak yerine BGR'ye cevirip INTER_LINEAR ile kucult
        cv::Mat nv12_mat(src_h * 3 / 2, src_w, CV_8UC1, const_cast<uint8_t *>(nv12));
        cv::Mat bgr, resized;
        cv::cvtColor(nv12_mat, bgr, cv::COLOR_YUV2BGR_NV12);
        cv::resize(bgr, resized, cv::Size(rw, rh), 0, 0, cv::INTER_LINEAR);
        for (int y = 0; y < rh; ++y) {
            const uint8_t *row = resized.ptr<uint8_t>(y);
            uint8_t *br = b + y * side;
            uint8_t *gr = g + y * side;
            uint8_t *rr = r + y * side;
            for (int x = 0; x < rw; ++x) {
                br[x] = row[3 * x];
                gr[x] = row[3 * x + 1];
                rr[x] = row[3 * x + 2];
            }
        }
    }

    // Alt ve sag dolgu 114 sabit kalir (y < rh, x < rw disi constructor'da dolduruldu;
    // rw == side degilse sag seridi guvenle 114'te tut)
    if (rw < side) {
        for (int c = 0; c < 3; ++c) {
            uint8_t *cp = impl->pixels + c * plane;
            for (int y = 0; y < rh; ++y) {
                std::fill(cp + y * side + rw, cp + (y + 1) * side, uint8_t{114});
            }
        }
    }

    auto values = impl->run();
    const float *boxes = values[0].GetTensorData<float>();
    const int64_t *labels = values[1].GetTensorData<int64_t>();

    std::vector<takip::Kutu> out;
    const float inv_scale = 1.0f / scale;
    for (int i = 0; i < kOutRows; ++i) {
        const float *bx = boxes + 5 * i;
        const int64_t cid = labels[i];
        if (cid < 0 || cid >= 80) continue;
        if (person_only && cid != 0) continue;
        const float score = bx[4];
        if (score < threshold || score > 1.0f) continue;
        if (!std::isfinite(bx[0]) || !std::isfinite(bx[1]) ||
            !std::isfinite(bx[2]) || !std::isfinite(bx[3])) continue;

        const float x1 = std::clamp(bx[0], 0.0f, static_cast<float>(rw)) * inv_scale;
        const float y1 = std::clamp(bx[1], 0.0f, static_cast<float>(rh)) * inv_scale;
        const float x2 = std::clamp(bx[2], 0.0f, static_cast<float>(rw)) * inv_scale;
        const float y2 = std::clamp(bx[3], 0.0f, static_cast<float>(rh)) * inv_scale;
        if (x2 > x1 + 2.0f && y2 > y1 + 2.0f) {
            out.push_back({static_cast<int>(cid), score, x1, y1, x2, y2});
        }
    }
    return out;
}

} // namespace merlin_stereo
