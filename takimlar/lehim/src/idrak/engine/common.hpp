#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace merlin_stereo {

struct CalibConfig {
    bool calibrated = false;
    std::string note;
    int width = 960;
    int height = 720;
    int ldc_ds_factor = 2;
    std::string ldc_left;
    std::string ldc_right;
    float fx = 1146.68f;
    float fy = 1150.90f;
    float cx = 480.0f;
    float cy = 360.0f;
    float baseline_m = 0.12f;
    float camera_pitch_deg = 0.0f;

    static CalibConfig load_yaml(const std::string &path) {
        CalibConfig c;
        const auto root = YAML::LoadFile(path);
        const auto base_dir = std::filesystem::path(path).parent_path();
        auto resolve = [&](const std::string &rel) {
            std::filesystem::path p(rel);
            return p.is_absolute() ? p.string() : (base_dir / p).string();
        };
        if (root["calibrated"]) c.calibrated = root["calibrated"].as<bool>();
        if (root["note"]) c.note = root["note"].as<std::string>();
        if (root["width"]) c.width = root["width"].as<int>();
        if (root["height"]) c.height = root["height"].as<int>();
        if (root["ldc_ds_factor"]) c.ldc_ds_factor = root["ldc_ds_factor"].as<int>();
        if (root["ldc_left"]) c.ldc_left = resolve(root["ldc_left"].as<std::string>());
        if (root["ldc_right"]) c.ldc_right = resolve(root["ldc_right"].as<std::string>());
        if (root["fx"]) c.fx = root["fx"].as<float>();
        if (root["fy"]) c.fy = root["fy"].as<float>();
        if (root["cx"]) c.cx = root["cx"].as<float>();
        if (root["cy"]) c.cy = root["cy"].as<float>();
        if (root["baseline_m"]) c.baseline_m = root["baseline_m"].as<float>();
        if (root["camera_pitch_deg"]) c.camera_pitch_deg = root["camera_pitch_deg"].as<float>();
        return c;
    }
};

struct RuntimeConfig {
    std::mutex mtx;
    int min_conf = 3;             // SDE confidence 0..7 (3: duz/karanlik yuzey gurultusunu keser)
    float z_min_m = 0.4f;
    float z_max_m = 8.0f;         // 4 cm tabanda 8 m ~ 4 px paralaks; otesi gurultu (isinsal cizgiler)
    float camera_pitch_deg = 0.0f; // Negatif = asagi egimli (ground mapping)
    float baseline_m = 0.12f;
    bool person_only = true;
    float score_thresh = 0.50f;   // 0.35 koltuk/cantayi insan sanabiliyordu (2026-12-20)
    int voxel_min_hits = 4;       // gurultu filtresi: voksel son 12 haritalama karesinin en az bu kadarinda gorulmeli
    // Mesafe kalibrasyonu (web arayuzunden, serit metre ile): sag goruntu yatay kaydirma + etkin taban
    float disp_shift_pending = 0.0f;   // uygulanacak ek kaydirma (px); oz-hizalama is parcacigi uygular
    float disp_shift_total = 0.0f;     // bu calismada uygulanan toplam kaydirma (bilgi)
    bool kalibre_kaydet = false;       // true: baseline_m + hizalama dosyaya yazilsin
};

struct PoseSnapshot {
    bool connected = false;
    bool armed = false;
    uint8_t system_status = 0;
    std::string flight_mode = "UNKNOWN";
    std::string pose_mode = "camera"; // "ekf" | "attitude" | "camera"
    float roll_deg = 0.0f;
    float pitch_deg = 0.0f;
    float yaw_deg = 0.0f;
    std::array<float, 3> pos_enu{0.0f, 0.0f, 0.0f};
    std::array<float, 3> cam_pos_enu{0.0f, 0.0f, 0.0f};
    // Row-major 3x3 rotation: P_enu = cam_R_enu * P_cam + cam_pos_enu
    // Camera optical frame: +X right, +Y down, +Z forward. ENU: +X East, +Y North, +Z Up.
    std::array<float, 9> cam_R_enu{
        1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, -1.0f, 0.0f
    };
    double lat = 0.0;
    double lon = 0.0;
    float rel_alt_m = 0.0f;
    int vo_inlier = -1;   // gorsel odometri: dogrulanan nokta (-1 = kullanilmiyor)
    float vo_ms = 0.0f;
    float vo_age_ms = -1.0f;

    bool konum_var() const {
        return connected && (pose_mode == "ekf" || (pose_mode == "vo" && vo_inlier > 0));
    }

    inline void cam_to_world(float xc, float yc, float zc,
                             float &xw, float &yw, float &zw) const {
        xw = cam_R_enu[0] * xc + cam_R_enu[1] * yc + cam_R_enu[2] * zc + cam_pos_enu[0];
        yw = cam_R_enu[3] * xc + cam_R_enu[4] * yc + cam_R_enu[5] * zc + cam_pos_enu[1];
        zw = cam_R_enu[6] * xc + cam_R_enu[7] * yc + cam_R_enu[8] * zc + cam_pos_enu[2];
    }
};

struct Track3D {
    int track_id = 0;
    int class_id = 0;
    int coco_id = 1;
    std::string label = "person";
    float score = 0.0f;
    // Normalized [0, 1] bounding box in rectified left image
    float nx1 = 0.0f, ny1 = 0.0f, nx2 = 0.0f, ny2 = 0.0f;
    bool has_depth = false;
    float disp_px = 0.0f;
    float distance_m = 0.0f;
    float sigma_z_m = 0.0f;
    float conf_avg = 0.0f;
    int disp_samples = 0;
    std::array<float, 3> cam_xyz{0.0f, 0.0f, 0.0f};
    std::array<float, 3> world_enu{0.0f, 0.0f, 0.0f};
};

struct TelemetrySnapshot {
    std::string run_mode = "live";
    std::string model_name = "s";
    bool calibrated = false;
    std::string calib_note;
    int stereo_w = 960;
    int stereo_h = 720;
    int disp_max = 127;
    float fx = 1146.68f;
    float fy = 1150.90f;
    float cx = 480.0f;
    float cy = 360.0f;
    float baseline_m = 0.12f;
    float camera_pitch_deg = 0.0f;
    int min_conf = 2;
    float z_min_m = 0.4f;
    float z_max_m = 8.0f;
    bool person_only = true;
    int voxel_min_hits = 4;
    float voxel_size_m = 0.10f;
    uint32_t voxel_count = 0;
    uint32_t reset_epoch = 0;
    double capture_s = 0.0;
    bool depth_match = false;
    float fps_sde = 0.0f;
    float fps_yolo = 0.0f;
    float fps_map = 0.0f;
    float yolo_ms = 0.0f;
    float center_depth_m = 0.0f;
    PoseSnapshot mavlink;
    std::vector<Track3D> tracks;
};

} // namespace merlin_stereo
