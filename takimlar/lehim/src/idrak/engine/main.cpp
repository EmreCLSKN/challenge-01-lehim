#include "common.hpp"
#include "detector.hpp"
#include "fusion.hpp"
#include "http_server.hpp"
#include "mavlink_pose.hpp"
#include "vo.hpp"
#include "konum.hpp"
#include "voxel_map.hpp"

#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/gst.h>
#include <gst/video/video.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/calib3d.hpp>
#include <yaml-cpp/yaml.h>
#include <linux/videodev2.h>
#include <sys/ioctl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <ctime>
#include <fcntl.h>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace merlin_stereo {

namespace {

std::atomic<bool> g_stop{false};
std::atomic<bool> g_sigint_handled{false};
GMainLoop *g_loop = nullptr;

double mono_sec() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

void on_signal(int signum) {
    if (signum == SIGINT) {
        if (g_sigint_handled.exchange(true)) {
            return; // R5F VISS/SDE nesne sizintisini onlemek icin ikinci SIGINT'i yok say
        }
    }
    // Sinyal isleyicide sadece atomik bayrak (g_idle_add sinyal-guvenli degil); ana dongu
    // g_timeout_add ile 100 ms'de bir g_stop'a bakip kendini durdurur.
    g_stop.store(true);
}

struct Options {
    std::string calib_path = "/home/gemstone/merlin/stereo/kalibrasyon/stereo.yaml";
    std::string model = "s";
    std::string web_dir = "/home/gemstone/merlin/stereo/web";
    std::string sensor_name = "SENSOR_SONY_IMX219_RPI";
    std::string dcc_viss = "/opt/imaging/imx219/linear/dcc_viss_10b_1640x1232.bin";
    std::string dcc_2a = "/opt/imaging/imx219/linear/dcc_2a_10b_1640x1232.bin";
    int cam_w = 1640;
    int cam_h = 1232;
    int c7x_core = 2;
    // Kalibrasyonsuz hizalama (kalibrasyon/hizala.py -> hiza.yaml): sag goruntu SDE'den once CPU'da afin
    // donusumle duzeltilir. (MSC roi-* pad ayarlari bu eklenti surumunde etkisiz, LDC TIDL ile ayni surecte takiliyor.)
    std::string align_file;
    std::string align_save;  // oz-hizalama sonucunun kaydedilecegi yer (bos = kaydetme)
    std::string left_dev;
    std::string left_subdev;
    std::string right_dev;
    std::string right_subdev;
    std::string synth_left;
    std::string synth_right;
    int fps = 25;
    int disp_max = 127;
    int port = 8090;
    int rtsp_port = 8554;
    int mavlink_port = 14550;
    int duration_sec = 0;
    float voxel_size = 0.08f;
    size_t max_voxels = 100000;
    bool no_stream = false;
    bool person_only = true;
    bool has_pitch_override = false;
    float pitch_override = 0.0f;
    bool has_baseline_override = false;
    float baseline_override = 0.12f;
};

Options parse_args(int argc, char **argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Eksik parametre: ") + flag);
            return argv[++i];
        };
        if (a == "--calib") o.calib_path = next("--calib");
        else if (a == "--model") o.model = next("--model");
        else if (a == "--web-dir") o.web_dir = next("--web-dir");
        else if (a == "--sensor-name") o.sensor_name = next("--sensor-name");
        else if (a == "--dcc-viss") o.dcc_viss = next("--dcc-viss");
        else if (a == "--dcc-2a") o.dcc_2a = next("--dcc-2a");
        else if (a == "--cam-width") o.cam_w = std::stoi(next("--cam-width"));
        else if (a == "--cam-height") o.cam_h = std::stoi(next("--cam-height"));
        else if (a == "--c7x-core") o.c7x_core = std::stoi(next("--c7x-core"));
        else if (a == "--align") o.align_file = next("--align");
        else if (a == "--align-save") o.align_save = next("--align-save");
        else if (a == "--left-dev") o.left_dev = next("--left-dev");
        else if (a == "--left-subdev") o.left_subdev = next("--left-subdev");
        else if (a == "--right-dev") o.right_dev = next("--right-dev");
        else if (a == "--right-subdev") o.right_subdev = next("--right-subdev");
        else if (a == "--synthetic-nv12") {
            o.synth_left = next("--synthetic-nv12 L");
            o.synth_right = next("--synthetic-nv12 R");
        }
        else if (a == "--fps") o.fps = std::stoi(next("--fps"));
        else if (a == "--disparity-max") o.disp_max = std::stoi(next("--disparity-max"));
        else if (a == "--port") o.port = std::stoi(next("--port"));
        else if (a == "--rtsp-port") o.rtsp_port = std::stoi(next("--rtsp-port"));
        else if (a == "--mavlink-port") o.mavlink_port = std::stoi(next("--mavlink-port"));
        else if (a == "--duration") o.duration_sec = std::stoi(next("--duration"));
        else if (a == "--voxel-size") o.voxel_size = std::stof(next("--voxel-size"));
        else if (a == "--max-voxels") o.max_voxels = static_cast<size_t>(std::stoul(next("--max-voxels")));
        else if (a == "--camera-pitch") { o.has_pitch_override = true; o.pitch_override = std::stof(next("--camera-pitch")); }
        else if (a == "--baseline") { o.has_baseline_override = true; o.baseline_override = std::stof(next("--baseline")); }
        else if (a == "--no-stream") o.no_stream = true;
        else if (a == "--all-classes") o.person_only = false;
        else if (a == "--person-only") o.person_only = true;
        else throw std::runtime_error("Bilinmeyen secenek: " + a);
    }
    return o;
}

// 256 seviyeli Turbo renk haritasi -> BT.601 full-range (Y, U, V) onceden hesapli tablo
struct TurboYuv {
    std::array<uint8_t, 256> y, u, v;
};

TurboYuv make_turbo_yuv() {
    TurboYuv t{};
    // Turbo 11 durakli RGB polinomi yaklasimi [0..1] (Mikhailov, Apache-2.0)
    auto clamp01 = [](double x) { return x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x); };
    auto cu8 = [](double x) -> uint8_t {
        int i = static_cast<int>(std::lround(x));
        return static_cast<uint8_t>(i < 0 ? 0 : (i > 255 ? 255 : i));
    };
    for (int i = 0; i < 256; ++i) {
        const double x = i / 255.0;
        const double x2 = x * x, x3 = x2 * x, x4 = x2 * x2, x5 = x3 * x2;
        const double r = clamp01(0.13572138 + 4.61539260*x - 42.66032258*x2 + 132.13108234*x3 - 152.94239396*x4 + 59.28637943*x5) * 255.0;
        const double g = clamp01(0.09140261 + 2.19418839*x + 4.84296658*x2 - 14.18503333*x3 + 4.27729857*x4 + 2.82956604*x5) * 255.0;
        const double b = clamp01(0.10667330 + 12.64194608*x - 60.58204836*x2 + 110.36276771*x3 - 89.90310912*x4 + 27.34824973*x5) * 255.0;
        t.y[i] = cu8(0.299 * r + 0.587 * g + 0.114 * b);
        t.u[i] = cu8(-0.168736 * r - 0.331264 * g + 0.5 * b + 128.0);
        t.v[i] = cu8(0.5 * r - 0.418688 * g - 0.081312 * b + 128.0);
    }
    return t;
}

void colorize_sde_to_nv12(
    const int16_t *disp_raw, int dw, int dh,
    int out_w, int out_h, int min_conf,
    const uint8_t *d2idx, const TurboYuv &lut, uint8_t *dst_nv12) {
    // Renk gercek mesafeye gore (log olcek, z_min kirmizi -> z_max mavi): d2idx[ham paralaks*16] -> 0..255
    uint8_t *yp = dst_nv12;
    uint8_t *uvp = dst_nv12 + out_w * out_h;
    for (int y = 0; y < out_h; ++y) {
        const int sy = (y * dh) / out_h;
        const int16_t *srow = disp_raw + sy * dw;
        uint8_t *yrow = yp + y * out_w;
        const bool do_uv = (y & 1) == 0;
        uint8_t *uvrow = do_uv ? (uvp + (y >> 1) * out_w) : nullptr;
        for (int x = 0; x < out_w; ++x) {
            const int sx = (x * dw) / out_w;
            const int16_t raw = srow[sx];
            const int conf = raw & 0x7;
            const int d16 = (raw >> 3) & 0x7FF;
            uint8_t Y = 22, U = 128, V = 128;
            if (conf >= min_conf && d16 > 4) {
                const int idx = d2idx[d16];
                Y = lut.y[idx];
                if (do_uv && (x & 1) == 0) {
                    U = lut.u[idx];
                    V = lut.v[idx];
                }
            }
            yrow[x] = Y;
            if (do_uv && (x & 1) == 0) {
                uvrow[x] = U;
                uvrow[x + 1] = V;
            }
        }
    }
}

struct SharedFrame {
    std::mutex mtx;
    std::condition_variable cv;
    std::vector<cv::Rect2f> maske;
    double maske_t = -1;
    std::vector<uint8_t> left_nv12;
    int nw = 640, nh = 480;
    uint64_t left_seq = 0;

    std::vector<int16_t> disp_raw;
    int dw = 0, dh = 0;
    uint64_t disp_seq = 0;

    // 2026-12-20: her kare cekim zamaniyla (PTS; SDE ciktisi sol karenin PTS'ini tasir) saklanir:
    // YOLO kutulari ve 3B harita AYNI anin derinligi + IMU yonelimiyle birlestirilir (hareket halinde kayma olmasin).
    GstClockTime left_pts = GST_CLOCK_TIME_NONE;
    double left_t = 0.0;                 // cekim ani, CLOCK_MONOTONIC sn
    GstClockTime disp_pts = GST_CLOCK_TIME_NONE;
    double disp_t = 0.0;
    struct SolKayit { GstClockTime pts = GST_CLOCK_TIME_NONE; std::vector<uint8_t> nv12; };
    struct DispKayit { GstClockTime pts = GST_CLOCK_TIME_NONE; std::vector<int16_t> d; };
    std::array<SolKayit, 8> sol_halka;
    std::array<DispKayit, 4> disp_halka;
    size_t sol_bas = 0, disp_bas = 0;

    // mtx tutulurken cagrilir
    const std::vector<uint8_t> *sol_bul(GstClockTime pts) const {
        if (!GST_CLOCK_TIME_IS_VALID(pts)) return nullptr;
        for (const auto &k : sol_halka)
            if (k.pts == pts && !k.nv12.empty()) return &k.nv12;
        return nullptr;
    }
    const std::vector<int16_t> *disp_bul(GstClockTime pts) const {
        if (!GST_CLOCK_TIME_IS_VALID(pts)) return nullptr;
        for (const auto &k : disp_halka)
            if (k.pts == pts && !k.d.empty()) return &k.d;
        return nullptr;
    }
};

std::atomic<double> g_cekim_gecikme_ms{0.0};  // cekim -> islemeye gelis (bilgi)

// Tamponun cekim ani (CLOCK_MONOTONIC sn): v4l2src surucu zamanini kullanir, PTS = cekim - base_time.
double cekim_ani(GstElement *el, GstClockTime pts) {
    const double simdi = mono_sec();
    if (!GST_CLOCK_TIME_IS_VALID(pts)) return simdi;
    const double t = static_cast<double>(gst_element_get_base_time(el) + pts) * 1e-9;
    if (!(t <= simdi + 0.01 && t > simdi - 2.0)) return simdi;  // baska saat: guvenme
    return t;
}

struct H264AppsrcStreamer {
    std::mutex mtx_;
    GstElement *pipe_ = nullptr;
    GstElement *appsrc_ = nullptr;
    GstClockTime pts_ns_ = 0;
    int fps_ = 15;
    std::string name_;

    ~H264AppsrcStreamer() { stop(); }

    void start(int rtsp_port, const std::string &path_name, int fps_in, int bitrate_bps) {
        fps_ = std::max(1, fps_in);
        name_ = path_name;
        pts_ns_ = 0;
        const char *level = (fps_ > 30) ? "4.2" : "4.1";

        std::ostringstream ss;
        ss << "appsrc name=src is-live=true format=time block=false max-buffers=1 leaky-type=downstream "
           << "caps=video/x-raw,format=NV12,width=640,height=480,framerate=" << fps_
           << "/1,interlace-mode=progressive,colorimetry=bt601 ! "
           << "v4l2h264enc extra-controls=controls,video_bitrate=" << bitrate_bps
           << ",frame_level_rate_control_enable=1,video_gop_size=" << fps_
           << ",h264_i_frame_period=" << fps_ << ",h264_profile=0 ! "
           << "video/x-h264,profile=baseline,level=(string)" << level << " ! h264parse config-interval=-1 ! "
           << "rtspclientsink location=rtsp://127.0.0.1:" << rtsp_port << "/" << path_name
           << " protocols=tcp latency=0";

        GError *err = nullptr;
        GstElement *p = gst_parse_launch(ss.str().c_str(), &err);
        if (!p || err) {
            std::string msg = err ? err->message : "bilinmeyen hata";
            if (err) g_error_free(err);
            if (p) gst_object_unref(p);
            throw std::runtime_error("RTSP akis hatti acilamadi (" + path_name + "): " + msg);
        }

        GstBus *bus = gst_element_get_bus(p);
        gst_bus_add_watch(bus, [](GstBus *, GstMessage *msg, gpointer) -> gboolean {
            if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_ERROR) {
                GError *e = nullptr;
                gchar *dbg = nullptr;
                gst_message_parse_error(msg, &e, &dbg);
                std::fprintf(stderr, "RTSP akis uyarisi [%s]: %s (%s)\n",
                             GST_OBJECT_NAME(GST_MESSAGE_SRC(msg)),
                             e ? e->message : "", dbg ? dbg : "");
                if (e) g_error_free(e);
                g_free(dbg);
            }
            return TRUE;
        }, nullptr);
        gst_object_unref(bus);

        GstElement *as = gst_bin_get_by_name(GST_BIN(p), "src");
        {
            std::lock_guard<std::mutex> lock(mtx_);
            pipe_ = p;
            appsrc_ = as;
        }
        gst_element_set_state(p, GST_STATE_PLAYING);
    }

    void push_nv12(const uint8_t *data, size_t len) {
        constexpr size_t expect = 640u * 480u * 3u / 2u;
        if (g_stop.load() || !data || len < expect) return;
        std::lock_guard<std::mutex> lock(mtx_);
        if (!appsrc_) return;
        GstBuffer *buf = gst_buffer_new_allocate(nullptr, expect, nullptr);
        GstMapInfo map{};
        if (gst_buffer_map(buf, &map, GST_MAP_WRITE)) {
            std::memcpy(map.data, data, expect);
            gst_buffer_unmap(buf, &map);
            const GstClockTime dur = GST_SECOND / static_cast<GstClockTime>(fps_);
            GST_BUFFER_PTS(buf) = pts_ns_;
            GST_BUFFER_DURATION(buf) = dur;
            pts_ns_ += dur;
            GstFlowReturn ret = gst_app_src_push_buffer(GST_APP_SRC(appsrc_), buf);
            (void)ret;
        } else {
            gst_buffer_unref(buf);
        }
    }

    void stop() {
        GstElement *as = nullptr;
        GstElement *p = nullptr;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            as = appsrc_;
            p = pipe_;
            appsrc_ = nullptr;
            pipe_ = nullptr;
        }
        if (as) {
            gst_app_src_end_of_stream(GST_APP_SRC(as));
            gst_object_unref(as);
        }
        if (p) {
            gst_element_set_state(p, GST_STATE_NULL);
            gst_object_unref(p);
        }
    }
};

struct DepthVizStreamer {
    H264AppsrcStreamer stream;
    TurboYuv lut = make_turbo_yuv();
    std::vector<uint8_t> scratch = std::vector<uint8_t>(640u * 480u * 3u / 2u);

    void start(int rtsp_port) {
        stream.start(rtsp_port, "stereo_depth", 15, 1500000);
    }

    std::array<uint8_t, 2048> d2idx{};
    float l_fxb = -1.0f, l_zmin = -1.0f, l_zmax = -1.0f;

    void push(const int16_t *disp_raw, int dw, int dh, int min_conf, float fxb, float zmin, float zmax) {
        if (g_stop.load() || !disp_raw) return;
        if (fxb != l_fxb || zmin != l_zmin || zmax != l_zmax) {
            l_fxb = fxb; l_zmin = zmin; l_zmax = zmax;
            const float a = std::log(std::max(0.05f, zmin)), b = std::log(std::max(zmin + 0.1f, zmax));
            for (int d16 = 0; d16 < 2048; ++d16) {
                const float d = d16 / 16.0f;
                const float z = (d > 0.01f) ? fxb / d : 1e6f;
                const float t = 1.0f - (std::log(std::max(1e-3f, z)) - a) / (b - a);
                d2idx[d16] = static_cast<uint8_t>(std::clamp(static_cast<int>(t * 255.0f), 0, 255));
            }
        }
        colorize_sde_to_nv12(disp_raw, dw, dh, 640, 480, min_conf, d2idx.data(), lut, scratch.data());
        stream.push_nv12(scratch.data(), scratch.size());
    }

    void stop() { stream.stop(); }
};

struct LeftSinkCtx {
    SharedFrame *sf = nullptr;
    H264AppsrcStreamer *stream = nullptr;
};

// --- Stereo kare esleme + yazilim senkronu (2026-12-20) ---
// Iki IMX219 donanim senkronu olmadan serbest calisiyor ve sag kare CPU duzeltmesi yuzunden ~25 ms gec geliyor.
// tiovxsde (GstAggregator) pedlerden SIRAYLA aldigi icin sol N bazen sag N-1 (50 ms once!) ile eslesiyordu ve
// kamera hareket edince derinlik bozuluyordu. Artik iki goz de appsink -> burada cekim zamanina (PTS) gore
// eslenir -> appsrc -> SDE. Ayrica faz_kilidi_dongusu sag sensorun kare suresini (vblank) ayarlayarak iki kamerayi
// ayni anda cekmeye kilitler.
struct StereoEsleme {
    std::mutex mtx;
    GstElement *left_src = nullptr;
    GstElement *right_src = nullptr;
    int w = 0, h = 0;
    GstClockTime periyot = GST_SECOND / 20;
    std::deque<GstBuffer *> sol, sag;
    std::atomic<double> faz_son_ms{0.0};   // son cift: sag - sol cekim zamani (ms)
    std::atomic<double> faz_ort_ms{0.0};   // |fark| EMA (bilgi)
    // Faz kilidi oturmadan once PTS'ler esit gorunse bile fiziksel cekimler farkli olabilir.
    std::mutex faz_mtx;
    std::deque<std::pair<GstClockTime, double>> faz;
    bool es_zamanli(GstClockTime pts) {
        std::lock_guard<std::mutex> l(faz_mtx);
        for (const auto &f : faz) if (f.first == pts) return std::abs(f.second) <= 5.;
        return false;
    }
    std::atomic<uint64_t> cift{0}, atilan_sol{0}, atilan_sag{0};
};

void esle_ve_gonder_locked(StereoEsleme &e) {
    const gint64 tol = static_cast<gint64>(e.periyot / 2);
    while (!e.sol.empty() && !e.sag.empty()) {
        GstBuffer *l = e.sol.front();
        GstBuffer *r = e.sag.front();
        gint64 dt = 0;
        if (GST_BUFFER_PTS_IS_VALID(l) && GST_BUFFER_PTS_IS_VALID(r))
            dt = static_cast<gint64>(GST_BUFFER_PTS(r)) - static_cast<gint64>(GST_BUFFER_PTS(l));
        if (dt > tol) {          // sol kare, gelen sag kareden cok eski: esi gelmeyecek
            e.sol.pop_front();
            gst_buffer_unref(l);
            ++e.atilan_sol;
            continue;
        }
        if (dt < -tol) {         // sag kare eski
            e.sag.pop_front();
            gst_buffer_unref(r);
            ++e.atilan_sag;
            continue;
        }
        e.sol.pop_front();
        e.sag.pop_front();
        if (GST_BUFFER_PTS_IS_VALID(l) && GST_BUFFER_PTS_IS_VALID(r)) {
            std::lock_guard<std::mutex> lock(e.faz_mtx);
            e.faz.emplace_back(GST_BUFFER_PTS(l), dt * 1e-6);
            if (e.faz.size() > 16) e.faz.pop_front();
        }
        GST_BUFFER_PTS(r) = GST_BUFFER_PTS(l);
        GST_BUFFER_DTS(r) = GST_BUFFER_DTS(l);
        GST_BUFFER_DURATION(r) = GST_BUFFER_DURATION(l);
        const double ms = static_cast<double>(dt) / 1e6;
        e.faz_son_ms.store(ms);
        e.faz_ort_ms.store(0.9 * e.faz_ort_ms.load() + 0.1 * std::fabs(ms));
        ++e.cift;
        gst_app_src_push_buffer(GST_APP_SRC(e.left_src), l);
        gst_app_src_push_buffer(GST_APP_SRC(e.right_src), r);
    }
    while (e.sol.size() > 3) { gst_buffer_unref(e.sol.front()); e.sol.pop_front(); ++e.atilan_sol; }
    while (e.sag.size() > 3) { gst_buffer_unref(e.sag.front()); e.sag.pop_front(); ++e.atilan_sag; }
}

void esleme_ekle(StereoEsleme &e, GstBuffer *b, bool sol_goz) {
    std::lock_guard<std::mutex> lk(e.mtx);
    if (g_stop.load() || !e.left_src || !e.right_src) {
        gst_buffer_unref(b);
        return;
    }
    (sol_goz ? e.sol : e.sag).push_back(b);
    esle_ve_gonder_locked(e);
}

void esleme_bosalt(StereoEsleme &e) {
    std::lock_guard<std::mutex> lk(e.mtx);
    for (auto *b : e.sol) gst_buffer_unref(b);
    for (auto *b : e.sag) gst_buffer_unref(b);
    e.sol.clear();
    e.sag.clear();
}

GstFlowReturn left_raw_push(StereoEsleme *e, GstSample *smp) {
    if (!smp) return GST_FLOW_OK;
    if (g_stop.load()) {
        gst_sample_unref(smp);
        return GST_FLOW_OK;
    }
    GstBuffer *in = gst_sample_get_buffer(smp);
    const int W = e->w, H = e->h;
    gsize off_y = 0, off_uv = static_cast<gsize>(W) * H;
    gint st_y = W, st_uv = W;
    if (GstVideoMeta *vm = gst_buffer_get_video_meta(in)) {
        off_y = vm->offset[0]; off_uv = vm->offset[1];
        st_y = vm->stride[0]; st_uv = vm->stride[1];
    }
    GstMapInfo mi{};
    if (!gst_buffer_map(in, &mi, GST_MAP_READ)) {
        gst_sample_unref(smp);
        return GST_FLOW_OK;
    }
    if (mi.size < off_uv + static_cast<gsize>(st_uv) * (H / 2) || mi.size < off_y + static_cast<gsize>(st_y) * H) {
        gst_buffer_unmap(in, &mi);
        gst_sample_unref(smp);
        return GST_FLOW_OK;
    }
    GstBuffer *out = gst_buffer_new_allocate(nullptr, static_cast<gsize>(W) * H * 3 / 2, nullptr);
    GstMapInfo mo{};
    gst_buffer_map(out, &mo, GST_MAP_WRITE);
    for (int y = 0; y < H; ++y)
        std::memcpy(mo.data + static_cast<size_t>(y) * W, mi.data + off_y + static_cast<size_t>(y) * st_y, W);
    uint8_t *uv = mo.data + static_cast<size_t>(W) * H;
    for (int y = 0; y < H / 2; ++y)
        std::memcpy(uv + static_cast<size_t>(y) * W, mi.data + off_uv + static_cast<size_t>(y) * st_uv, W);
    gst_buffer_unmap(out, &mo);
    GST_BUFFER_PTS(out) = GST_BUFFER_PTS(in);
    GST_BUFFER_DTS(out) = GST_BUFFER_DTS(in);
    GST_BUFFER_DURATION(out) = GST_BUFFER_DURATION(in);
    gst_buffer_unmap(in, &mi);
    gst_sample_unref(smp);
    esleme_ekle(*e, out, true);
    return GST_FLOW_OK;
}
GstFlowReturn on_left_raw(GstAppSink *sink, gpointer user) {
    return left_raw_push(static_cast<StereoEsleme *>(user), gst_app_sink_pull_sample(sink));
}
GstFlowReturn on_left_raw_preroll(GstAppSink *sink, gpointer user) {
    return left_raw_push(static_cast<StereoEsleme *>(user), gst_app_sink_pull_preroll(sink));
}

// Sag sensorun kare suresini (vblank) her ciftte biraz ayarlayip cekim anini sola kilitler (P denetleyici).
// sag gec cekiyorsa (fark > 0) sag kareyi kisalt. 0.15 kazanc: hata her karede ~%15 azalir, ~1 sn'de oturur.
void faz_kilidi_dongusu(const std::string &r_sub, int cam_w, StereoEsleme &e) {
    if (std::getenv("MERLIN_FAZ_KILIDI_KAPALI")) {
        std::fprintf(stderr, "Senkron: faz kilidi kapali (MERLIN_FAZ_KILIDI_KAPALI)\n");
        return;
    }
    const int fd = ::open(r_sub.c_str(), O_RDWR);
    if (fd < 0) {
        std::fprintf(stderr, "Senkron: %s acilamadi, faz kilidi yok\n", r_sub.c_str());
        return;
    }
    v4l2_control vb{V4L2_CID_VBLANK, 0}, hb{V4L2_CID_HBLANK, 0};
    v4l2_ext_control xc{};
    xc.id = V4L2_CID_PIXEL_RATE;
    v4l2_ext_controls xcs{};
    xcs.which = V4L2_CTRL_WHICH_CUR_VAL;
    xcs.count = 1;
    xcs.controls = &xc;
    if (::ioctl(fd, VIDIOC_G_CTRL, &vb) != 0 || ::ioctl(fd, VIDIOC_G_CTRL, &hb) != 0 ||
        ::ioctl(fd, VIDIOC_G_EXT_CTRLS, &xcs) != 0 || xc.value64 <= 0) {
        std::fprintf(stderr, "Senkron: sensor kontrolleri okunamadi, faz kilidi yok\n");
        ::close(fd);
        return;
    }
    const int vb_nom = vb.value;
    const double satir_s = static_cast<double>(cam_w + hb.value) / static_cast<double>(xc.value64);
    std::fprintf(stderr, "Senkron: faz kilidi acik (sag vblank %d satir, satir %.2f us)\n", vb_nom, satir_s * 1e6);
    int vb_son = vb_nom;
    uint64_t son_cift = 0;
    auto son_log = std::chrono::steady_clock::now();
    while (!g_stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        const uint64_t c = e.cift.load();
        if (c == son_cift) continue;
        son_cift = c;
        const double faz = e.faz_son_ms.load();
        int hedef = vb_nom;
        if (std::fabs(faz) > 0.25) hedef = vb_nom - static_cast<int>(std::lround(0.15 * faz * 1e-3 / satir_s));
        hedef = std::clamp(hedef, vb_nom - 300, vb_nom + 300);
        if (hedef != vb_son) {
            v4l2_control w{V4L2_CID_VBLANK, hedef};
            if (::ioctl(fd, VIDIOC_S_CTRL, &w) == 0) vb_son = hedef;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now - son_log > std::chrono::seconds(10)) {
            son_log = now;
            std::fprintf(stderr, "Senkron: sag-sol cekim farki %.2f ms (ort |fark| %.2f ms), cift %llu, atilan sol %llu sag %llu, sag vblank %d\n",
                         faz, e.faz_ort_ms.load(), static_cast<unsigned long long>(c),
                         static_cast<unsigned long long>(e.atilan_sol.load()),
                         static_cast<unsigned long long>(e.atilan_sag.load()), vb_son);
        }
    }
    v4l2_control w{V4L2_CID_VBLANK, vb_nom};
    ::ioctl(fd, VIDIOC_S_CTRL, &w);
    ::close(fd);
}

// --- Sag goruntu hizalama (CPU). appsink(right_raw) -> duzelt -> esleme -> appsrc(right_src) -> SDE ---
struct RightWarp {
    GstElement *src = nullptr;
    int w = 0, h = 0;
    std::mutex mtx;            // m_* ve son_sag icin
    cv::Mat m_y, m_uv;         // 2x3, sag -> hizali koordinat
    double inv[6] = {1, 0, 0, 0, 1, 0};  // hizali -> ham sag (ters afin); kendi sabit noktali bilinear warp'imiz icin
    cv::Mat y_c;               // sag Y'nin onbellekli kopyasi (SDE sadece parlaklik kullanir, UV islenmez)
    cv::Mat son_sag;           // oz-hizalama icin son ham sag Y (duzeltmesiz)
    GstClockTime son_sag_pts = GST_CLOCK_TIME_NONE;
    uint64_t son_sag_seq = 0;
    std::atomic<uint64_t> frames{0};
    std::atomic<uint64_t> usec{0};
    // oz-hizalama durumu (HTTP icin)
    std::atomic<double> durum_dy{0}, durum_aci{0}, durum_hata{-1};
    std::atomic<int> durum_eslesme{0}, durum_guncelleme{0};
    std::atomic<double> durum_zaman{0};
    float baseline_m = 0.0f;   // serit metre kalibrasyonundan etkin taban (0 = yok)
    StereoEsleme *es = nullptr; // varsa sag kare buraya (zaman eslemesi) gider
};

void set_align_matrix(RightWarp &rw, const cv::Mat &m) {
    std::lock_guard<std::mutex> lock(rw.mtx);
    rw.m_y = m.clone();
    rw.m_uv = m.clone();
    rw.m_uv.at<double>(0, 2) /= 2.0;
    rw.m_uv.at<double>(1, 2) /= 2.0;
    rw.durum_aci = std::atan2(m.at<double>(1, 0), m.at<double>(1, 1)) * 180.0 / M_PI;
    rw.durum_dy = m.at<double>(1, 2);
    cv::Mat inv;
    cv::invertAffineTransform(m, inv);
    for (int k = 0; k < 6; ++k) rw.inv[k] = inv.at<double>(k / 3, k % 3);
}

// Sabit noktali bilinear afin warp (OpenCV 4.5.4'un bu karttaki warpAffine/remap'i 960x720'de ~45 ms suruyordu).
// Cikis (X,Y) -> kaynak (sx,sy) = inv * (X,Y,1); satir icinde sx,sy dogrusal artar -> artimli 16.16 sabit nokta.
void warp_bilinear_u8(const uint8_t *__restrict in, int W, int H, uint8_t *__restrict out, const double *inv, int y0,
                      int y1) {
    const int32_t dA = static_cast<int32_t>(std::lround(inv[0] * 65536.0));
    const int32_t dD = static_cast<int32_t>(std::lround(inv[3] * 65536.0));
    const double xmax = (W - 1) * 65536.0 - 1.0, ymax = (H - 1) * 65536.0 - 1.0;
    for (int Y = y0; Y < y1; ++Y) {
        const int32_t sx0 = static_cast<int32_t>(std::lround((inv[1] * Y + inv[2]) * 65536.0));
        const int32_t sy0 = static_cast<int32_t>(std::lround((inv[4] * Y + inv[5]) * 65536.0));
        uint8_t *o = out + static_cast<size_t>(Y) * W;
        // bu satirda kaynak icinde kalan X araligi (ic dongu dallanmasiz olsun)
        double lo = 0, hi = W - 1;
        auto sinirla = [&](double s0, double d, double smax) {
            if (d > 0) { lo = std::max(lo, std::ceil(-s0 / d)); hi = std::min(hi, std::floor((smax - s0) / d)); }
            else if (d < 0) { lo = std::max(lo, std::ceil((smax - s0) / d)); hi = std::min(hi, std::floor(-s0 / d)); }
            else if (s0 < 0 || s0 > smax) { lo = 1; hi = 0; }
        };
        sinirla(sx0, dA, xmax);
        sinirla(sy0, dD, ymax);
        const int xs = static_cast<int>(lo), xe = static_cast<int>(hi);
        if (xs > xe) { std::memset(o, 0, W); continue; }
        if (xs > 0) std::memset(o, 0, xs);
        if (xe < W - 1) std::memset(o + xe + 1, 0, W - 1 - xe);
        int32_t sx = sx0 + xs * dA, sy = sy0 + xs * dD;
        for (int X = xs; X <= xe; ++X, sx += dA, sy += dD) {
            const uint32_t fx = (static_cast<uint32_t>(sx) >> 8) & 0xFF, fy = (static_cast<uint32_t>(sy) >> 8) & 0xFF;
            const uint8_t *q = in + (sy >> 16) * W + (sx >> 16);
            const uint32_t ust = q[0] * (256 - fx) + q[1] * fx;
            const uint32_t alt = q[W] * (256 - fx) + q[W + 1] * fx;
            o[X] = static_cast<uint8_t>((ust * (256 - fy) + alt * fy + 32768) >> 16);
        }
    }
}

bool load_align(const std::string &path, int w, int h, RightWarp &rw) {
    if (path.empty() || access(path.c_str(), R_OK) != 0) return false;
    YAML::Node y = YAML::LoadFile(path);
    if (y["width"].as<int>() != w || y["height"].as<int>() != h)
        throw std::runtime_error("hiza.yaml cozunurlugu " + std::to_string(w) + "x" + std::to_string(h) + " degil: " + path);
    const auto a = y["affine"].as<std::vector<double>>();
    if (a.size() != 6) throw std::runtime_error("hiza.yaml: affine 6 sayi olmali");
    rw.w = w;
    rw.h = h;
    set_align_matrix(rw, (cv::Mat_<double>(2, 3) << a[0], a[1], a[2], a[3], a[4], a[5]));
    if (y["baseline_m"]) {
        rw.baseline_m = y["baseline_m"].as<float>();
        std::fprintf(stderr, "Hizalama: kalibre etkin taban %.4f m\n", rw.baseline_m);
    }
    std::fprintf(stderr, "Hizalama: %s (donme %.2f deg, olcek %.4f, kayma %.1f / %.1f px)\n", path.c_str(),
                 std::atan2(a[3], a[4]) * 180.0 / M_PI, std::hypot(a[3], a[4]), a[2], a[5]);
    return true;
}

void save_align(const std::string &path, RightWarp &rw) {
    if (path.empty()) return;
    cv::Mat m;
    {
        std::lock_guard<std::mutex> lock(rw.mtx);
        m = rw.m_y.clone();
    }
    const std::string tmp = path + ".tmp";
    FILE *f = std::fopen(tmp.c_str(), "w");
    if (!f) return;
    std::fprintf(f, "# merlin_stereo oz-hizalama (canli guncellenir)\nwidth: %d\nheight: %d\naffine: [%.6f, %.6f, %.6f, %.6f, %.6f, %.6f]\n",
                 rw.w, rw.h, m.at<double>(0, 0), m.at<double>(0, 1), m.at<double>(0, 2), m.at<double>(1, 0),
                 m.at<double>(1, 1), m.at<double>(1, 2));
    if (rw.baseline_m > 0.005f) std::fprintf(f, "baseline_m: %.5f\n", rw.baseline_m);
    std::fclose(f);
    std::rename(tmp.c_str(), path.c_str());
}

GstFlowReturn right_warp_push(RightWarp *rw, GstSample *smp) {
    if (!smp) return GST_FLOW_OK;
    if (g_stop.load() || !rw->src) {
        gst_sample_unref(smp);
        return GST_FLOW_OK;
    }
    const auto t0 = std::chrono::steady_clock::now();
    GstBuffer *in = gst_sample_get_buffer(smp);
    const int W = rw->w, H = rw->h;
    gsize off_y = 0, off_uv = static_cast<gsize>(W) * H;
    gint st_y = W, st_uv = W;
    if (GstVideoMeta *vm = gst_buffer_get_video_meta(in)) {
        off_y = vm->offset[0]; off_uv = vm->offset[1];
        st_y = vm->stride[0]; st_uv = vm->stride[1];
    }
    GstMapInfo mi{};
    if (!gst_buffer_map(in, &mi, GST_MAP_READ)) {
        gst_sample_unref(smp);
        return GST_FLOW_OK;
    }
    if (mi.size < off_uv + static_cast<gsize>(st_uv) * (H / 2)) {
        gst_buffer_unmap(in, &mi);
        gst_sample_unref(smp);
        return GST_FLOW_OK;
    }
    // 1) TIOVX tamponundan Y'nin sirali kopyasi, tamponu hemen birak
    cv::Mat(H, W, CV_8UC1, mi.data + off_y, st_y).copyTo(rw->y_c);
    const GstClockTime pts = GST_BUFFER_PTS(in), dts = GST_BUFFER_DTS(in), dur = GST_BUFFER_DURATION(in);
    gst_buffer_unmap(in, &mi);
    gst_sample_unref(smp);  // TIOVX havuz tamponunu hemen geri ver
    // 2) duzelt
    double inv[6];
    const uint64_t n = rw->frames.load();
    {
        std::lock_guard<std::mutex> lock(rw->mtx);
        std::memcpy(inv, rw->inv, sizeof(inv));
        if (n % 5 == 0) {  // oz-hizalama icin ham sag kareyi ara ara sakla
            rw->y_c.copyTo(rw->son_sag);
            rw->son_sag_pts = pts;
            ++rw->son_sag_seq;
        }
    }
    GstBuffer *out = gst_buffer_new_allocate(nullptr, static_cast<gsize>(W) * H * 3 / 2, nullptr);
    GstMapInfo mo{};
    gst_buffer_map(out, &mo, GST_MAP_WRITE);
    cv::Mat yo(H, W, CV_8UC1, mo.data, W);
    cv::Mat uo(H / 2, W / 2, CV_8UC2, mo.data + static_cast<size_t>(W) * H, W);
    if (!rw->y_c.isContinuous()) rw->y_c = rw->y_c.clone();
    warp_bilinear_u8(rw->y_c.ptr<uint8_t>(), W, H, yo.ptr<uint8_t>(), inv, 0, H);
    uo.setTo(cv::Scalar(128, 128));
    gst_buffer_unmap(out, &mo);
    GST_BUFFER_PTS(out) = pts;
    GST_BUFFER_DTS(out) = dts;
    GST_BUFFER_DURATION(out) = dur;
    if (rw->es) esleme_ekle(*rw->es, out, false);
    else gst_app_src_push_buffer(GST_APP_SRC(rw->src), out);
    rw->usec += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    if (++rw->frames % 1000 == 0)
        std::fprintf(stderr, "Hizalama: sag kare duzeltme ort. %.1f ms (son 1000 kare)\n", rw->usec.exchange(0) / 1e6);
    return GST_FLOW_OK;
}

// --- Surekli oz-hizalama: sol (640x480 -> 960x720) ve ham sag Y'de ORB eslesmeleri; dikey artik hatadan kucuk
// bir benzerlik duzeltmesi (donme + olcek + dikey kayma, goruntu merkezi yatayda sabit) mevcut matrise eklenir.
// Kazanc 0,5 ile yumusak yakinsar; sahne dokusuzsa/hareketliyse (az inlier, buyuk artik) guncelleme atlanir.
void oz_hizalama_dongusu(RightWarp &rw, SharedFrame &sf, const std::string &kayit_yolu, RuntimeConfig &cfg) {
    cv::Ptr<cv::ORB> orb = cv::ORB::create(2500, 1.2f, 6, 21, 0, 2, cv::ORB::HARRIS_SCORE, 21, 12);
    cv::BFMatcher bf(cv::NORM_HAMMING);
    uint64_t son_seq = 0;
    auto son_kayit = std::chrono::steady_clock::now();
    int bekleyen_kayit = 0;
    while (!g_stop.load()) {
        for (int i = 0; i < 30 && !g_stop.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            // Mesafe kalibrasyonu: sag goruntuyu yatay kaydir (tum paralakslari sabit miktarda degistirir)
            float kay = 0.0f, taban = 0.0f;
            bool kaydet = false;
            {
                std::lock_guard<std::mutex> lk(cfg.mtx);
                kay = cfg.disp_shift_pending;
                cfg.disp_shift_pending = 0.0f;
                cfg.disp_shift_total += kay;
                kaydet = cfg.kalibre_kaydet;
                cfg.kalibre_kaydet = false;
                taban = cfg.baseline_m;
            }
            if (kay != 0.0f || kaydet) {
                cv::Mat mk;
                {
                    std::lock_guard<std::mutex> lock(rw.mtx);
                    mk = rw.m_y.clone();
                }
                mk.at<double>(0, 2) += kay;
                set_align_matrix(rw, mk);
                if (kaydet) rw.baseline_m = taban;
                save_align(kayit_yolu, rw);
                std::fprintf(stderr, "Mesafe kalibrasyonu: sag goruntu %+.2f px kaydirildi, taban %.4f m%s\n",
                             kay, taban, kaydet ? " (kaydedildi)" : "");
            }
        }
        if (g_stop.load()) break;
        cv::Mat sag, sol_k;
        cv::Mat m;
        {
            std::lock_guard<std::mutex> lock(rw.mtx);
            if (rw.son_sag.empty() || rw.son_sag_seq == son_seq) continue;
            son_seq = rw.son_sag_seq;
            sag = rw.son_sag.clone();
            m = rw.m_y.clone();
        }
        {
            std::lock_guard<std::mutex> lock(sf.mtx);
            if (sf.left_nv12.size() < static_cast<size_t>(sf.nw * sf.nh)) continue;
            sol_k = cv::Mat(sf.nh, sf.nw, CV_8UC1, sf.left_nv12.data()).clone();
        }
        cv::Mat sol;
        cv::resize(sol_k, sol, cv::Size(rw.w, rw.h), 0, 0, cv::INTER_LINEAR);
        // Teshis: /run/merlin-stereo-kare-kaydet varsa sol + ham sag + hizali sag kareyi /run'a yaz
        if (::access("/run/merlin-stereo-kare-kaydet", F_OK) == 0) {
            cv::Mat hizali;
            cv::warpAffine(sag, hizali, m, sag.size(), cv::INTER_LINEAR);
            auto pgm = [](const char *yol, const cv::Mat &g) {
                if (FILE *f = std::fopen(yol, "wb")) {
                    std::fprintf(f, "P5\n%d %d\n255\n", g.cols, g.rows);
                    for (int r = 0; r < g.rows; ++r) std::fwrite(g.ptr<uint8_t>(r), 1, g.cols, f);
                    std::fclose(f);
                }
            };
            pgm("/run/merlin-sol.pgm", sol);
            pgm("/run/merlin-sag-ham.pgm", sag);
            pgm("/run/merlin-sag-hizali.pgm", hizali);
            ::unlink("/run/merlin-stereo-kare-kaydet");
            std::fprintf(stderr, "Teshis: kareler /run'a yazildi\n");
        }
        std::vector<cv::KeyPoint> kl, kr;
        cv::Mat dl, dr;
        orb->detectAndCompute(sol, cv::noArray(), kl, dl);
        orb->detectAndCompute(sag, cv::noArray(), kr, dr);
        if (dl.rows < 50 || dr.rows < 50) { rw.durum_eslesme = 0; continue; }
        std::vector<std::vector<cv::DMatch>> knn;
        bf.knnMatch(dl, dr, knn, 2);
        std::vector<cv::Point2f> pl, pr;
        for (auto &k : knn)
            if (k.size() == 2 && k[0].distance < 0.75f * k[1].distance) {
                pl.push_back(kl[k[0].queryIdx].pt);
                pr.push_back(kr[k[0].trainIdx].pt);
            }
        if (pl.size() < 60) { rw.durum_eslesme = static_cast<int>(pl.size()); continue; }
        std::vector<uchar> in;
        cv::findFundamentalMat(pl, pr, in, cv::FM_RANSAC, 2.0, 0.995);
        // Tam yeniden hizalama (istek uzerine: /run/merlin-stereo-tam-hizala dosyasi). hizala.py ile ayni yontem:
        // y_sol = a*x_sag + b*y_sag + c (aykiri ayiklamali), benzerlik x' = b*x - a*y + tx,
        // tx: en uzak eslesmelerin (p3) paralaksi 1,5 px olacak sekilde. Kamera fiziksel oynadiysa kullanilir.
        if (::access("/run/merlin-stereo-tam-hizala", F_OK) == 0 && pl.size() >= 120) {
            std::vector<char> sec(pl.size());
            for (size_t i = 0; i < pl.size(); ++i) sec[i] = in[i] ? 1 : 0;
            cv::Mat cz;
            for (int tur = 0; tur < 4; ++tur) {
                std::vector<double> A, B;
                for (size_t i = 0; i < pl.size(); ++i)
                    if (sec[i]) { A.insert(A.end(), {static_cast<double>(pr[i].x), static_cast<double>(pr[i].y), 1.0}); B.push_back(pl[i].y); }
                if (B.size() < 60) { cz.release(); break; }
                cv::Mat Am(static_cast<int>(B.size()), 3, CV_64F, A.data()), Bm(static_cast<int>(B.size()), 1, CV_64F, B.data());
                cv::solve(Am, Bm, cz, cv::DECOMP_SVD);
                for (size_t i = 0; i < pl.size(); ++i) {
                    const double r = pl[i].y - (cz.at<double>(0) * pr[i].x + cz.at<double>(1) * pr[i].y + cz.at<double>(2));
                    sec[i] = in[i] && std::fabs(r) < 1.5;
                }
            }
            if (!cz.empty()) {
                const double ra = cz.at<double>(0), sb = cz.at<double>(1), c0 = cz.at<double>(2);
                std::vector<double> dxs;
                for (size_t i = 0; i < pl.size(); ++i)
                    if (sec[i]) dxs.push_back(pl[i].x - (sb * pr[i].x - ra * pr[i].y));
                std::sort(dxs.begin(), dxs.end());
                const double uzak = dxs[dxs.size() * 3 / 100];
                cv::Mat yeni = (cv::Mat_<double>(2, 3) << sb, -ra, uzak - 1.5, ra, sb, c0);
                set_align_matrix(rw, yeni);
                save_align(kayit_yolu, rw);
                ::unlink("/run/merlin-stereo-tam-hizala");
                std::fprintf(stderr, "Tam hizalama: olcek %.5f donme %.3f deg dy %.2f tx %.2f px (%zu eslesme) kaydedildi\n",
                             sb, std::atan2(ra, sb) * 180.0 / M_PI, c0, uzak - 1.5, dxs.size());
                continue;
            }
        }
        // Yatay paralaks dagilimi (dikeyde tutarli tum eslesmeler): uzak arka plan ~0-3 px olmali.
        // p5 belirgin eksiyse sag goruntu yatayda kaymis demektir (derinlik kararir).
        {
            std::vector<double> yatay;
            for (size_t i = 0; i < pl.size(); ++i) {
                if (!in[i]) continue;
                const double x = m.at<double>(0, 0) * pr[i].x + m.at<double>(0, 1) * pr[i].y + m.at<double>(0, 2);
                const double y = m.at<double>(1, 0) * pr[i].x + m.at<double>(1, 1) * pr[i].y + m.at<double>(1, 2);
                if (std::fabs(pl[i].y - y) < 2.5) yatay.push_back(pl[i].x - x);
            }
            if (yatay.size() >= 30) {
                std::sort(yatay.begin(), yatay.end());
                auto yuz = [&](double q) { return yatay[std::min(yatay.size() - 1, static_cast<size_t>(q * yatay.size()))]; };
                std::fprintf(stderr, "Yatay paralaks: p2 %.1f p5 %.1f p25 %.1f p50 %.1f px (%zu eslesme)\n",
                             yuz(0.02), yuz(0.05), yuz(0.25), yuz(0.5), yatay.size());
            }
        }
        // mevcut matrisle sag noktalari hizali koordinata tasi, dikey artik hata
        std::vector<double> u, v, d;
        for (size_t i = 0; i < pl.size(); ++i) {
            if (!in[i]) continue;
            const double x = m.at<double>(0, 0) * pr[i].x + m.at<double>(0, 1) * pr[i].y + m.at<double>(0, 2);
            const double y = m.at<double>(1, 0) * pr[i].x + m.at<double>(1, 1) * pr[i].y + m.at<double>(1, 2);
            const double dx = pl[i].x - x;  // paralaks: negatif ya da cok buyukse yanlis eslesme
            if (dx < -4.0 || dx > 70.0) continue;
            u.push_back(x - rw.w / 2.0);
            v.push_back(y - rw.h / 2.0);
            d.push_back(pl[i].y - y);
        }
        rw.durum_eslesme = static_cast<int>(d.size());
        if (d.size() < 50) continue;
        // dy = p0 + p1*u + p2*v, iki tur aykiri ayiklama
        std::vector<char> sec(d.size(), 1);
        cv::Mat p;
        double medyan_hata = 0;
        for (int tur = 0; tur < 3; ++tur) {
            std::vector<double> A, B;
            for (size_t i = 0; i < d.size(); ++i)
                if (sec[i]) { A.insert(A.end(), {1.0, u[i], v[i]}); B.push_back(d[i]); }
            if (B.size() < 40) break;
            cv::Mat Am(static_cast<int>(B.size()), 3, CV_64F, A.data()), Bm(static_cast<int>(B.size()), 1, CV_64F, B.data());
            cv::solve(Am, Bm, p, cv::DECOMP_SVD);
            std::vector<double> art;
            for (size_t i = 0; i < d.size(); ++i) {
                const double r = d[i] - (p.at<double>(0) + p.at<double>(1) * u[i] + p.at<double>(2) * v[i]);
                art.push_back(std::fabs(r));
                sec[i] = std::fabs(r) < 2.0;
            }
            std::vector<double> once;
            for (size_t i = 0; i < d.size(); ++i) once.push_back(std::fabs(d[i]));
            std::nth_element(once.begin(), once.begin() + once.size() / 2, once.end());
            medyan_hata = once[once.size() / 2];
        }
        if (p.empty()) continue;
        int kalan = 0;
        for (char c : sec) kalan += c;
        rw.durum_hata = medyan_hata;
        rw.durum_zaman = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        if (kalan < 40) continue;
        // kucuk hatalar: dokunma (titreme olmasin); buyukler: yarim kazancla duzelt
        if (medyan_hata < 0.35 && std::fabs(p.at<double>(0)) < 0.5) continue;
        const double g = 0.5;
        const double p0 = std::clamp(g * p.at<double>(0), -15.0, 15.0);
        const double p1 = std::clamp(g * p.at<double>(1), -0.01, 0.01);
        const double p2 = std::clamp(g * p.at<double>(2), -0.01, 0.01);
        const double cx = rw.w / 2.0, cy = rw.h / 2.0;
        // C: u'' = u - p1 v ; v'' = p1 u + (1+p2) v + p0   (u = x-cx, v = y-cy)
        // p2 (dikey olcek) YALNIZ dikeye uygulanir: es-yonlu olcek yatayi da degistirip paralaksi
        // bozuyordu (2026-12-20: olcek 1,014 -> 0,989 kaydi, kenarlarda ~13 px, derinlik karardi).
        cv::Mat C = (cv::Mat_<double>(3, 3) << 1, -p1, p1 * cy,
                                               p1, 1 + p2, cy + p0 - p1 * cx - (1 + p2) * cy,
                                               0, 0, 1);
        cv::Mat M3 = cv::Mat::eye(3, 3, CV_64F);
        m.copyTo(M3(cv::Rect(0, 0, 3, 2)));
        cv::Mat CM = C * M3;
        cv::Mat yeni = CM(cv::Rect(0, 0, 3, 2)).clone();
        set_align_matrix(rw, yeni);
        rw.durum_guncelleme++;
        ++bekleyen_kayit;
        if (rw.durum_guncelleme % 10 == 1)
            std::fprintf(stderr, "Oz-hizalama: dikey hata %.2f px (%d eslesme) -> duzeltme dy %.2f px, donme %.3f deg\n",
                         medyan_hata, kalan, p0, std::atan(p1) * 180.0 / M_PI);
        if (bekleyen_kayit && std::chrono::steady_clock::now() - son_kayit > std::chrono::seconds(60)) {
            save_align(kayit_yolu, rw);
            son_kayit = std::chrono::steady_clock::now();
            bekleyen_kayit = 0;
        }
    }
    if (bekleyen_kayit) save_align(kayit_yolu, rw);
}

// Hat PAUSED'dayken appsink ilk kareyi "preroll" olarak tutar ve new_sample cagrilmaz; SDE sag kareyi bekledigi icin
// hat PLAYING'e hic gecemiyordu (2026-12-20, gdb). Preroll karesi de duzeltilip itilir.
GstFlowReturn on_right_raw(GstAppSink *sink, gpointer user) {
    return right_warp_push(static_cast<RightWarp *>(user), gst_app_sink_pull_sample(sink));
}
GstFlowReturn on_right_preroll(GstAppSink *sink, gpointer user) {
    return right_warp_push(static_cast<RightWarp *>(user), gst_app_sink_pull_preroll(sink));
}

const char *sde_dmax_enum(int dmax) {
    if (dmax <= 63) return "disparity_max_63";
    if (dmax <= 127) return "disparity_max_127";
    return "disparity_max_191";
}

std::string build_main_pipeline(const Options &opt, const CalibConfig &c, bool hizali) {
    // NOT (2026-12-19): eski hatta LDC'den SONRA cift cikisli tiovxmultiscaler (msc_out) vardi; sentetik
    // 28.00 px kaymada SDE 20.94 px veriyordu. Simdi cift cikisli MSC, LDC'den ONCE (ISP'nin hemen
    // ardinda: TI edgeai'nin standart kullanimi) ve LDC dogrudan SDE'ye bagli. TIOVX elemanlari arasinda tee yok.
    std::ostringstream p;
    const int W = c.width, H = c.height, FPS = opt.fps;
    const size_t nv12_bytes = static_cast<size_t>(W) * H * 3 / 2;
    auto ldc = [&](const char *name, const std::string &lut) {
        std::ostringstream l;
        l << "tiovxldc name=" << name << " target=VPAC_LDC1 lut-file=" << lut
          << " ldc-table-width=" << W << " ldc-table-height=" << H << " ldc-ds-factor=" << c.ldc_ds_factor << " ! "
          << "video/x-raw,format=NV12,width=" << W << ",height=" << H << ",framerate=" << FPS << "/1 ! ";
        return l.str();
    };
    auto isp = [&](const char *name, const std::string &dev, const std::string &subdev, const char *ae) {
        std::ostringstream l;
        l << "v4l2src device=" << dev << " io-mode=dmabuf-import ! "
          << "queue max-size-buffers=2 leaky=downstream ! "
          << "video/x-bayer,width=" << opt.cam_w << ",height=" << opt.cam_h << ",format=rggb10,framerate=" << FPS << "/1 ! "
          << "tiovxisp name=" << name << " sensor-name=" << opt.sensor_name << " dcc-isp-file=" << opt.dcc_viss
          << " format-msb=9 sink_0::dcc-2a-file=" << opt.dcc_2a << " sink_0::device=" << subdev
          << " sink_0::ae-mode=" << ae << " ! "
          << "video/x-raw,format=NV12,width=" << opt.cam_w << ",height=" << opt.cam_h << ",framerate=" << FPS << "/1 ! ";
        return l.str();
    };
    auto dosya = [&](const std::string &yol) {
        std::ostringstream l;
        l << "filesrc location=" << yol << " blocksize=" << nv12_bytes << " ! "
          << "rawvideoparse format=nv12 width=" << W << " height=" << H << " framerate=1/1 colorimetry=bt601 ! "
          << "imagefreeze ! identity sync=true ! video/x-raw,format=NV12,width=" << W << ",height=" << H
          << ",framerate=" << FPS << "/1 ! ";
        return l.str();
    };
    const bool synth = !opt.synth_left.empty();
    std::string esleme_sol;
    {
        std::ostringstream l;
        l << "queue max-size-buffers=1 leaky=downstream ! "
          << "appsink name=left_raw drop=true max-buffers=1 sync=false async=false enable-last-sample=false "
          << "appsrc name=left_src is-live=true format=time do-timestamp=false block=false max-buffers=2 "
          << "leaky-type=downstream caps=video/x-raw,format=NV12,width=" << W << ",height=" << H
          << ",framerate=" << FPS << "/1 ! ";
        esleme_sol = l.str();
    }
    // LDC (VPAC) sadece gercek kalibrasyon varken: nominal kalibrasyonda tablo birim (goruntuyu degistirmez) ve
    // TIDL ayni surecteyken LDC grafikleri vxWaitGraph'ta takiliyordu (2026-12-19, gdb). Kalibrasyonsuz: MSC -> SDE.
    const bool use_ldc = c.calibrated || std::getenv("MERLIN_LDC") != nullptr;
    std::fprintf(stderr, "Stereo hatti: LDC %s\n", use_ldc ? "ACIK (kalibrasyon)" : "KAPALI (kalibrasyon yok, birim tablo)");

    // --- SOL: kaynak -> MSC1 (iki cikis) ---
    p << (synth ? dosya(opt.synth_left) : isp("isp_l", opt.left_dev, opt.left_subdev, "AE_MODE_AUTO"))
      << "tiovxmultiscaler name=msc_l target=VPAC_MSC1 src_0::pool-size=4 src_1::pool-size=4 "
      << "msc_l.src_0 ! video/x-raw,format=NV12,width=" << W << ",height=" << H << ",framerate=" << FPS << "/1 ! "
      << (hizali ? esleme_sol : std::string())
      << (use_ldc ? ldc("ldc_l", c.ldc_left) : std::string())
      << "queue max-size-buffers=2 leaky=downstream ! sde.left_sink "
      << "msc_l.src_1 ! video/x-raw,format=NV12,width=640,height=480,framerate=" << FPS << "/1 ! "
      << "queue max-size-buffers=1 leaky=downstream ! "
      << "appsink name=left_sink drop=true max-buffers=1 sync=false " << (hizali ? "async=false " : "")
      << "enable-last-sample=false ";
    // --- SAG: kaynak -> (MSC2) -> LDC -> SDE. Sag kameranin pozlamasi soldan kopyalanir (AE kapali). ---
    if (synth) {
        p << dosya(opt.synth_right);
    } else {
        p << isp("isp_r", opt.right_dev, opt.right_subdev, "AE_MODE_DISABLED")
          << "tiovxmultiscaler name=msc_r target=VPAC_MSC2 src_0::pool-size=3 ! "
          << "video/x-raw,format=NV12,width=" << W << ",height=" << H << ",framerate=" << FPS << "/1 ! ";
    }
    if (hizali) {
        p << "queue max-size-buffers=1 leaky=downstream ! "
          << "appsink name=right_raw drop=true max-buffers=1 sync=false async=false enable-last-sample=false "
          << "appsrc name=right_src is-live=true format=time do-timestamp=false block=false max-buffers=2 "
          << "leaky-type=downstream caps=video/x-raw,format=NV12,width=" << W << ",height=" << H
          << ",framerate=" << FPS << "/1 ! ";
    }
    p << (use_ldc ? ldc("ldc_r", c.ldc_right) : std::string())
      << "queue max-size-buffers=2 leaky=downstream ! sde.right_sink "
      << "tiovxsde name=sde target=DMPAC_SDE latency=" << (hizali ? 60000000 : 0)
      << " disparity-max=" << sde_dmax_enum(opt.disp_max)
      << " median-filter-enable=true texture-filter-enable=" << (std::getenv("MERLIN_SDE_DOKU_FILTRESI") ? "true" : "false") << " ! "
      << "appsink name=sde_sink drop=true max-buffers=1 sync=false " << (hizali ? "async=false " : "")
      << "enable-last-sample=false ";
    return p.str();
}

GstFlowReturn on_left_sample(GstAppSink *sink, gpointer data) {
    auto *ctx = static_cast<LeftSinkCtx *>(data);
    auto *sf = ctx->sf;
    GstSample *sample = gst_app_sink_pull_sample(sink);
    if (!sample) return GST_FLOW_OK;
    GstBuffer *buf = gst_sample_get_buffer(sample);
    GstMapInfo map{};
    if (buf && gst_buffer_map(buf, &map, GST_MAP_READ)) {
        constexpr size_t expect = 640u * 480u * 3u / 2u;
        if (map.size >= expect) {
            {
                const GstClockTime pts = GST_BUFFER_PTS(buf);
                const double t = cekim_ani(GST_ELEMENT(sink), pts);
                g_cekim_gecikme_ms.store(0.9 * g_cekim_gecikme_ms.load() + 0.1 * (mono_sec() - t) * 1000.0);
                std::lock_guard<std::mutex> lock(sf->mtx);
                sf->left_nv12.assign(map.data, map.data + expect);
                sf->left_pts = pts;
                sf->left_t = t;
                sf->sol_bas = (sf->sol_bas + 1) % sf->sol_halka.size();
                auto &k = sf->sol_halka[sf->sol_bas];
                k.pts = pts;
                k.nv12.assign(map.data, map.data + expect);
                ++sf->left_seq;
            }
            sf->cv.notify_all();
            if (ctx->stream && !g_stop.load()) {
                ctx->stream->push_nv12(map.data, expect);
            }
        }
        gst_buffer_unmap(buf, &map);
    }
    gst_sample_unref(sample);
    return GST_FLOW_OK;
}

GstFlowReturn on_sde_sample(GstAppSink *sink, gpointer data) {
    auto *sf = static_cast<SharedFrame *>(data);
    GstSample *sample = gst_app_sink_pull_sample(sink);
    if (!sample) return GST_FLOW_OK;
    GstCaps *caps = gst_sample_get_caps(sample);
    GstStructure *st = caps ? gst_caps_get_structure(caps, 0) : nullptr;
    int w = 0, h = 0;
    if (st) {
        gst_structure_get_int(st, "width", &w);
        gst_structure_get_int(st, "height", &h);
    }
    GstBuffer *buf = gst_sample_get_buffer(sample);
    GstMapInfo map{};
    if (buf && w > 0 && h > 0 && gst_buffer_map(buf, &map, GST_MAP_READ)) {
        const size_t n_i16 = static_cast<size_t>(w) * h;
        if (map.size >= n_i16 * sizeof(int16_t)) {
            std::lock_guard<std::mutex> lock(sf->mtx);
            sf->dw = w;
            sf->dh = h;
            sf->disp_raw.resize(n_i16);
            std::memcpy(sf->disp_raw.data(), map.data, n_i16 * sizeof(int16_t));
            sf->disp_pts = GST_BUFFER_PTS(buf);
            sf->disp_t = cekim_ani(GST_ELEMENT(sink), sf->disp_pts);
            sf->disp_bas = (sf->disp_bas + 1) % sf->disp_halka.size();
            auto &k = sf->disp_halka[sf->disp_bas];
            k.pts = sf->disp_pts;
            k.d.resize(n_i16);
            std::memcpy(k.d.data(), map.data, n_i16 * sizeof(int16_t));
            ++sf->disp_seq;
        }
        gst_buffer_unmap(buf, &map);
        sf->cv.notify_all();
    }
    gst_sample_unref(sample);
    return GST_FLOW_OK;
}

void exposure_sync_worker(const std::string &l_sub, const std::string &r_sub) {
    int fd_l = ::open(l_sub.c_str(), O_RDWR);
    int fd_r = ::open(r_sub.c_str(), O_RDWR);
    if (fd_l < 0 || fd_r < 0) {
        if (fd_l >= 0) ::close(fd_l);
        if (fd_r >= 0) ::close(fd_r);
        return;
    }
    int last_exp = -1, last_gain = -1;
    while (!g_stop.load()) {
        v4l2_control c_exp{V4L2_CID_EXPOSURE, 0}, c_gain{V4L2_CID_ANALOGUE_GAIN, 0};
        if (::ioctl(fd_l, VIDIOC_G_CTRL, &c_exp) == 0 && ::ioctl(fd_l, VIDIOC_G_CTRL, &c_gain) == 0) {
            if (c_exp.value != last_exp) {
                v4l2_control w_exp{V4L2_CID_EXPOSURE, c_exp.value};
                ::ioctl(fd_r, VIDIOC_S_CTRL, &w_exp);
                last_exp = c_exp.value;
            }
            if (c_gain.value != last_gain) {
                v4l2_control w_gain{V4L2_CID_ANALOGUE_GAIN, c_gain.value};
                ::ioctl(fd_r, VIDIOC_S_CTRL, &w_gain);
                last_gain = c_gain.value;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    ::close(fd_l);
    ::close(fd_r);
}

} // namespace

int run_engine(int argc, char **argv) {
    const Options opt = parse_args(argc, argv);
    const CalibConfig calib = CalibConfig::load_yaml(opt.calib_path);

    if (opt.synth_left.empty() &&
        (opt.left_dev.empty() || opt.left_subdev.empty() ||
         opt.right_dev.empty() || opt.right_subdev.empty())) {
        throw std::runtime_error("Canli kipte --left-dev/subdev ve --right-dev/subdev gerekli (veya --synthetic-nv12)");
    }

    RuntimeConfig cfg;
    cfg.camera_pitch_deg = opt.has_pitch_override ? opt.pitch_override : calib.camera_pitch_deg;
    cfg.baseline_m = opt.has_baseline_override ? opt.baseline_override : calib.baseline_m;
    cfg.person_only = opt.person_only;

    gst_init(&argc, &argv);

    struct sigaction sa{};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    auto detector = std::make_unique<Detector>(opt.model, opt.c7x_core);
    std::vector<std::string> class_names(80);
    std::vector<int> class_coco(80);
    for (int i = 0; i < 80; ++i) {
        class_names[i] = detector->label_name(i);
        class_coco[i] = detector->coco_id(i);
    }

    VoxelMap voxel_map(opt.voxel_size, opt.max_voxels);
    FusionEngine fusion;
    MavlinkPose mavlink(opt.mavlink_port);
    mavlink.start();

    HttpServer http(opt.port, opt.web_dir, voxel_map, cfg);
    http.start();

    H264AppsrcStreamer left_viz;
    DepthVizStreamer depth_viz;
    if (!opt.no_stream) {
        left_viz.start(opt.rtsp_port, "stereo_left", opt.fps, 2500000);
        depth_viz.start(opt.rtsp_port);
    }

    RightWarp right_warp;
    StereoEsleme esleme;
    VoPaylasim vo_paylasim;
    const bool hizali = opt.synth_left.empty() && load_align(opt.align_file, calib.width, calib.height, right_warp);
    if (hizali && right_warp.baseline_m > 0.005f && !opt.has_baseline_override) {
        std::lock_guard<std::mutex> lk(cfg.mtx);
        cfg.baseline_m = right_warp.baseline_m;
    }
    if (!hizali) std::fprintf(stderr, "Hizalama: yok (sag goruntu duzeltilmeden SDE'ye gider)\n");
    cv::setNumThreads(2);
    const std::string pipe_str = build_main_pipeline(opt, calib, hizali);
    GError *err = nullptr;
    GstElement *main_pipe = gst_parse_launch(pipe_str.c_str(), &err);
    if (!main_pipe || err) {
        std::string msg = err ? err->message : "bilinmeyen hata";
        if (err) g_error_free(err);
        if (main_pipe) gst_object_unref(main_pipe);
        throw std::runtime_error("Ana GStreamer hatti acilamadi: " + msg);
    }

    SharedFrame shared;
    LeftSinkCtx left_ctx{&shared, opt.no_stream ? nullptr : &left_viz};
    GstElement *left_sink = gst_bin_get_by_name(GST_BIN(main_pipe), "left_sink");
    GstElement *sde_sink = gst_bin_get_by_name(GST_BIN(main_pipe), "sde_sink");
    GstAppSinkCallbacks cb_l{};
    cb_l.new_sample = on_left_sample;
    gst_app_sink_set_callbacks(GST_APP_SINK(left_sink), &cb_l, &left_ctx, nullptr);
    GstAppSinkCallbacks cb_s{};
    cb_s.new_sample = on_sde_sample;
    gst_app_sink_set_callbacks(GST_APP_SINK(sde_sink), &cb_s, &shared, nullptr);
    GstElement *right_raw = hizali ? gst_bin_get_by_name(GST_BIN(main_pipe), "right_raw") : nullptr;
    GstElement *left_raw = hizali ? gst_bin_get_by_name(GST_BIN(main_pipe), "left_raw") : nullptr;
    if (hizali) {
        right_warp.src = gst_bin_get_by_name(GST_BIN(main_pipe), "right_src");
        esleme.w = calib.width;
        esleme.h = calib.height;
        esleme.periyot = GST_SECOND / std::max(1, opt.fps);
        esleme.right_src = right_warp.src;
        esleme.left_src = gst_bin_get_by_name(GST_BIN(main_pipe), "left_src");
        right_warp.es = &esleme;
        GstAppSinkCallbacks cb_lr{};
        cb_lr.new_sample = on_left_raw;
        cb_lr.new_preroll = on_left_raw_preroll;
        gst_app_sink_set_callbacks(GST_APP_SINK(left_raw), &cb_lr, &esleme, nullptr);
        GstAppSinkCallbacks cb_r{};
        cb_r.new_sample = on_right_raw;
        cb_r.new_preroll = on_right_preroll;
        gst_app_sink_set_callbacks(GST_APP_SINK(right_raw), &cb_r, &right_warp, nullptr);
    }
    std::thread hiza_thread;
    if (hizali && std::getenv("MERLIN_OZ_HIZALAMA_KAPALI") == nullptr)
        hiza_thread = std::thread([&] { oz_hizalama_dongusu(right_warp, shared, opt.align_save, cfg); });

    g_loop = g_main_loop_new(nullptr, FALSE);
    GstBus *bus = gst_element_get_bus(main_pipe);
    gst_bus_add_watch(bus, [](GstBus *, GstMessage *msg, gpointer) -> gboolean {
        if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_ERROR) {
            GError *e = nullptr;
            gchar *dbg = nullptr;
            gst_message_parse_error(msg, &e, &dbg);
            std::fprintf(stderr, "GStreamer HATA: %s (%s)\n", e ? e->message : "", dbg ? dbg : "");
            if (e) g_error_free(e);
            g_free(dbg);
            g_stop.store(true);
            if (g_loop) g_main_loop_quit(g_loop);
        } else if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_EOS) {
            g_stop.store(true);
            if (g_loop) g_main_loop_quit(g_loop);
        }
        return TRUE;
    }, nullptr);
    gst_object_unref(bus);

    if (opt.duration_sec > 0) {
        g_timeout_add_seconds(opt.duration_sec, [](gpointer) -> gboolean {
            g_stop.store(true);
            if (g_loop) g_main_loop_quit(g_loop);
            return G_SOURCE_REMOVE;
        }, nullptr);
    }

    std::atomic<float> fps_yolo{0.0f}, fps_sde{0.0f}, fps_map{0.0f};

    std::thread exp_thread;
    if (opt.synth_left.empty() && !opt.left_subdev.empty() && !opt.right_subdev.empty()) {
        exp_thread = std::thread(exposure_sync_worker, opt.left_subdev, opt.right_subdev);
    }
    std::thread faz_thread;
    if (hizali && opt.synth_left.empty() && !opt.right_subdev.empty())
        faz_thread = std::thread([&] { faz_kilidi_dongusu(opt.right_subdev, opt.cam_w, esleme); });

    // YOLOX + 3D Fuzyon is parcacigi
    std::thread yolo_thread([&]() {
        uint64_t seen_seq = 0;
        std::vector<uint8_t> nv12;
        std::vector<int16_t> disp;
        int nw = 640, nh = 480, dw = 0, dh = 0;
        double last_t = mono_sec();
        float ema_fps = 0.0f;
        GstClockTime yolo_pts = GST_CLOCK_TIME_NONE;
        double t_cek = 0.0;
        uint64_t disp_esli = 0, disp_esiz = 0;
        double son_esleme_log = mono_sec();
        uint32_t iz_epoch = voxel_map.reset_epoch();

        while (!g_stop.load()) {
            {
                std::unique_lock<std::mutex> lock(shared.mtx);
                shared.cv.wait_for(lock, std::chrono::milliseconds(100), [&]() {
                    return g_stop.load() || shared.left_seq != seen_seq;
                });
                if (g_stop.load()) break;
                if (shared.left_seq == seen_seq || shared.left_nv12.empty()) continue;
                seen_seq = shared.left_seq;
                nv12 = shared.left_nv12;
                nw = shared.nw;
                nh = shared.nh;
                yolo_pts = shared.left_pts;
                t_cek = shared.left_t;
            }

            int min_conf, min_hits;
            float z_min, z_max, pitch_deg, baseline_m, score_th;
            bool person_only;
            {
                std::lock_guard<std::mutex> lock(cfg.mtx);
                min_conf = cfg.min_conf;
                z_min = cfg.z_min_m;
                z_max = cfg.z_max_m;
                pitch_deg = cfg.camera_pitch_deg;
                baseline_m = cfg.baseline_m;
                person_only = cfg.person_only;
                score_th = cfg.score_thresh;
                min_hits = cfg.voxel_min_hits;
            }

            const double t0 = mono_sec();
            const auto dets = detector->detect_nv12(nv12.data(), nw, nh, std::min(score_th, 0.30f), person_only);
            const float yolo_ms = static_cast<float>((mono_sec() - t0) * 1000.0);

            // ayni cekim aninin derinlik haritasi (sag kare duzeltmesi yuzunden YOLO karesinden ~1-2 kare sonra gelir)
            {
                std::unique_lock<std::mutex> lock(shared.mtx);
                shared.maske.clear();
                shared.maske_t = t_cek;
                for (const auto &d : dets) {
                    if (d.skor >= score_th && (d.sinif <= 8 || (d.sinif >= 14 && d.sinif <= 23)))
                        shared.maske.emplace_back(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);
                }
                shared.cv.wait_for(lock, std::chrono::milliseconds(60), [&]() {
                    return g_stop.load() || shared.disp_bul(yolo_pts) != nullptr;
                });
                const auto *dp = shared.disp_bul(yolo_pts);
                if (dp && (!hizali || esleme.es_zamanli(yolo_pts))) {
                    disp = *dp;
                    ++disp_esli;
                } else {
                    disp.clear(); // Baska bir cekimin derinligini kullanma
                    ++disp_esiz;
                }
                dw = shared.dw;
                dh = shared.dh;
            }
            if (mono_sec() - son_esleme_log > 30.0) {
                son_esleme_log = mono_sec();
                std::fprintf(stderr, "Esleme: YOLO karesi ayni anin derinligiyle %llu / eslesmeyen %llu, cekim gecikmesi %.0f ms\n",
                             static_cast<unsigned long long>(disp_esli), static_cast<unsigned long long>(disp_esiz),
                             g_cekim_gecikme_ms.load());
            }

            auto pose = mavlink.snapshot(pitch_deg, t_cek);
            vo_paylasim.uygula(pose, t_cek);
            const auto simdiki_epoch = voxel_map.reset_epoch();
            if (iz_epoch != simdiki_epoch) {
                fusion.sifirla_3b();
                iz_epoch = simdiki_epoch;
            }
            float center_depth = 0.0f;
            const auto tracks = fusion.update(
                dets, nw, nh,
                disp.empty() ? nullptr : disp.data(), dw, dh,
                calib, baseline_m, min_conf, z_min, z_max, opt.disp_max,
                pose, t_cek, class_names, class_coco, center_depth, score_th);

            const double dt = t0 - last_t;
            last_t = t0;
            if (dt > 0.001 && dt < 2.0) {
                const float inst = 1.0f / static_cast<float>(dt);
                ema_fps = (ema_fps <= 0.0f) ? inst : (0.8f * ema_fps + 0.2f * inst);
                fps_yolo.store(ema_fps);
            }

            TelemetrySnapshot snap;
            snap.capture_s = t_cek;
            snap.depth_match = !disp.empty();
            snap.reset_epoch = iz_epoch;
            snap.run_mode = opt.synth_left.empty() ? "live" : "synthetic";
            snap.model_name = opt.model;
            snap.calibrated = calib.calibrated;
            snap.calib_note = calib.note;
            snap.stereo_w = calib.width;
            snap.stereo_h = calib.height;
            snap.disp_max = opt.disp_max;
            snap.fx = calib.fx;
            snap.fy = calib.fy;
            snap.cx = calib.cx;
            snap.cy = calib.cy;
            snap.baseline_m = baseline_m;
            snap.camera_pitch_deg = pitch_deg;
            snap.min_conf = min_conf;
            snap.z_min_m = z_min;
            snap.z_max_m = z_max;
            snap.person_only = person_only;
            snap.voxel_min_hits = min_hits;
            snap.voxel_size_m = opt.voxel_size;
            snap.fps_sde = fps_sde.load();
            snap.fps_yolo = fps_yolo.load();
            snap.fps_map = fps_map.load();
            snap.yolo_ms = yolo_ms;
            snap.center_depth_m = center_depth;
            snap.mavlink = pose;
            snap.tracks = tracks;
            http.publish_snapshot(std::move(snap));
        }
    });

    // 3D Voksel Harita + Derinlik Akisi is parcacigi (~10 Hz harita / ~15 Hz video)
    std::thread map_thread([&]() {
        uint64_t seen_seq = 0;
        uint64_t prev_disp_seq = 0;
        std::vector<uint8_t> nv12;
        std::vector<int16_t> disp;
        int nw = 640, nh = 480, dw = 0, dh = 0;
        double last_map_t = 0.0, last_viz_t = 0.0, last_fps_t = mono_sec();
        float ema_map = 0.0f;
        GstClockTime disp_pts = GST_CLOCK_TIME_NONE;
        double t_disp = 0.0;
        bool sol_esli = false;
        std::vector<cv::Rect2f> maske;
        std::string harita_kaynagi;
        double son_konum = 0.0;
        GorselOdometri vo;
        vo.ayarla(calib.fx * 640.0f / static_cast<float>(calib.width),
                  calib.fy * 480.0f / static_cast<float>(calib.height),
                  (calib.cx + 0.5f) * 640.0f / static_cast<float>(calib.width) - 0.5f,
                  (calib.cy + 0.5f) * 480.0f / static_cast<float>(calib.height) - 0.5f);
        const bool vo_acik = std::getenv("MERLIN_VO_KAPALI") == nullptr;
        uint32_t vo_epoch = voxel_map.reset_epoch();
        double vo_log_t = mono_sec(), vo_ms_top = 0.0, vo_son_t = 0.0;
        cv::setNumThreads(1);  // OpenCV is parcacigi havuzu YOLO/SDE ile cekismesin (VO ~10 Hz, tek cekirdek yeter)
        uint64_t vo_n = 0, vo_gecerli = 0, vo_anahtar = 0;
        if (!vo_acik) std::fprintf(stderr, "VO: kapali (MERLIN_VO_KAPALI)\n");

        while (!g_stop.load()) {
            uint64_t cur_seq = 0;
            {
                std::unique_lock<std::mutex> lock(shared.mtx);
                shared.cv.wait_for(lock, std::chrono::milliseconds(80), [&]() {
                    return g_stop.load() || shared.disp_seq != seen_seq;
                });
                if (g_stop.load()) break;
                if (shared.disp_seq == seen_seq || shared.disp_raw.empty() || shared.left_nv12.empty()) continue;
                cur_seq = shared.disp_seq;
                disp = shared.disp_raw;
                dw = shared.dw;
                dh = shared.dh;
                disp_pts = shared.disp_pts;
                t_disp = shared.disp_t;
                const auto *ln = shared.sol_bul(disp_pts);
                sol_esli = ln && (!hizali || esleme.es_zamanli(disp_pts));
                maske.clear();
                if (std::abs(t_disp - shared.maske_t) < 0.13) maske = shared.maske;
                nv12 = ln ? *ln : shared.left_nv12;
                nw = shared.nw;
                nh = shared.nh;
            }

            const double now = mono_sec();
            const uint64_t dframes = cur_seq - prev_disp_seq;
            if (now - last_fps_t >= 0.5) {
                fps_sde.store(static_cast<float>(dframes / (now - last_fps_t)));
                prev_disp_seq = cur_seq;
                last_fps_t = now;
            }
            seen_seq = cur_seq;

            int min_conf, min_hits;
            float z_min, z_max, pitch_deg, baseline_m;
            {
                std::lock_guard<std::mutex> lock(cfg.mtx);
                min_conf = cfg.min_conf;
                z_min = cfg.z_min_m;
                z_max = cfg.z_max_m;
                pitch_deg = cfg.camera_pitch_deg;
                baseline_m = cfg.baseline_m;
                min_hits = cfg.voxel_min_hits;
            }

            if (voxel_map.reset_epoch() != vo_epoch) {
                vo_epoch = voxel_map.reset_epoch();
                vo.sifirla();
                vo_paylasim.temizle();
                harita_kaynagi.clear();
            }
            bool yeni_referans = false;
            // Gorsel odometri: her derinlik karesinde, ayni anin sol goruntusu ve IMU yonelimiyle
            if (vo_acik && sol_esli && baseline_m > 0.005f && nw == 640 && nh == 480 && (now - vo_son_t) >= 0.09) {
                vo_son_t = now;
                const auto pose_vo = mavlink.snapshot(pitch_deg, t_disp);
                VoDurum vr;
                if (pose_vo.connected && pose_vo.pose_mode != "camera") {
                    vr = vo.isle(nv12.data(), nw, nh, disp.data(), dw, dh, calib.fx * baseline_m,
                                 std::max(3, min_conf), z_max, pose_vo.cam_R_enu, maske);
                    yeni_referans = vr.yeniden_basladi && pose_vo.pose_mode != "ekf";
                } else {
                    vo.sifirla();
                    vo_paylasim.temizle();
                    yeni_referans = harita_kaynagi == "vo";
                }
                vo_paylasim.ekle(t_disp, vr);
                ++vo_n;
                vo_gecerli += vr.gecerli ? 1 : 0;
                vo_anahtar += vr.yeni_anahtar ? 1 : 0;
                vo_ms_top += vr.ms;
                if (now - vo_log_t > 10.0) {
                    vo_log_t = now;
                    std::fprintf(stderr, "VO: %llu kare, gecerli %%%.0f, yeni anahtar %llu, ort %.1f ms, son nokta %d/%d, konum E %.2f N %.2f U %.2f m\n",
                                 static_cast<unsigned long long>(vo_n), 100.0 * vo_gecerli / std::max<uint64_t>(1, vo_n),
                                 static_cast<unsigned long long>(vo_anahtar), vo_ms_top / std::max<uint64_t>(1, vo_n),
                                 vr.inlier, vr.izlenen, vr.pos_enu[0], vr.pos_enu[1], vr.pos_enu[2]);
                    vo_n = vo_gecerli = vo_anahtar = 0;
                    vo_ms_top = 0.0;
                }
            }

            if (!opt.no_stream && (now - last_viz_t) >= 0.064) {
                last_viz_t = now;
                // goruntu icin dusuk esik (dolu derinlik), 3B harita/hedefler icin min_conf (temiz)
                // emin olunmayan pikseller (duz/desensiz yuzey) renkli tahmin yerine koyu gosterilir
                depth_viz.push(disp.data(), dw, dh, std::max(2, min_conf), calib.fx * baseline_m, z_min, z_max);
            }

            auto pose = mavlink.snapshot(pitch_deg, t_disp);
            vo_paylasim.uygula(pose, t_disp);
            // VO yeniden baslayinca konum kaldigi yerden surer: haritayi silme (dakikada bir sifirlaniyordu).
            // Yalniz konum kaynagi degisince (vo <-> ekf) ya da 3 sn'den uzun konum yoksa temizle.
            (void)yeni_referans;
            if (pose.konum_var() && !harita_kaynagi.empty() &&
                    pose.pose_mode != harita_kaynagi) {  // sure siniri yok: VO uzun kopsa da harita kalir
                // Eski ve yeni koordinat sistemlerine ait yuzeyleri birbirine karistirma.
                voxel_map.reset();
                vo_epoch = voxel_map.reset_epoch();
                harita_kaynagi.clear();
            }
            if (!sol_esli || !pose.konum_var()) {
                if (t_disp - son_konum > 0.3) fps_map.store(0.f);
                continue;
            }
            harita_kaynagi = pose.pose_mode;
            son_konum = t_disp;
            if ((now - last_map_t) >= 0.095) {
                const double dt = (last_map_t > 0.0) ? (now - last_map_t) : 0.1;
                last_map_t = now;
                voxel_map.integrate(
                    disp.data(), dw, dh, nv12.data(), nw, nh,
                    calib, baseline_m, min_conf, z_min, z_max, min_hits, pose, 4);
                const float inst = 1.0f / static_cast<float>(std::max(0.01, dt));
                ema_map = (ema_map <= 0.0f) ? inst : (0.8f * ema_map + 0.2f * inst);
                fps_map.store(ema_map);
            }
        }
    });

    std::fprintf(stderr, "MERLIN_STEREO: baslatiliyor (kip=%s, model=yolox-%s, cozunurluk=%dx%d, fps=%d, dmax=%d)...\n",
                 opt.synth_left.empty() ? "canli" : "sentetik", opt.model.c_str(),
                 calib.width, calib.height, opt.fps, opt.disp_max);

    g_timeout_add(100, [](gpointer) -> gboolean {
        if (!g_stop.load()) return G_SOURCE_CONTINUE;
        if (g_loop) g_main_loop_quit(g_loop);
        return G_SOURCE_REMOVE;
    }, nullptr);
    gst_element_set_state(main_pipe, GST_STATE_PLAYING);
    g_main_loop_run(g_loop);

    // Temiz kapanis sirasi: appsink callback -> is parcaciklari -> H.264 akislari -> ana TIOVX hatti (NULL)
    // -> HTTP/MAVLink -> EN SON Detector (TIDL). TIDL oturumu kapanirken TIOVX/IPC'yi de kapatiyor; hat hala
    // calisirken kapatilirsa LDC/MSC grafikleri vxWaitGraph'ta sonsuza kadar bekliyor ve NULL gecisi asili
    // kaliyordu (2026-12-19, gdb ile dogrulandi). Bu yuzden TIDL hattan SONRA kapanir.
    g_stop.store(true);
    shared.cv.notify_all();
    GstAppSinkCallbacks empty_cb{};
    gst_app_sink_set_callbacks(GST_APP_SINK(left_sink), &empty_cb, nullptr, nullptr);
    gst_app_sink_set_callbacks(GST_APP_SINK(sde_sink), &empty_cb, nullptr, nullptr);
    if (right_raw) gst_app_sink_set_callbacks(GST_APP_SINK(right_raw), &empty_cb, nullptr, nullptr);
    if (left_raw) gst_app_sink_set_callbacks(GST_APP_SINK(left_raw), &empty_cb, nullptr, nullptr);
    if (faz_thread.joinable()) faz_thread.join();

    if (exp_thread.joinable()) exp_thread.join();
    if (yolo_thread.joinable()) yolo_thread.join();
    if (hiza_thread.joinable()) hiza_thread.join();
    if (map_thread.joinable()) map_thread.join();

    left_viz.stop();
    depth_viz.stop();

    gst_object_unref(left_sink);
    gst_object_unref(sde_sink);
    if (right_raw) gst_object_unref(right_raw);
    if (left_raw) gst_object_unref(left_raw);
    gst_element_set_state(main_pipe, GST_STATE_NULL);
    esleme_bosalt(esleme);
    if (esleme.left_src) {
        gst_object_unref(esleme.left_src);
        esleme.left_src = nullptr;
    }
    if (right_warp.src) {
        gst_object_unref(right_warp.src);
        right_warp.src = nullptr;
    }
    gst_object_unref(main_pipe);
    g_main_loop_unref(g_loop);
    g_loop = nullptr;

    http.stop();
    mavlink.stop();
    detector.reset();

    std::fprintf(stderr, "MERLIN_STEREO: clean shutdown\n");
    return 0;
}

} // namespace merlin_stereo

int main(int argc, char **argv) {
    try {
        return merlin_stereo::run_engine(argc, argv);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "MERLIN_STEREO HATA: %s\n", e.what());
        return 1;
    }
}
