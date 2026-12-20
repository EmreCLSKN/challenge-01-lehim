#include "http_server.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <ctime>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>

namespace merlin_stereo {

namespace {

std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

std::string mime_for(const std::string &path) {
    auto dot = path.find_last_of('.');
    const std::string ext = (dot == std::string::npos) ? "" : path.substr(dot + 1);
    if (ext == "html") return "text/html; charset=utf-8";
    if (ext == "js" || ext == "mjs") return "application/javascript; charset=utf-8";
    if (ext == "css") return "text/css; charset=utf-8";
    if (ext == "json") return "application/json; charset=utf-8";
    if (ext == "svg") return "image/svg+xml";
    if (ext == "png") return "image/png";
    return "application/octet-stream";
}

bool send_all(int fd, const char *data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

void send_response(int fd, int code, const char *status, const std::string &ctype,
                   const char *body, size_t len, const std::string &extra_hdr = "") {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: " << ctype << "\r\n"
        << "Content-Length: " << len << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Access-Control-Allow-Headers: Content-Type\r\n"
        << "Cache-Control: no-store\r\n"
        << extra_hdr
        << "Connection: close\r\n\r\n";
    const std::string hs = hdr.str();
    if (!send_all(fd, hs.data(), hs.size())) return;
    if (len > 0 && body) send_all(fd, body, len);
}

bool extract_json_number(const std::string &body, const char *key, double &val) {
    const std::string pat = std::string("\"") + key + "\"";
    auto pos = body.find(pat);
    if (pos == std::string::npos) return false;
    pos = body.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < body.size() && std::isspace(static_cast<unsigned char>(body[pos]))) ++pos;
    char *end = nullptr;
    const double v = std::strtod(body.c_str() + pos, &end);
    if (end == body.c_str() + pos || !std::isfinite(v)) return false;
    val = v;
    return true;
}

bool extract_json_bool(const std::string &body, const char *key, bool &val) {
    const std::string pat = std::string("\"") + key + "\"";
    auto pos = body.find(pat);
    if (pos == std::string::npos) return false;
    pos = body.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < body.size() && std::isspace(static_cast<unsigned char>(body[pos]))) ++pos;
    if (body.compare(pos, 4, "true") == 0) { val = true; return true; }
    if (body.compare(pos, 5, "false") == 0) { val = false; return true; }
    return false;
}

uint32_t parse_query_u32(const std::string &query, const char *key, uint32_t def) {
    const std::string k = std::string(key) + "=";
    size_t pos = 0;
    while (pos < query.size()) {
        if (query.compare(pos, k.size(), k) == 0 && (pos == 0 || query[pos - 1] == '&')) {
            char *end = nullptr;
            unsigned long v = std::strtoul(query.c_str() + pos + k.size(), &end, 10);
            if (end != query.c_str() + pos + k.size()) return static_cast<uint32_t>(v);
        }
        auto amp = query.find('&', pos);
        if (amp == std::string::npos) break;
        pos = amp + 1;
    }
    return def;
}

} // namespace

HttpServer::HttpServer(int port, const std::string &web_dir, VoxelMap &map, RuntimeConfig &cfg)
    : port_(port), web_dir_(web_dir), map_(map), cfg_(cfg) {}

HttpServer::~HttpServer() { stop(); }

void HttpServer::start() {
    if (running_.exchange(true)) return;
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) throw std::runtime_error("HTTP socket acilamadi");
    int yes = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(port_));
    if (::bind(listen_fd_, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("HTTP port baglanamadi: " + std::to_string(port_));
    }
    if (::listen(listen_fd_, 32) < 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("HTTP listen basarisiz");
    }
    accept_thread_ = std::thread(&HttpServer::accept_loop, this);
    std::fprintf(stderr, "HTTP sunucusu hazir: http://0.0.0.0:%d\n", port_);
}

void HttpServer::stop() {
    if (!running_.exchange(false)) return;
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (accept_thread_.joinable()) accept_thread_.join();
    for (int i = 0; i < 40 && active_clients_.load() > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
}

void HttpServer::publish_snapshot(TelemetrySnapshot snap) {
    std::lock_guard<std::mutex> lock(snap_mtx_);
    snap_ = std::move(snap);
}

void HttpServer::accept_loop() {
    while (running_.load()) {
        sockaddr_in cli{};
        socklen_t len = sizeof(cli);
        int fd = ::accept(listen_fd_, reinterpret_cast<sockaddr *>(&cli), &len);
        if (fd < 0) continue;
        if (active_clients_.load() >= 16) {
            ::close(fd);
            continue;
        }
        active_clients_.fetch_add(1);
        std::thread([this, fd]() {
            handle_client(fd);
            ::close(fd);
            active_clients_.fetch_sub(1);
        }).detach();
    }
}

std::string HttpServer::build_state_json() const {
    TelemetrySnapshot s;
    {
        std::lock_guard<std::mutex> lock(snap_mtx_);
        s = snap_;
    }
    int min_conf, min_hits;
    float z_min, z_max, pitch_deg, baseline_m, disp_shift;
    bool person_only;
    {
        std::lock_guard<std::mutex> lock(cfg_.mtx);
        disp_shift = cfg_.disp_shift_total;
        min_conf = cfg_.min_conf;
        z_min = cfg_.z_min_m;
        z_max = cfg_.z_max_m;
        pitch_deg = cfg_.camera_pitch_deg;
        baseline_m = cfg_.baseline_m;
        person_only = cfg_.person_only;
        min_hits = cfg_.voxel_min_hits;
    }

    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    const double yas = (ts.tv_sec + ts.tv_nsec * 1e-9 - s.capture_s) * 1000.0;
    std::ostringstream js;
    js.imbue(std::locale::classic());
    js << std::fixed << std::setprecision(4);
    js << "{"
       << "\"capture_s\":" << std::setprecision(6) << s.capture_s << ","
       << "\"age_ms\":" << std::setprecision(1) << (s.capture_s > 0 ? yas : -1.) << ","
       << "\"depth_match\":" << (s.depth_match ? "true" : "false") << ","
       << std::setprecision(4)
       << "\"mode\":\"" << json_escape(s.run_mode) << "\","
       << "\"model\":\"" << json_escape(s.model_name) << "\","
       << "\"calibrated\":" << (s.calibrated ? "true" : "false") << ","
       << "\"calib_note\":\"" << json_escape(s.calib_note) << "\","
       << "\"stereo_w\":" << s.stereo_w << ","
       << "\"stereo_h\":" << s.stereo_h << ","
       << "\"disp_max\":" << s.disp_max << ","
       << "\"fx\":" << s.fx << ",\"fy\":" << s.fy << ","
       << "\"cx\":" << s.cx << ",\"cy\":" << s.cy << ","
       << "\"baseline_m\":" << baseline_m << ","
       << "\"camera_pitch_deg\":" << pitch_deg << ","
       << "\"min_conf\":" << min_conf << ","
       << "\"disp_shift_px\":" << disp_shift << ","
       << "\"z_min_m\":" << z_min << ","
       << "\"z_max_m\":" << z_max << ","
       << "\"person_only\":" << (person_only ? "true" : "false") << ","
       << "\"voxel_min_hits\":" << min_hits << ","
       << "\"voxel_size\":" << map_.voxel_size() << ","
       << "\"voxel_count\":" << map_.visible_count(min_hits) << ","
       << "\"reset_epoch\":" << s.reset_epoch << ","
       << "\"yolo_ms\":" << std::setprecision(2) << s.yolo_ms << ","
       << "\"center_depth_m\":" << std::setprecision(3) << s.center_depth_m << ","
       << "\"fps\":{\"sde\":" << std::setprecision(1) << s.fps_sde
       << ",\"yolo\":" << s.fps_yolo << ",\"map\":" << s.fps_map << "},"
       << "\"mavlink\":{"
       << "\"connected\":" << (s.mavlink.connected ? "true" : "false") << ","
       << "\"armed\":" << (s.mavlink.armed ? "true" : "false") << ","
       << "\"flight_mode\":\"" << json_escape(s.mavlink.flight_mode) << "\","
       << "\"pose_mode\":\"" << json_escape(s.mavlink.pose_mode) << "\","
       << "\"vo_inlier\":" << s.mavlink.vo_inlier << ","
       << "\"vo_age_ms\":" << s.mavlink.vo_age_ms << ","
       << "\"vo_ms\":" << std::setprecision(3) << s.mavlink.vo_ms << ","
       << "\"roll_deg\":" << std::setprecision(2) << s.mavlink.roll_deg << ","
       << "\"pitch_deg\":" << s.mavlink.pitch_deg << ","
       << "\"yaw_deg\":" << s.mavlink.yaw_deg << ","
       << "\"rel_alt_m\":" << std::setprecision(3) << s.mavlink.rel_alt_m << ","
       << "\"lat\":" << std::setprecision(7) << s.mavlink.lat << ","
       << "\"lon\":" << s.mavlink.lon << ","
       << std::setprecision(4)
       << "\"pos_enu\":[" << s.mavlink.pos_enu[0] << "," << s.mavlink.pos_enu[1] << "," << s.mavlink.pos_enu[2] << "],"
       << "\"cam_pos_enu\":[" << s.mavlink.cam_pos_enu[0] << "," << s.mavlink.cam_pos_enu[1] << "," << s.mavlink.cam_pos_enu[2] << "],"
       << "\"cam_R_enu\":[";
    for (int i = 0; i < 9; ++i) {
        if (i) js << ',';
        js << s.mavlink.cam_R_enu[i];
    }
    js << "]},\"tracks\":[";
    for (size_t i = 0; i < s.tracks.size(); ++i) {
        const auto &t = s.tracks[i];
        if (i) js << ',';
        js << "{"
           << "\"id\":" << t.track_id << ","
           << "\"class_id\":" << t.class_id << ","
           << "\"coco_id\":" << t.coco_id << ","
           << "\"label\":\"" << json_escape(t.label) << "\","
           << "\"score\":" << std::setprecision(3) << t.score << ","
           << "\"nx1\":" << std::setprecision(4) << t.nx1 << ","
           << "\"ny1\":" << t.ny1 << ","
           << "\"nx2\":" << t.nx2 << ","
           << "\"ny2\":" << t.ny2 << ","
           << "\"has_depth\":" << (t.has_depth ? "true" : "false") << ","
           << "\"disp_px\":" << std::setprecision(2) << t.disp_px << ","
           << "\"distance_m\":" << std::setprecision(3) << t.distance_m << ","
           << "\"sigma_z_m\":" << t.sigma_z_m << ","
           << "\"conf_avg\":" << std::setprecision(2) << t.conf_avg << ","
           << "\"samples\":" << t.disp_samples << ","
           << "\"cam_xyz\":[" << std::setprecision(3) << t.cam_xyz[0] << "," << t.cam_xyz[1] << "," << t.cam_xyz[2] << "],"
           << "\"world_enu\":[" << t.world_enu[0] << "," << t.world_enu[1] << "," << t.world_enu[2] << "]"
           << "}";
    }
    js << "]}";
    return js.str();
}

void HttpServer::apply_config_json(const std::string &body) {
    double v = 0.0;
    bool b = true;
    std::lock_guard<std::mutex> lock(cfg_.mtx);
    if (extract_json_number(body, "min_conf", v))
        cfg_.min_conf = std::clamp(static_cast<int>(std::lround(v)), 0, 7);
    if (extract_json_number(body, "z_max_m", v))
        cfg_.z_max_m = std::clamp(static_cast<float>(v), 2.0f, 80.0f);
    if (extract_json_number(body, "camera_pitch_deg", v))
        cfg_.camera_pitch_deg = std::clamp(static_cast<float>(v), -90.0f, 45.0f);
    if (extract_json_number(body, "baseline_m", v))
        cfg_.baseline_m = std::clamp(static_cast<float>(v), 0.02f, 2.0f);
    if (extract_json_number(body, "voxel_min_hits", v))
        cfg_.voxel_min_hits = std::clamp(static_cast<int>(std::lround(v)), 1, 10);
    if (extract_json_number(body, "score_thresh", v))
        cfg_.score_thresh = std::clamp(static_cast<float>(v), 0.1f, 0.95f);
    if (extract_json_bool(body, "person_only", b))
        cfg_.person_only = b;
    if (extract_json_number(body, "disp_shift_px", v))
        cfg_.disp_shift_pending += std::clamp(static_cast<float>(v), -20.0f, 20.0f);
    if (extract_json_bool(body, "kalibre_kaydet", b) && b)
        cfg_.kalibre_kaydet = true;
}

void HttpServer::handle_client(int fd) {
    timeval tv{3, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    std::string req;
    req.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    while (req.size() < 65536) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        req.append(buf, static_cast<size_t>(n));
        hdr_end = req.find("\r\n\r\n");
        if (hdr_end != std::string::npos) break;
    }
    if (hdr_end == std::string::npos) return;

    const auto line_end = req.find("\r\n");
    const std::string line = req.substr(0, line_end);
    auto sp1 = line.find(' ');
    auto sp2 = (sp1 == std::string::npos) ? std::string::npos : line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return;
    const std::string method = line.substr(0, sp1);
    const std::string target = line.substr(sp1 + 1, sp2 - sp1 - 1);

    // Content-Length varsa govdeyi oku
    size_t content_len = 0;
    {
        std::string lower_hdr = req.substr(0, hdr_end);
        for (char &c : lower_hdr) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        auto cl = lower_hdr.find("\r\ncontent-length:");
        if (cl != std::string::npos) {
            content_len = std::min<size_t>(16384, std::strtoul(lower_hdr.c_str() + cl + 17, nullptr, 10));
        }
    }
    std::string body = req.substr(hdr_end + 4);
    while (body.size() < content_len) {
        ssize_t n = ::recv(fd, buf, std::min(sizeof(buf), content_len - body.size()), 0);
        if (n <= 0) break;
        body.append(buf, static_cast<size_t>(n));
    }
    if (body.size() > content_len) body.resize(content_len);

    if (method == "OPTIONS") {
        send_response(fd, 204, "No Content", "text/plain", nullptr, 0);
        return;
    }

    auto qpos = target.find('?');
    const std::string path = (qpos == std::string::npos) ? target : target.substr(0, qpos);
    const std::string query = (qpos == std::string::npos) ? "" : target.substr(qpos + 1);

    if (method == "GET" && path == "/api/state") {
        const std::string js = build_state_json();
        send_response(fd, 200, "OK", "application/json; charset=utf-8", js.data(), js.size());
        return;
    }

    if (method == "GET" && path == "/api/voxels") {
        const uint32_t since = parse_query_u32(query, "since", 0);
        const uint32_t max_n = parse_query_u32(query, "max", 2500);
        int min_hits = 2;
        {
            std::lock_guard<std::mutex> lock(cfg_.mtx);
            min_hits = cfg_.voxel_min_hits;
        }
        const auto pkt = map_.serialize_delta(since, max_n, min_hits, parse_query_u32(query, "live", 0) != 0);
        send_response(fd, 200, "OK", "application/octet-stream",
                      reinterpret_cast<const char *>(pkt.data()), pkt.size());
        return;
    }

    if (method == "GET" && path == "/api/map.ply") {
        int min_hits = 2;
        {
            std::lock_guard<std::mutex> lock(cfg_.mtx);
            min_hits = cfg_.voxel_min_hits;
        }
        const auto ply = map_.serialize_ply(min_hits);
        send_response(fd, 200, "OK", "application/octet-stream",
                      reinterpret_cast<const char *>(ply.data()), ply.size(),
                      "Content-Disposition: attachment; filename=\"merlin-3d-map.ply\"\r\n");
        return;
    }

    if (method == "POST" && path == "/api/map/reset") {
        map_.reset();
        const std::string js = "{\"ok\":true,\"reset_epoch\":" + std::to_string(map_.reset_epoch()) + "}";
        send_response(fd, 200, "OK", "application/json; charset=utf-8", js.data(), js.size());
        return;
    }

    if (method == "POST" && path == "/api/config") {
        apply_config_json(body);
        const std::string js = "{\"ok\":true}";
        send_response(fd, 200, "OK", "application/json; charset=utf-8", js.data(), js.size());
        return;
    }

    // Statik dosyalar
    std::string rel;
    if (method == "GET" && (path == "/" || path == "/index.html")) {
        rel = "index.html";
    } else if (method == "GET" && path.rfind("/static/", 0) == 0) {
        rel = path.substr(8);
    }

    if (!rel.empty() && rel.find("..") == std::string::npos &&
        rel.find('\\') == std::string::npos && rel.front() != '/') {
        const std::filesystem::path full = std::filesystem::path(web_dir_) / rel;
        std::ifstream f(full, std::ios::binary);
        if (f) {
            std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            send_response(fd, 200, "OK", mime_for(full.string()), data.data(), data.size());
            return;
        }
    }

    const std::string msg = "Not Found\n";
    send_response(fd, 404, "Not Found", "text/plain; charset=utf-8", msg.data(), msg.size());
}

} // namespace merlin_stereo
