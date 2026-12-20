#include "mavlink_pose.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <vector>

namespace merlin_stereo {

namespace {

double mono_now_sec() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

const char *arducopter_mode_name(uint32_t m) {
    switch (m) {
        case 0: return "STABILIZE";
        case 1: return "ACRO";
        case 2: return "ALT_HOLD";
        case 3: return "AUTO";
        case 4: return "GUIDED";
        case 5: return "LOITER";
        case 6: return "RTL";
        case 7: return "CIRCLE";
        case 9: return "LAND";
        case 11: return "DRIFT";
        case 13: return "SPORT";
        case 16: return "POSHOLD";
        case 17: return "BRAKE";
        case 18: return "THROW";
        case 21: return "SMART_RTL";
        case 23: return "FOLLOW";
        default: return "COPTER";
    }
}

uint16_t crc_accumulate(uint8_t b, uint16_t crc) {
    uint8_t ch = b ^ static_cast<uint8_t>(crc & 0xff);
    ch ^= (ch << 4);
    return (crc >> 8) ^ (static_cast<uint16_t>(ch) << 8) ^
           (static_cast<uint16_t>(ch) << 3) ^ (ch >> 4);
}

uint16_t mav_crc(const uint8_t *hdr_plus_payload, size_t len, uint8_t crc_extra) {
    uint16_t crc = 0xffff;
    for (size_t i = 0; i < len; ++i) crc = crc_accumulate(hdr_plus_payload[i], crc);
    crc = crc_accumulate(crc_extra, crc);
    return crc;
}

uint8_t crc_extra_for(uint32_t msg_id) {
    switch (msg_id) {
        case 0: return 50;   // HEARTBEAT
        case 30: return 39;  // ATTITUDE
        case 32: return 185; // LOCAL_POSITION_NED
        case 33: return 104; // GLOBAL_POSITION_INT
        case 76: return 152; // COMMAND_LONG
        default: return 0;
    }
}

template <typename T>
T read_le(const uint8_t *p, size_t pay_len, size_t off) {
    T v{};
    if (off < pay_len) {
        const size_t n = std::min(sizeof(T), pay_len - off);
        std::memcpy(&v, p + off, n);
    }
    return v;
}

std::vector<uint8_t> build_v2_packet(
    uint8_t seq, uint8_t sysid, uint8_t compid, uint32_t msgid,
    const uint8_t *payload, size_t plen, uint8_t crc_extra) {
    while (plen > 1 && payload[plen - 1] == 0) --plen;
    std::vector<uint8_t> pkt(10 + plen + 2, 0);
    pkt[0] = 0xFD;
    pkt[1] = static_cast<uint8_t>(plen);
    pkt[2] = 0;
    pkt[3] = 0;
    pkt[4] = seq;
    pkt[5] = sysid;
    pkt[6] = compid;
    pkt[7] = static_cast<uint8_t>(msgid & 0xff);
    pkt[8] = static_cast<uint8_t>((msgid >> 8) & 0xff);
    pkt[9] = static_cast<uint8_t>((msgid >> 16) & 0xff);
    std::memcpy(pkt.data() + 10, payload, plen);
    const uint16_t crc = mav_crc(pkt.data() + 1, 9 + plen, crc_extra);
    pkt[10 + plen] = static_cast<uint8_t>(crc & 0xff);
    pkt[11 + plen] = static_cast<uint8_t>(crc >> 8);
    return pkt;
}

} // namespace

MavlinkPose::MavlinkPose(int udp_port, int) : udp_port_(udp_port) {}

MavlinkPose::~MavlinkPose() { stop(); }

void MavlinkPose::start() {
    if (running_.exchange(true)) return;
    fd_ = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (fd_ < 0) {
        std::fprintf(stderr, "MAVLink uyari: UDP socket acilamadi, kamera cercevesi kullanilacak.\n");
        running_ = false;
        return;
    }
    int yes = 1;
    ::setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = inet_addr("127.0.0.1");
    addr.sin_port = htons(static_cast<uint16_t>(udp_port_));
    if (::bind(fd_, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
        std::fprintf(stderr, "MAVLink uyari: UDP 127.0.0.1:%d baglanamadi (mesgul olabilir), kamera cercevesi aktif.\n",
                     udp_port_);
        ::close(fd_);
        fd_ = -1;
        running_ = false;
        return;
    }

    thread_ = std::thread(&MavlinkPose::io_loop, this);
    std::fprintf(stderr, "MAVLink dinleniyor: udpin:127.0.0.1:%d\n", udp_port_);
}

void MavlinkPose::stop() {
    if (!running_.exchange(false)) return;
    if (fd_ >= 0) {
        ::shutdown(fd_, SHUT_RDWR);
        ::close(fd_);
        fd_ = -1;
    }
    if (thread_.joinable()) thread_.join();
}

void MavlinkPose::send_message_interval_requests(int fd, uint8_t target_sys, uint8_t target_comp) {
    // ArduCopter'a hic parametre yazmadan yalniz bu porttaki akis hizini talep et:
    // 1. Pasif companion HEARTBEAT (MAV_TYPE_ONBOARD_CONTROLLER=18, MAV_AUTOPILOT_INVALID=8)
    static uint8_t seq = 0;
    uint8_t hb[9]{};
    // ordered: custom_mode(0..3), type(4), autopilot(5), base_mode(6), system_status(7), mavlink_version(8)
    hb[4] = 18;
    hb[5] = 8;
    hb[8] = 3;
    auto hb_pkt = build_v2_packet(seq++, 254, 191, 0, hb, sizeof(hb), 50);
    ::send(fd, hb_pkt.data(), hb_pkt.size(), 0);

    auto req_msg = [&](float msg_id, float interval_us) {
        // COMMAND_LONG wire order: 7 floats (28 B), command u16 (2 B), target_sys u8, target_comp u8, conf u8
        uint8_t p[33]{};
        const float params[7] = {msg_id, interval_us, 0, 0, 0, 0, 0};
        std::memcpy(p, params, 28);
        const uint16_t cmd = 511; // MAV_CMD_SET_MESSAGE_INTERVAL
        std::memcpy(p + 28, &cmd, 2);
        p[30] = target_sys;
        p[31] = target_comp;
        p[32] = 0;
        auto pkt = build_v2_packet(seq++, 254, 191, 76, p, sizeof(p), 152);
        ::send(fd, pkt.data(), pkt.size(), 0);
    };
    req_msg(30.0f, 20000.0f);  // ATTITUDE @ 50 Hz (goruntu-yonelim zaman eslemesi icin)
    req_msg(32.0f, 100000.0f); // LOCAL_POSITION_NED @ 10 Hz
    req_msg(33.0f, 200000.0f); // GLOBAL_POSITION_INT @ 5 Hz
}

void MavlinkPose::io_loop() {
    uint8_t buf[2048];
    bool peer_connected = false;
    double last_req = 0.0;

    while (running_.load()) {
        pollfd pfd{fd_, POLLIN, 0};
        int rc = ::poll(&pfd, 1, 250);
        if (rc < 0) break;
        if (rc == 0) {
            const double now = mono_now_sec();
            if (peer_connected && now - last_att_sec_ > 2.0 && now - last_req > 4.0) {
                last_req = now;
                send_message_interval_requests(fd_, sys_id_, comp_id_);
            }
            continue;
        }
        sockaddr_storage src{};
        socklen_t slen = sizeof(src);
        ssize_t n = ::recvfrom(fd_, buf, sizeof(buf), 0, reinterpret_cast<sockaddr *>(&src), &slen);
        if (n <= 0) continue;

        if (!peer_connected) {
            if (::connect(fd_, reinterpret_cast<sockaddr *>(&src), slen) == 0) {
                peer_connected = true;
            }
        }
        handle_packet(buf, static_cast<size_t>(n), &src, slen);
        const double now = mono_now_sec();
        if (peer_connected && have_hb_ && (now - last_att_sec_ > 1.5) && (now - last_req > 3.0)) {
            last_req = now;
            send_message_interval_requests(fd_, sys_id_, comp_id_);
        }
    }
}

void MavlinkPose::handle_packet(const uint8_t *buf, size_t len, const void *, size_t) {
    size_t pos = 0;
    while (pos < len) {
        const uint8_t stx = buf[pos];
        if (stx == 0xFD && pos + 12 <= len) {
            const size_t plen = buf[pos + 1];
            const bool signed_pkt = (buf[pos + 2] & 0x01) != 0;
            const size_t total = 10 + plen + 2 + (signed_pkt ? 13 : 0);
            if (pos + total > len) break;
            const uint32_t msgid = static_cast<uint32_t>(buf[pos + 7]) |
                                   (static_cast<uint32_t>(buf[pos + 8]) << 8) |
                                   (static_cast<uint32_t>(buf[pos + 9]) << 16);
            const uint8_t extra = crc_extra_for(msgid);
            if (extra != 0) {
                const uint16_t expected = mav_crc(buf + pos + 1, 9 + plen, extra);
                const uint16_t got = static_cast<uint16_t>(buf[pos + 10 + plen]) |
                                     (static_cast<uint16_t>(buf[pos + 11 + plen]) << 8);
                if (expected == got) {
                    const uint8_t *pay = buf + pos + 10;
                    const double now = mono_now_sec();
                    std::lock_guard<std::mutex> lock(mtx_);
                    if (msgid == 0) {
                        const auto type = read_le<uint8_t>(pay, plen, 4);
                        if (type == 2 || type == 1 || type == 3 || type == 4 || type == 13 || type == 14) {
                            sys_id_ = buf[pos + 5];
                            comp_id_ = buf[pos + 6];
                            const auto custom_mode = read_le<uint32_t>(pay, plen, 0);
                            const auto base_mode = read_le<uint8_t>(pay, plen, 6);
                            system_status_ = read_le<uint8_t>(pay, plen, 7);
                            armed_ = (base_mode & 0x80) != 0;
                            flight_mode_ = arducopter_mode_name(custom_mode);
                            have_hb_ = true;
                            last_hb_sec_ = now;
                        }
                    } else if (msgid == 30) {
                        roll_rad_ = read_le<float>(pay, plen, 4);
                        pitch_rad_ = read_le<float>(pay, plen, 8);
                        yaw_rad_ = read_le<float>(pay, plen, 12);
                        last_att_sec_ = now;
                        att_gecmis_.push_back({now, roll_rad_, pitch_rad_, yaw_rad_});
                        while (att_gecmis_.size() > 150) att_gecmis_.pop_front();
                    } else if (msgid == 32) {
                        ned_pos_[0] = read_le<float>(pay, plen, 4);
                        ned_pos_[1] = read_le<float>(pay, plen, 8);
                        ned_pos_[2] = read_le<float>(pay, plen, 12);
                        last_loc_sec_ = now;
                        if (std::isfinite(ned_pos_[0]) && std::isfinite(ned_pos_[1]) && std::isfinite(ned_pos_[2])) {
                            konum_gecmis_.push_back({now, ned_pos_});
                            while (konum_gecmis_.size() > 32) konum_gecmis_.pop_front();
                        } else konum_gecmis_.clear();
                    } else if (msgid == 33) {
                        lat_ = read_le<int32_t>(pay, plen, 4) * 1e-7;
                        lon_ = read_le<int32_t>(pay, plen, 8) * 1e-7;
                        rel_alt_m_ = read_le<int32_t>(pay, plen, 16) * 1e-3f;
                    }
                }
            }
            pos += total;
        } else if (stx == 0xFE && pos + 8 <= len) {
            const size_t plen = buf[pos + 1];
            const size_t total = 6 + plen + 2;
            if (pos + total > len) break;
            const uint32_t msgid = buf[pos + 5];
            const uint8_t extra = crc_extra_for(msgid);
            if (extra != 0) {
                const uint16_t expected = mav_crc(buf + pos + 1, 5 + plen, extra);
                const uint16_t got = static_cast<uint16_t>(buf[pos + 6 + plen]) |
                                     (static_cast<uint16_t>(buf[pos + 7 + plen]) << 8);
                if (expected == got) {
                    const uint8_t *pay = buf + pos + 6;
                    const double now = mono_now_sec();
                    std::lock_guard<std::mutex> lock(mtx_);
                    if (msgid == 0 && read_le<uint8_t>(pay, plen, 4) != 18) {
                        sys_id_ = buf[pos + 3];
                        comp_id_ = buf[pos + 4];
                        const auto custom_mode = read_le<uint32_t>(pay, plen, 0);
                        const auto base_mode = read_le<uint8_t>(pay, plen, 6);
                        system_status_ = read_le<uint8_t>(pay, plen, 7);
                        armed_ = (base_mode & 0x80) != 0;
                        flight_mode_ = arducopter_mode_name(custom_mode);
                        have_hb_ = true;
                        last_hb_sec_ = now;
                    } else if (msgid == 30) {
                        roll_rad_ = read_le<float>(pay, plen, 4);
                        pitch_rad_ = read_le<float>(pay, plen, 8);
                        yaw_rad_ = read_le<float>(pay, plen, 12);
                        last_att_sec_ = now;
                        att_gecmis_.push_back({now, roll_rad_, pitch_rad_, yaw_rad_});
                        while (att_gecmis_.size() > 150) att_gecmis_.pop_front();
                    } else if (msgid == 32) {
                        ned_pos_[0] = read_le<float>(pay, plen, 4);
                        ned_pos_[1] = read_le<float>(pay, plen, 8);
                        ned_pos_[2] = read_le<float>(pay, plen, 12);
                        last_loc_sec_ = now;
                        if (std::isfinite(ned_pos_[0]) && std::isfinite(ned_pos_[1]) && std::isfinite(ned_pos_[2])) {
                            konum_gecmis_.push_back({now, ned_pos_});
                            while (konum_gecmis_.size() > 32) konum_gecmis_.pop_front();
                        } else konum_gecmis_.clear();
                    } else if (msgid == 33) {
                        lat_ = read_le<int32_t>(pay, plen, 4) * 1e-7;
                        lon_ = read_le<int32_t>(pay, plen, 8) * 1e-7;
                        rel_alt_m_ = read_le<int32_t>(pay, plen, 16) * 1e-3f;
                    }
                }
            }
            pos += total;
        } else {
            ++pos;
        }
    }
}

PoseSnapshot MavlinkPose::snapshot(float camera_pitch_deg, double t_cekim) const {
    PoseSnapshot p;
    const double now = mono_now_sec();

    float roll = 0.0f, pitch = 0.0f, yaw = 0.0f;
    std::array<float, 3> ned{0.0f, 0.0f, 0.0f};
    {
        std::lock_guard<std::mutex> lock(mtx_);
        p.connected = have_hb_ && (now - last_hb_sec_ < 3.0);
        p.armed = armed_;
        p.system_status = system_status_;
        p.flight_mode = p.connected ? flight_mode_ : "YOK";
        p.lat = lat_;
        p.lon = lon_;
        p.rel_alt_m = rel_alt_m_;

        const bool att_ok = p.connected && now - last_att_sec_ < .18 && !att_gecmis_.empty() &&
                            (t_cekim <= 0. || (t_cekim >= att_gecmis_.front().t - .04 &&
                             t_cekim < last_att_sec_ + .08)) &&
                            std::isfinite(roll_rad_) && std::isfinite(pitch_rad_) && std::isfinite(yaw_rad_);
        const bool ekf_ok = att_ok && now - last_loc_sec_ < .35 && konum_gecmis_.size() >= 2 &&
                            (t_cekim <= 0. || (t_cekim >= konum_gecmis_.front().t &&
                             t_cekim < last_loc_sec_ + .15)) &&
                            std::isfinite(ned_pos_[0]) && std::isfinite(ned_pos_[1]) && std::isfinite(ned_pos_[2]);

        if (ekf_ok) {
            p.pose_mode = "ekf";
            roll = roll_rad_;
            pitch = pitch_rad_;
            yaw = yaw_rad_;
            ned = ned_pos_;
            if (t_cekim > 0.) {
                size_t hi = 1;
                while (hi + 1 < konum_gecmis_.size() && konum_gecmis_[hi].t < t_cekim) ++hi;
                const auto &l = konum_gecmis_[hi-1], &h = konum_gecmis_[hi];
                const double dt = h.t - l.t;
                if (dt <= 0.001 || dt > 0.30) {
                    p.pose_mode = "attitude";
                    ned = {};
                } else {
                    const float k = std::min(1.75, (t_cekim - l.t) / dt);
                    for (int i=0; i<3; ++i) ned[i] = l.ned[i] + k * (h.ned[i] - l.ned[i]);
                }
            }
        } else if (att_ok) {
            p.pose_mode = "attitude";
            roll = roll_rad_;
            pitch = pitch_rad_;
            yaw = yaw_rad_;
        } else {
            p.pose_mode = "camera";
        }
        if (att_ok && t_cekim > 0.0 && att_gecmis_.size() >= 2) {
            const auto &q = att_gecmis_;
            if (t_cekim >= q.back().t) {
                roll = q.back().r; pitch = q.back().p; yaw = q.back().y;
            } else if (t_cekim <= q.front().t) {
                roll = q.front().r; pitch = q.front().p; yaw = q.front().y;
            } else {
                size_t lo = 0, hi = q.size() - 1;
                while (hi - lo > 1) {
                    const size_t mid = (lo + hi) / 2;
                    if (q[mid].t <= t_cekim) lo = mid; else hi = mid;
                }
                if (q[hi].t - q[lo].t > .12) {
                    p.pose_mode = "camera";
                    ned = {};
                }
                const float a = static_cast<float>((t_cekim - q[lo].t) / std::max(1e-6, q[hi].t - q[lo].t));
                roll = q[lo].r + a * (q[hi].r - q[lo].r);
                pitch = q[lo].p + a * (q[hi].p - q[lo].p);
                float dy = q[hi].y - q[lo].y;
                if (dy > 3.14159265f) dy -= 6.2831853f;
                if (dy < -3.14159265f) dy += 6.2831853f;
                yaw = q[lo].y + a * dy;
            }
        }
    }

    if (!std::isfinite(roll) || !std::isfinite(pitch) || !std::isfinite(yaw)) {
        p.pose_mode = "camera";
        return p;
    }
    constexpr float kRadToDeg = 180.0f / 3.1415926535f;
    p.roll_deg = roll * kRadToDeg;
    p.pitch_deg = pitch * kRadToDeg;
    p.yaw_deg = yaw * kRadToDeg;

    // NED -> ENU: E = N_y, N = N_x, U = -N_z
    p.pos_enu = {ned[1], ned[0], -ned[2]};
    p.cam_pos_enu = p.pos_enu;

    // 1. Kamera optik (X=sag, Y=asagi, Z=ileri) -> Govde FRD (egimli montaj acisi theta ile):
    // R_bc = R_y(theta) * R_cb0, burada theta = camera_pitch_deg * pi/180 (negatif = asagi)
    const float th_cam = camera_pitch_deg * (3.1415926535f / 180.0f);
    const float ct = std::cos(th_cam), st = std::sin(th_cam);
    const float R_bc[9] = {
        0.0f, st,   ct,
        1.0f, 0.0f, 0.0f,
        0.0f, ct,  -st
    };

    // 2. Govde FRD -> Dunya NED: R_nb = R_z(yaw) * R_y(pitch) * R_x(roll)
    const float cr = std::cos(roll), sr = std::sin(roll);
    const float cp = std::cos(pitch), sp = std::sin(pitch);
    const float cy = std::cos(yaw), sy = std::sin(yaw);
    const float R_nb[9] = {
        cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
        sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
        -sp,     cp * sr,                cp * cr
    };

    // cam_R_ned = R_nb * R_bc
    float C_ned[9]{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            C_ned[i * 3 + j] = R_nb[i * 3 + 0] * R_bc[0 * 3 + j] +
                               R_nb[i * 3 + 1] * R_bc[1 * 3 + j] +
                               R_nb[i * 3 + 2] * R_bc[2 * 3 + j];
        }
    }

    // Dunya NED -> ENU: [E; N; U] = [row1; row0; -row2]
    for (int j = 0; j < 3; ++j) {
        p.cam_R_enu[0 * 3 + j] =  C_ned[1 * 3 + j];
        p.cam_R_enu[1 * 3 + j] =  C_ned[0 * 3 + j];
        p.cam_R_enu[2 * 3 + j] = -C_ned[2 * 3 + j];
    }

    return p;
}

} // namespace merlin_stereo
