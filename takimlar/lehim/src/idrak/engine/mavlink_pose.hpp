#pragma once

#include "common.hpp"
#include <atomic>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

namespace merlin_stereo {

class MavlinkPose {
public:
    MavlinkPose(int udp_port = 14550, int send_back_port = 0);
    ~MavlinkPose();

    void start();
    void stop();
    // t_cekim > 0: yonelim o ana (goruntunun cekildigi an, CLOCK_MONOTONIC sn) interpolasyonla alinir.
    // Elle hizli cevirince "son" yonelim kareden ~100 ms yeni oldugu icin sabit nesneler kayiyordu.
    PoseSnapshot snapshot(float camera_pitch_deg, double t_cekim = -1.0) const;

private:
    void io_loop();
    void handle_packet(const uint8_t *buf, size_t len, const void *src_addr, size_t addr_len);
    void send_message_interval_requests(int fd, uint8_t target_sys, uint8_t target_comp);

    int udp_port_ = 14550;
    int fd_ = -1;
    std::atomic<bool> running_{false};
    std::thread thread_;

    mutable std::mutex mtx_;
    bool have_hb_ = false;
    bool armed_ = false;
    uint8_t sys_id_ = 1;
    uint8_t comp_id_ = 1;
    uint8_t system_status_ = 0;
    std::string flight_mode_ = "UNKNOWN";

    double last_hb_sec_ = 0.0;
    double last_att_sec_ = 0.0;
    double last_loc_sec_ = 0.0;

    float roll_rad_ = 0.0f;
    float pitch_rad_ = 0.0f;
    float yaw_rad_ = 0.0f;
    std::array<float, 3> ned_pos_{0.0f, 0.0f, 0.0f};
    double lat_ = 0.0;
    double lon_ = 0.0;
    float rel_alt_m_ = 0.0f;

    struct KonumOrnek { double t; std::array<float, 3> ned; };
    std::deque<KonumOrnek> konum_gecmis_;
    struct AttOrnek { double t; float r, p, y; };
    std::deque<AttOrnek> att_gecmis_;  // ~3 sn (50 Hz)
};

} // namespace merlin_stereo
