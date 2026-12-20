#pragma once

#include "common.hpp"
#include "voxel_map.hpp"
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace merlin_stereo {

class HttpServer {
public:
    HttpServer(int port, const std::string &web_dir, VoxelMap &map, RuntimeConfig &cfg);
    ~HttpServer();

    void start();
    void stop();
    void publish_snapshot(TelemetrySnapshot snap);

private:
    void accept_loop();
    void handle_client(int fd);
    std::string build_state_json() const;
    void apply_config_json(const std::string &body);

    int port_ = 8090;
    std::string web_dir_;
    VoxelMap &map_;
    RuntimeConfig &cfg_;

    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::atomic<int> active_clients_{0};
    std::thread accept_thread_;

    mutable std::mutex snap_mtx_;
    TelemetrySnapshot snap_;
};

} // namespace merlin_stereo
