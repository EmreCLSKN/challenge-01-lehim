#include "fusion.hpp"
#include "konum.hpp"
#include <cassert>
#include <cstdio>
#include <vector>

using namespace merlin_stereo;

int main() {
    VoPaylasim vo;
    VoDurum a, b, kayip;
    a.gecerli = b.gecerli = true;
    a.inlier = b.inlier = 40;
    b.pos_enu = {0.1f,0,0};
    vo.ekle(1.0, a);
    vo.ekle(1.1, b);
    vo.ekle(1.2, kayip);
    PoseSnapshot p;
    p.connected = true;
    p.pose_mode = "attitude";
    auto q = p;
    vo.uygula(q, 1.05);
    assert(q.konum_var() && std::abs(q.pos_enu[0] - .05f) < 1e-4f);
    q = p;
    vo.uygula(q, 1.21);
    assert(!q.konum_var());
    q = p;
    q.pose_mode = "ekf";
    q.pos_enu[0] = 7;
    vo.uygula(q, 1.21);
    assert(q.pos_enu[0] == 7);

    FusionEngine f;
    CalibConfig c;
    c.width = 640; c.height = 480; c.fx = c.fy = 500; c.cx = 320; c.cy = 240;
    // 500 px × 0.04 m / 10 px = 2 m.
    std::vector<int16_t> d(640*480, (10*16 << 3) | 7);
    p.pose_mode = "vo"; p.vo_inlier = 40;
    float center = 0.f;
    const std::vector<std::string> names{"person"};
    const std::vector<int> ids{1};
    auto frame = [&](double t, float x, const int16_t *depth, float score = .76f) {
        return f.update({{0,score,x,210,x+22,270}},640,480,depth,640,480,c,.04f,
                        3,.4f,8.f,63,p,t,names,ids,center);
    };
    for (int i=0; i<3; ++i)
        assert(frame(2.0+i*.05,309,d.data()).empty());
    const auto orig = frame(2.15,309,d.data());
    assert(orig.size() == 1 && orig.front().has_depth);
    // 12 cm rightward camera motion shifts box left by 30 px. Without pose
    // compensation, the old and new boxes have no intersection.
    p.cam_pos_enu[0] = .12f;
    const auto moved = frame(2.20,279,d.data());
    assert(moved.size() == 1 && moved.front().has_depth);
    assert(moved.front().track_id == orig.front().track_id);
    assert(std::abs(moved.front().world_enu[0] - orig.front().world_enu[0]) < .01f);
    const auto no_depth = frame(2.25,279,nullptr,.44f);
    assert(no_depth.size() == 1 && !no_depth.front().has_depth);
    assert(no_depth.front().track_id == orig.front().track_id && center == 0);
    puts("Kare zamanlaması, kamera hareketi, kimlik koruma ve derinlik kaybı testleri geçti.");
}
