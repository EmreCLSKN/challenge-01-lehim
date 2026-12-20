#include <cmath>
#include <cstdint>
#include <algorithm>
constexpr int COL=12,ROW=20,N=COL*ROW;
extern "C" int sample_bgr(const uint8_t* im,int w,int h,const double* b,float* out){
    if(!im||!b||!out||w<2||h<2)return 0;
    const double bw=b[2]-b[0],bh=b[3]-b[1];
    if(!std::isfinite(bw)||!std::isfinite(bh)||bw<5||bh<9)return 0;
    if(b[0]<0||b[1]<0||b[2]>w||b[3]>h)return 0;
    float m=0, q[3]={};
    for(int y=0;y<ROW;y++){
        auto yy=std::clamp(b[1]+bh*(.13+.74*(y+.5)/ROW),0.0,double(h-2));
        auto j=int(yy); double dy=yy-j;
        for(int x=0;x<COL;x++){
            auto xx=std::clamp(b[0]+bw*(.12+.76*(x+.5)/COL),0.0,double(w-2));
            auto i=int(xx); double dx=xx-i;
            float c[3];
            for(int k=0;k<3;k++){
                auto pos=3*(j*w+i)+k;
                c[k]=float(((1-dx)*im[pos]+dx*im[pos+3])*(1-dy)+((1-dx)*im[pos+3*w]+dx*im[pos+3*w+3])*dy);
                q[k]+=c[k];
            }
            auto v=.114f*c[0]+.587f*c[1]+.299f*c[2];
            out[y*COL+x]=v; m+=v;
        }
    }
    m/=N;
    float var=0;
    for(int i=0;i<N;i++){out[i]-=m;var+=out[i]*out[i];}
    if(var<7.0f*7.0f*N)return 0;
    float z=1/std::sqrt(var);
    for(int i=0;i<N;i++)out[i]*=z;
    out[N]=m;out[N+1]=(q[0]-q[1])/N;out[N+2]=(q[2]-q[1])/N;return 1;
}
extern "C" float template_sim(const float* left,const float* right) {
    float c=0;
    for(int i=0;i<N;i++)c+=left[i]*right[i];
    const float tone=std::abs(left[N]-right[N])/100.f;
    const float color=(std::abs(left[N+1]-right[N+1])+std::abs(left[N+2]-right[N+2]))/65.f;
    return c*.78f-std::min(tone,1.f)*.12f-std::min(color,1.f)*.10f;
}
