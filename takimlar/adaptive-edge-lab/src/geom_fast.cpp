#include <algorithm>
#include <cmath>
#include <cstdint>
using I = std::int64_t;
struct Box{
  double x,y,r,b,w,h,cx,cy,diag;
  explicit Box(const double* a):x(a[0]),y(a[1]),r(a[2]),b(a[3]),w(r-x),h(b-y),cx((x+r)*.5),cy((y+b)*.5),diag(std::sqrt(w*w+h*h)){}
};
static double shift(const Box& x,const Box& y){double dx=x.cx-y.cx,dy=x.cy-y.cy;return std::sqrt(dx*dx+dy*dy)/std::max(std::min(x.diag,y.diag),1.);}
static double scale(const Box& a,const Box& b,double floor){
 return std::max(std::abs(std::log(std::max(a.w,floor)/std::max(b.w,floor))),std::abs(std::log(std::max(a.h,floor)/std::max(b.h,floor))));
}
static double ov(const Box& a,const Box& b){
 double s=std::max(0.,std::min(a.r,b.r)-std::max(a.x,b.x))*std::max(0.,std::min(a.b,b.b)-std::max(a.y,b.y));
 return s/std::max(a.w*a.h+b.w*b.h-s,1e-9);
}
constexpr double eps=1e-11;
static bool eligible(const Box& q,const Box& a,bool maxdiag,bool& near){
 if(q.r>a.x && q.b>a.y && q.x<a.r && q.y<a.b) return true;
 double radius=.30*std::max(maxdiag?std::max(q.diag,a.diag):std::min(q.diag,a.diag),1.)+1e-8;
 double dist=std::max(std::abs(q.cx-a.cx),std::abs(q.cy-a.cy));
 if(std::abs(dist-radius)<eps) near=true;
 return dist<=radius;
}
extern "C" I g_short(I n,I m,const double* tracks,const I* classes,const I* dc,const double* boxes,
 const double* centresys_unused,double *scores,I* ij,I* counters) {
 (void)centresys_unused; I k=0; counters[0]=0;counters[1]=0;
 for(I i=0;i<n;++i){
  Box a(tracks+i*8),p(tracks+i*8+4);
  for(I j=0;j<m;++j){
   if(classes[i]!=dc[j])continue;
   Box q(boxes+j*4);
   bool near=false;
   if(!eligible(q,a,true,near) && !eligible(q,p,false,near)){
    if(near)return -1;
    ++counters[0];continue;
   }
   if(near)return -1;
   double s=scale(a,q,1e-6);
   if(std::abs(s-.8)<eps)return -1;
   if(s>.8){
    double o=ov(a,q);
    double x=a.cx-q.cx,y=a.cy-q.cy;
    double dis=std::sqrt(x*x+y*y)/std::max({a.diag,q.diag,1.});
    if(std::abs(o-.2)<eps || std::abs(dis-.3)<eps)return -1;
    if(o>=.2 || dis<=.30)++counters[1];
    continue;
   }
   double o=std::max(ov(a,q),ov(p,q)),v=std::min(shift(a,q),shift(p,q));
   if(std::abs(o-.2)<eps || std::abs(v-.3)<eps)return -1;
   if(o>=.20 || v<=.30){
    scores[k]=-(o+.30*(1-std::min(1.,v))-.12*s);
    ij[2*k]=i;ij[2*k+1]=j;++k;
   }
  }
 }
 return k;
}
// Only removes candidates provably too far or badly scaled. Boundary cases
// are evaluated with the original NumPy operations, as are survivors' scores.
extern "C" void g_recover(const double* old,const double* pred,double denom,double limit,double sx,double sy,
 const double* all,const I* pos,I m,std::uint8_t* mode){
 const Box a(old);
 for(I q=0;q<m;++q){
  Box b(all+4*pos[q]);const double dx=sx-b.cx,dy=sy-b.cy;
  const double inf=std::max(std::abs(dx),std::abs(dy)), bound=limit*denom+1e-8;
  if(inf>bound+eps){mode[q]=2;continue;}
  if(std::abs(inf-bound)<=eps){mode[q]=0;continue;}
  const double norm=std::sqrt(dx*dx+dy*dy)/denom;
  mode[q]=(norm>limit+eps || scale(a,b,1.)>.45+eps)?1:0;
 }
 (void)pred;
}
