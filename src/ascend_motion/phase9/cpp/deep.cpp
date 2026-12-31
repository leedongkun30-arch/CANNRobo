#include <algorithm>
#include <cmath>
#include <vector>
struct Segment {float a[7], b[7], ca[2], cb[2];};
static bool resolved(const Segment& x,const float *l,float eps){
 for(int k=0;k<2;k++){
  double m=0;
  for(int j=0;j<7;j++)m+=std::abs(double(x.a[j])-x.b[j])*l[7*k+j];
  double low=std::max((x.ca[k]+double(x.cb[k])-m)*.5,std::max(x.ca[k],x.cb[k])-m);
  if(!(std::isfinite(low)&&low>eps+1e-6))return false;
 }
 return true;
}
extern "C" int refine(const float *q,int n,const float *w0,const float *w1,
 const float *l,float eps,float *mid,const float *cm,float *mins){
 if(n<2||n>128)return -1;
 int bad=0;
 mins[0]=mins[1]=INFINITY;
 for(int i=0;i<n-1;i++){
  const float* cl[5]={w0+i*2,w1+i*2,w0+2*(128+i),w1+2*(127+i),w0+2*(i+1)};
  for(auto c:cl)for(int k=0;k<2;k++){
   if(!std::isfinite(c[k])||c[k]<=eps)return -1;
   mins[k]=std::min(mins[k],c[k]);
  }
  float p[5][7];
  for(int j=0;j<7;j++){
   float a=q[7*i+j],b=q[7*i+7+j];
   if(!std::isfinite(a)||!std::isfinite(b))return -1;
   p[0][j]=a;p[1][j]=0.75f*a+0.25f*b;p[2][j]=0.5f*(a+b);p[3][j]=0.25f*a+0.75f*b;p[4][j]=b;
  }
  for(int h=0;h<4;h++){
   Segment s;
   std::copy_n(p[h],7,s.a);std::copy_n(p[h+1],7,s.b);
   std::copy_n(cl[h],2,s.ca);std::copy_n(cl[h+1],2,s.cb);
   if(resolved(s,l,eps))continue;
   if(bad>=256)return -1;
   float* m=mid+7*bad;
   if(!cm){for(int j=0;j<7;j++)m[j]=0.5f*(s.a[j]+s.b[j]);}
   else {
    Segment right=s;
    for(int k=0;k<2;k++){
     float cv=cm[2*bad+k];
     if(!std::isfinite(cv)||cv<=eps)return -1;
     mins[k]=std::min(mins[k],cv);s.cb[k]=right.ca[k]=cv;
    }
    std::copy_n(m,7,s.b);std::copy_n(m,7,right.a);
    if(!resolved(s,l,eps)||!resolved(right,l,eps))return -1;
   }
   bad++;
  }
 }
 return bad;
}
