#include "franka_geometry.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using V = std::array<double,3>;
using M = std::array<double,9>;
using Q = std::array<double,7>;
using C = std::array<double,2>;
constexpr double Inf = std::numeric_limits<double>::infinity();
constexpr double Tolerance = 1e-9;
constexpr M Eye = {1,0,0,0,1,0,0,0,1};
thread_local std::string error;

void require(bool ok, const char* why) {
    if (!ok) throw std::invalid_argument(why);
}
template<size_t N> std::array<double,N> load(const double* p) {
    std::array<double,N> a;
    std::copy_n(p,N,a.begin());
    for(double x:a) require(std::isfinite(x),"nonfinite input");
    return a;
}
V mv(const M& a,const V& b) {
    return {a[0]*b[0]+a[1]*b[1]+a[2]*b[2],a[3]*b[0]+a[4]*b[1]+a[5]*b[2],a[6]*b[0]+a[7]*b[1]+a[8]*b[2]};
}
V add(const V& a,const V& b) { return {a[0]+b[0],a[1]+b[1],a[2]+b[2]}; }
M multiply(const M& a,const M& b) {
    M r;
    for(int i=0;i<3;++i) for(int j=0;j<3;++j)
        r[3*i+j]=a[3*i]*b[j]+a[3*i+1]*b[3+j]+a[3*i+2]*b[6+j];
    return r;
}
struct Joint { int parent,child,q; V offset,axis; M rotation,skew,square; };
struct Sphere { int link; V p; double radius; };
struct Box { V p; M r; V half; };
struct Geometry {
    int links;
    double finger;
    std::vector<Joint> joints;
    std::vector<Sphere> spheres;
    std::vector<Box> boxes;
    std::map<double,std::vector<std::pair<int,int>>> pair_groups;
    std::array<double,14> motion;
};
struct Transform { V p{}; M r{}; };
struct Scratch {
    std::vector<Transform> pose;
    std::vector<V> centers;
    explicit Scratch(const Geometry& g):pose(g.links),centers(g.spheres.size()) {pose.at(0).r=Eye;}
};
void kinematics(const Geometry& g,const double* q,Scratch& s) {
    for(const Joint& j:g.joints) {
        const auto& parent=s.pose[j.parent];
        auto& child=s.pose[j.child];
        child.r=multiply(parent.r,j.rotation);
        child.p=add(parent.p,mv(parent.r,j.offset));
        if(j.q>=0) {
            const double sn=std::sin(q[j.q]),cm=1-std::cos(q[j.q]);
            M rot;
            for(int i=0;i<9;++i) rot[i]=Eye[i]+sn*j.skew[i]+cm*j.square[i];
            child.r=multiply(child.r,rot);
        } else if(j.q==-2) {
            V shift=mv(child.r,j.axis);
            for(int i=0;i<3;++i) child.p[i]+=shift[i]*g.finger;
        }
    }
    for(size_t i=0;i<g.spheres.size();++i) {
        const auto& sphere=g.spheres[i];
        const auto& frame=s.pose[sphere.link];
        s.centers[i]=add(mv(frame.r,sphere.p),frame.p);
    }
}
C clear_one(const Geometry& g,const double* q,Scratch& s) {
    kinematics(g,q,s);
    double world=Inf,self=Inf;
    for(size_t i=0;i<g.spheres.size();++i) {
        const auto& a=s.centers[i];
        const double radius=g.spheres[i].radius;
        for(const auto& b:g.boxes) {
            const double dx=a[0]-b.p[0],dy=a[1]-b.p[1],dz=a[2]-b.p[2];
            const double x=std::abs(dx*b.r[0]+dy*b.r[3]+dz*b.r[6])-b.half[0];
            const double y=std::abs(dx*b.r[1]+dy*b.r[4]+dz*b.r[7])-b.half[1];
            const double z=std::abs(dx*b.r[2]+dy*b.r[5]+dz*b.r[8])-b.half[2];
            const double side=std::max({x,y,z});
            if(side-radius>=world) continue;
            const double xx=std::max(x,0.),yy=std::max(y,0.),zz=std::max(z,0.);
            const double distance=std::sqrt(xx*xx+yy*yy+zz*zz)+std::min(side,0.)-radius;
            world=std::min(world,distance);
        }
    }
    for(const auto& group:g.pair_groups) {
        double square=Inf;
        for(const auto& idx:group.second) {
            const auto& a=s.centers[idx.first];
            const auto& b=s.centers[idx.second];
            const double x=a[0]-b[0],y=a[1]-b[1],z=a[2]-b[2];
            square=std::min(square,x*x+y*y+z*z);
        }
        self=std::min(self,std::sqrt(square)-group.first);
    }
    return {world,self};
}
C min2(const C& a,const C& b) {return {std::min(a[0],b[0]),std::min(a[1],b[1])};}
struct Point { Q q; C c; };
struct Edge { int l,r; };
}

extern "C" const char* fc_last_error(){return error.c_str();}
extern "C" void fc_free(void* handle){delete static_cast<Geometry*>(handle);}
extern "C" void* fc_create(int32_t nl,int32_t nj,const int32_t* ji,const double* jd,double finger,
                           int32_t ns,const int32_t* si,const double* sd,int32_t np,const int32_t* pi,
                           const double* pd,int32_t nb,const double* bd,const double* motion) {
    try {
        require(nl>0 && nj>=0 && ns>0 && np>0 && nb>=0 && std::isfinite(finger) && finger>=0,"invalid dimensions");
        require((!nj||(ji&&jd)) && si && sd && pi && pd && (!nb||bd) && motion,"missing geometry array");
        auto g=std::make_unique<Geometry>();g->links=nl;g->finger=finger;
        g->motion=load<14>(motion);
        for(double m:g->motion) require(m>=0,"negative motion coefficient");
        std::vector<bool> seen(nl,false);seen[0]=true;
        for(int i=0;i<nj;++i) {
            const auto* t=ji+3*i;const auto* d=jd+15*i;
            require(t[0]>=0 && t[0]<nl && t[1]>0 && t[1]<nl && seen[t[0]] && !seen[t[1]] && t[2]>=-2 && t[2]<7,"invalid joint topology");
            Joint j{t[0],t[1],t[2],load<3>(d),load<3>(d+12),load<9>(d+3),{},{}};
            const auto& a=j.axis;
            j.skew={0,-a[2],a[1],a[2],0,-a[0],-a[1],a[0],0};j.square=multiply(j.skew,j.skew);
            g->joints.push_back(j);seen[t[1]]=true;
        }
        for(int i=0;i<ns;++i) {
            require(si[i]>=0 && si[i]<nl && seen[si[i]] && std::isfinite(sd[4*i+3]) && sd[4*i+3]>=0,"invalid sphere");
            g->spheres.push_back({si[i],load<3>(sd+4*i),sd[4*i+3]});
        }
        for(int i=0;i<np;++i) {
            const int a=pi[2*i],b=pi[2*i+1];
            require(a>=0 && a<ns && b>=0 && b<ns && a!=b && std::isfinite(pd[i]),"invalid sphere pair");
            g->pair_groups[pd[i]].emplace_back(a,b);
        }
        for(int i=0;i<nb;++i) {
            auto* b=bd+15*i;Box v{load<3>(b),load<9>(b+3),load<3>(b+12)};
            for(double h:v.half) require(h>=0,"negative box half-extent");
            g->boxes.push_back(v);
        }
        return g.release();
    } catch(const std::exception& e){error=e.what();return nullptr;}
}
extern "C" int fc_clear(const void* handle,int32_t n,const double* q,double* out) {
    try {
        require(handle && n>=0 && (!n || (q && out)),"invalid geometry batch");
        const auto& g=*static_cast<const Geometry*>(handle);Scratch s(g);
        for(int i=0;i<n;++i) {
            const auto point=load<7>(q+size_t(i)*7);
            auto c=clear_one(g,point.data(),s);
            out[2*i]=c[0];out[2*i+1]=c[1];
        }
        return 0;
    } catch(const std::exception& e){error=e.what();return -1;}
}
extern "C" int fc_direct(const void* handle,int32_t n,const double* q,int32_t nseg,const int32_t* seg,
                         int32_t mode,int32_t* counts,double* dist) {
    try {
        require(handle && n>0 && q && counts && dist && nseg>=-1 && (nseg<=0||seg) && (mode==0||mode==1),"invalid command");
        const auto& g=*static_cast<const Geometry*>(handle);Scratch scratch(g);
        const int k=nseg<0?n-1:nseg;
        std::vector<Edge> edges;edges.reserve(k);
        std::vector<Point> points;points.reserve(std::min(n,16384));
        std::vector<int> indexes(n,-1);
        C minimum{Inf,Inf},bound{Inf,Inf};
        auto add_point=[&](const Q& joint) {
            C value=clear_one(g,joint.data(),scratch);
            minimum=min2(minimum,value);points.push_back({joint,value});
            return int(points.size()-1);
        };
        auto endpoint=[&](int i) {
            int& index=indexes[i];
            if(index<0) index=add_point(load<7>(q+size_t(i)*7));
            return index;
        };
        int last=-1;
        for(int j=0;j<k;++j) {
            int i=nseg<0?j:seg[j];
            require(i>=0 && i<n-1 && i>last,"segment indices must be unique and sorted");
            last=i;edges.push_back({endpoint(i),endpoint(i+1)});
        }
        if(nseg<0 && n==1) {endpoint(0);bound=minimum;}
        int pending=k,levels=0;
        std::vector<Edge> bad,next;
        for(int depth=0;pending>0 && depth<=16;++depth) {
            if(minimum[0]<=0 || minimum[1]<=0) break;
            ++levels;bad.clear();
            for(auto edge:edges) {
                const auto& a=points[edge.l];const auto& b=points[edge.r];
                C motion{0,0},lower;
                for(int j=0;j<7;++j) {
                    double dq=std::abs(a.q[j]-b.q[j]);
                    for(int c=0;c<2;++c) motion[c]+=dq*g.motion[2*j+c];
                }
                for(int c=0;c<2;++c) {
                    const double ca=a.c[c],cb=b.c[c],m=motion[c];
                    lower[c]=std::min(ca,cb)-.5*m;
                    if(mode==1 && std::isfinite(ca) && std::isfinite(cb)) {
                        const double intersection=.5*(ca+cb-m);
                        lower[c]=std::nextafter(std::max(intersection,std::max(ca,cb)-m),-Inf);
                    }
                }
                if(lower[0]>Tolerance && lower[1]>Tolerance) bound=min2(bound,lower);
                else bad.push_back(edge);
            }
            pending=int(bad.size());
            if(!pending || depth==16 || points.size()+bad.size()>16384) break;
            next.resize(2*bad.size());
            for(size_t j=0;j<bad.size();++j) {
                auto e=bad[j];Q midpoint;
                for(int h=0;h<7;++h) midpoint[h]=.5*(points[e.l].q[h]+points[e.r].q[h]);
                int mid=add_point(midpoint);
                next[j]={e.l,mid};next[j+bad.size()]={mid,e.r};
            }
            edges.swap(next);
        }
        counts[0]=pending==0 && minimum[0]>0 && minimum[1]>0 && bound[0]>Tolerance && bound[1]>Tolerance;
        counts[1]=int(points.size());counts[2]=levels;counts[3]=pending;
        dist[0]=minimum[0];dist[1]=minimum[1];dist[2]=bound[0];dist[3]=bound[1];
        return 0;
    } catch(const std::exception& e){error=e.what();return -1;}
}
