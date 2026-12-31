// Static scene geometry for early rejection and ranked IK selection.
// Transform convention is parent * origin * rotation. Input rows use runtime joint order.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <array>
#include <cmath>
#include <vector>

namespace py=pybind11;
using D=py::array_t<double,py::array::c_style | py::array::forcecast>;
using I=py::array_t<int,py::array::c_style | py::array::forcecast>;
using V=std::array<double,3>;
struct Frame {
    double r[3][3]={{1,0,0},{0,1,0},{0,0,1}};
    V t{};
    void rotate(int axis,double a) {
        int x=(axis+1)%3,y=(axis+2)%3;
        double c=std::cos(a),s=std::sin(a);
        for(auto& row:r){
            double u=row[x],v=row[y];
            row[x]=u*c+v*s; row[y]=v*c-u*s;
        }
    }
    V apply(const double* xyz) const {
        V p=t;
        for(int i=0;i<3;++i)
            for(int k=0;k<3;++k) p[i]+=r[i][k]*xyz[k];
        return p;
    }
};

py::array_t<int> select_rank(D states,I success,D frames,D spheres,I pairs,
                              D limits,D base,D box) {
    auto q=states.unchecked<3>(); auto ok=success.unchecked<2>();
    auto f=frames.unchecked<2>(); auto s=spheres.unchecked<2>(); auto p=pairs.unchecked<2>();
    auto l=limits.unchecked<2>(); auto b=base.unchecked<2>(); auto w=box.unchecked<2>();
    if(f.shape(1)!=15 || s.shape(1)!=5 || p.shape(1)!=2 || l.shape(0)!=2 ||
       l.shape(1)!=q.shape(2) || b.shape(0)!=6 || b.shape(1)!=2 || w.shape(0)!=2 ||
       w.shape(1)!=3 || q.shape(0)!=ok.shape(0) || q.shape(1)!=ok.shape(1))
        throw py::value_error("geometry layout");
    py::array_t<int> out(q.shape(0));
    std::vector<Frame> link(f.shape(0)+1);
    std::vector<V> center(s.shape(0));
    auto valid=[&](const double* x){
        for(int d=0;d<q.shape(2);++d)
            if(!(x[d]>=l(0,d) && x[d]<=l(1,d))) return false;
        link[0]=Frame{};
        for(int i=0;i<6;++i){
            int id=b(i,0);
            if(id>=q.shape(2)) throw py::value_error("base index");
            double v=id<0?b(i,1):x[id];
            if(i<3) link[0].t[i]=v; else link[0].rotate(i-3,v);
        }
        for(int j=0;j<f.shape(0);++j){
            int parent=f(j,0),id=f(j,1),axis=f(j,2);
            if(parent<0 || parent>j || id>=q.shape(2) || (id>=0 && (axis<0 || axis>2)))
                throw py::value_error("joint index");
            const auto& a=link[parent]; auto& c=link[j+1];
            c.t=a.apply(&f(j,3));
            for(int m=0;m<3;++m) for(int n=0;n<3;++n){
                c.r[m][n]=0;
                for(int k=0;k<3;++k) c.r[m][n]+=a.r[m][k]*f(j,6+3*k+n);
            }
            if(id>=0) c.rotate(axis,x[id]);
        }
        for(int i=0;i<s.shape(0);++i){
            center[i]=link.at(int(s(i,0))).apply(&s(i,1));
            double d2=0;
            for(int k=0;k<3;++k){
                double d=std::max(0.,std::abs(center[i][k]-w(0,k))-w(1,k)*.5);
                d2+=d*d;
            }
            if(d2<s(i,4)*s(i,4)) return false;
        }
        for(int z=0;z<p.shape(0);++z){
            int i=p(z,0),j=p(z,1);
            const auto &a=center.at(i), &c=center.at(j);
            double r=s(i,4)+s(j,4);
            double dx=a[0]-c[0],dy=a[1]-c[1],dz=a[2]-c[2];
            if(dx*dx+dy*dy+dz*dz<r*r) return false;
        }
        return true;
    };
    for(int i=0;i<q.shape(0);++i){
        out.mutable_at(i)=-1;
        for(int j=0;j<q.shape(1);++j)
            if(ok(i,j) && valid(&q(i,j,0))){out.mutable_at(i)=j;break;}
    }
    return out;
}

PYBIND11_MODULE(geometry_h2,m){m.def("select_rank",&select_rank);}
