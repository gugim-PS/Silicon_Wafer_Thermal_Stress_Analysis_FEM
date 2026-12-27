// Silicon wafer thermal stress FEM solver
// Steady-state thermal and plane-stress FEM of a silicon wafer in a 163 C bath.
// Original Python mesh and CST discretization; SI units for assembly.
// Armadillo / SuperLU sparse direct solves; VTK legacy ASCII output (no VTK library).
#define ARMA_DONT_USE_SUPERLU
#include <armadillo>
#include <slu_ddefs.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs=std::filesystem;
using arma::uword;
using Tri=std::array<uword,3>;
constexpr double thickness=0.001, k=130., E=130e9, nu=0.28;
constexpr double bath=163., air=25., Tref=25., waterline=-0.060;
struct Entry {uword i,j; double v;};
struct Element {Tri ids; double area; arma::mat::fixed<3,6> B; double yc;};
std::ifstream input(const fs::path& p) {std::ifstream f(p); if(!f) throw std::runtime_error("Cannot open "+p.string()); return f;}
std::ofstream output(const fs::path& p) {std::ofstream f(p); if(!f) throw std::runtime_error("Cannot write "+p.string()); f<<std::setprecision(16); return f;}
arma::sp_mat sparse(const std::vector<Entry>& e,uword n) {
    arma::umat ij(2,e.size()); arma::vec v(e.size());
    for(uword p=0;p<e.size();++p){ij(0,p)=e[p].i;ij(1,p)=e[p].j;v(p)=e[p].v;}
    return arma::sp_mat(true,ij,v,n,n,true,true);
}
arma::vec solve(const arma::sp_mat& K,const arma::vec& f) {
    const int n=static_cast<int>(K.n_rows), nz=static_cast<int>(K.n_nonzero);
    std::vector<int> rows(nz), cols(n+1), pc(n), pr(n);
    std::vector<double> values(nz);
    int pos=0;
    for(int j=0;j<n;++j){cols[j]=pos;for(auto it=K.begin_col(j);it!=K.end_col(j);++it){rows[pos]=static_cast<int>(it.row());values[pos++]=*it;}} cols[n]=pos;
    arma::vec x=f;
    SuperMatrix A{},B{},L{},U{}; superlu_options_t opts; SuperLUStat_t stat; int info=0;
    dCreate_CompCol_Matrix(&A,n,n,nz,values.data(),rows.data(),cols.data(),SLU_NC,SLU_D,SLU_GE);
    dCreate_Dense_Matrix(&B,n,1,x.memptr(),n,SLU_DN,SLU_D,SLU_GE);
    set_default_options(&opts); StatInit(&stat);
    dgssv(&opts,&A,pc.data(),pr.data(),&L,&U,&B,&stat,&info);
    StatFree(&stat); Destroy_SuperMatrix_Store(&A); Destroy_SuperMatrix_Store(&B);
    if(L.Store) Destroy_SuperNode_Matrix(&L); if(U.Store) Destroy_CompCol_Matrix(&U);
    if(info!=0 || !x.is_finite()) throw std::runtime_error("SuperLU solve failed (info="+std::to_string(info)+")");
    return x;
}
double eth(double C) {
    const double T=C+273.15,T0=Tref+273.15,a=.00588;
    return 1e-6*(3.725*((T-T0)+(std::exp(-a*(T-124))-std::exp(-a*(T0-124)))/a)+.0005548/2*(T*T-T0*T0));
}
void scalar(std::ostream& f,const std::string& name,const arma::vec& v) {
    f<<"SCALARS "<<name<<" double 1\nLOOKUP_TABLE default\n"; for(double x:v) f<<x<<'\n';
}
int main(int argc,char** argv) try {
    fs::path mesh="mesh",out="results"; double ha=264.57,hair=5.56;
    for(int i=1;i<argc;++i){std::string a=argv[i];if(a=="--help"){std::cout<<"Usage: wafer_thermal_fem [--mesh-dir mesh] [--out results] [--h-acid 264.57] [--h-air 5.56]\n";return 0;} if(i+1>=argc) throw std::runtime_error("Missing value for "+a); std::string v=argv[++i];if(a=="--mesh-dir")mesh=v;else if(a=="--out")out=v;else if(a=="--h-acid")ha=std::stod(v);else if(a=="--h-air")hair=std::stod(v);else throw std::runtime_error("Unknown option "+a);}
    if(!(ha>0 && hair>0 && std::isfinite(ha) && std::isfinite(hair))) throw std::runtime_error("Convection coefficients must be finite and positive");
    fs::create_directories(out);
    std::vector<std::array<double,2>> xy; std::vector<Tri> tris; std::string line;
    auto nf=input(mesh/"nodes.csv"); std::getline(nf,line);
    while(std::getline(nf,line)){if(line.empty())continue;std::replace(line.begin(),line.end(),',',' ');std::istringstream s(line); double x,y;if(!(s>>x>>y)||!std::isfinite(x)||!std::isfinite(y))throw std::runtime_error("Invalid node");xy.push_back({x*1e-3,y*1e-3});}
    auto tf=input(mesh/"triangles.csv"); std::getline(tf,line);
    while(std::getline(tf,line)){if(line.empty())continue;std::replace(line.begin(),line.end(),',',' ');std::istringstream s(line);Tri t;if(!(s>>t[0]>>t[1]>>t[2]))throw std::runtime_error("Invalid triangle");for(auto j:t)if(j>=xy.size())throw std::runtime_error("Triangle index out of range");tris.push_back(t);}
    const uword n=xy.size(), m=tris.size(); if(!n||!m)throw std::runtime_error("Empty mesh");
    auto nearest=[&](double x,double y){uword id=0;double best=std::numeric_limits<double>::infinity();for(uword i=0;i<n;++i){double d=std::hypot(xy[i][0]-x,xy[i][1]-y);if(d<best){best=d;id=i;}}return id;};
    const uword i0=nearest(0.,-.150),i1=nearest(-.120,-.090);
    // Minimal rigid-body restraints, exactly as in the Python model.
    std::vector<long> free_id(2*n,-1);uword nd=0;
    for(uword i=0;i<2*n;++i)if(i!=2*i0 && i!=2*i0+1 && i!=2*i1+1)free_id[i]=nd++;
    arma::mat::fixed<3,3> D;D.zeros();D(0,0)=D(1,1)=1.;D(0,1)=D(1,0)=nu;D(2,2)=(1-nu)/2;D*=E/(1-nu*nu);
    arma::vec::fixed<3> unit;unit(0)=unit(1)=1.;unit(2)=0.;
    std::vector<Entry> kt,km; kt.reserve(m*12);km.reserve(m*36);
    arma::vec ft(n,arma::fill::zeros),weights(n,arma::fill::zeros);
    std::vector<Element> els;els.reserve(m); std::map<std::pair<uword,uword>,int> edges;
    for(auto& t:tris){
        auto a=xy[t[0]],b=xy[t[1]],c=xy[t[2]];
        double det=(b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1]);
        if(det<0){std::swap(t[1],t[2]);std::swap(b,c);det=-det;}if(!(det>0))throw std::runtime_error("Degenerate triangle");
        Element el;el.ids=t;el.area=det/2;el.yc=(a[1]+b[1]+c[1])/3;el.B.zeros();
        double gx[3]={(b[1]-c[1])/det,(c[1]-a[1])/det,(a[1]-b[1])/det};
        double gy[3]={(c[0]-b[0])/det,(a[0]-c[0])/det,(b[0]-a[0])/det};
        // Original face convection: centroid classification and lumped nodal integration.
        bool wet=el.yc<waterline;double h=wet?ha:hair,amb=wet?bath:air;
        for(int j=0;j<3;++j){
            el.B(0,2*j)=gx[j];el.B(1,2*j+1)=gy[j];el.B(2,2*j)=gy[j];el.B(2,2*j+1)=gx[j];
            weights(t[j])+=el.area;double lump=2*h*el.area/3;kt.push_back({t[j],t[j],lump});ft(t[j])+=lump*amb;
            for(int l=0;l<3;++l)kt.push_back({t[j],t[l],k*thickness*el.area*(gx[j]*gx[l]+gy[j]*gy[l])});
            auto p=std::minmax(t[j],t[(j+1)%3]);++edges[{p.first,p.second}];
        }
        arma::mat::fixed<6,6> ke=thickness*el.area*el.B.t()*D*el.B;
        for(int j=0;j<6;++j){long r=free_id[2*t[j/2]+j%2];if(r<0)continue;for(int l=0;l<6;++l){long col=free_id[2*t[l/2]+l%2];if(col>=0)km.push_back({uword(r),uword(col),ke(j,l)});}}
        els.push_back(el);
    }
    // Consistent rim convection: split edges at the liquid level; 2-point Gauss integration.
    double La=0,Lg=0;
    for(auto& item:edges){if(item.second!=1)continue;uword i=item.first.first,j=item.first.second;auto a=xy[i],b=xy[j];double L=std::hypot(b[0]-a[0],b[1]-a[1]);std::vector<double> split{0.,1.};if((a[1]-waterline)*(b[1]-waterline)<0)split.insert(split.begin()+1,(waterline-a[1])/(b[1]-a[1]));uword ids[2]={i,j};
        for(size_t s=1;s<split.size();++s){double sa=split[s-1],sb=split[s],mid=(sa+sb)/2,Lseg=L*(sb-sa);bool wet=a[1]+mid*(b[1]-a[1])<waterline;double h=wet?ha:hair,amb=wet?bath:air;if(wet)La+=Lseg;else Lg+=Lseg;
            for(double g:{-1/std::sqrt(3.),1/std::sqrt(3.)}){double q=mid+(sb-sa)*g/2,N[2]={1-q,q},fac=h*thickness*Lseg/2;for(int r=0;r<2;++r){ft(ids[r])+=fac*amb*N[r];for(int c=0;c<2;++c)kt.push_back({ids[r],ids[c],fac*N[r]*N[c]});}}
        }
    }
    arma::sp_mat Kt=sparse(kt,n),Km=sparse(km,nd);
    arma::vec T=solve(Kt,ft),fm(nd,arma::fill::zeros),thermal(m);
    for(uword e=0;e<m;++e){auto& el=els[e];auto t=el.ids;thermal(e)=eth((T(t[0])+T(t[1])+T(t[2]))/3);arma::vec::fixed<6> f=thickness*el.area*el.B.t()*D*unit*thermal(e);for(int j=0;j<6;++j){long r=free_id[2*t[j/2]+j%2];if(r>=0)fm(r)+=f(j);}}
    arma::vec uf=solve(Km,fm),u(2*n,arma::fill::zeros);for(uword i=0;i<2*n;++i)if(free_id[i]>=0)u(i)=uf(free_id[i]);
    // Fields: sigma_x, sigma_y, tau_xy, sigma1, sigma2, von Mises (MPa).
    arma::mat cell(m,6,arma::fill::zeros),point(n,6,arma::fill::zeros);arma::vec tc(m),disp(n),area(m);
    for(uword e=0;e<m;++e){auto& el=els[e];auto t=el.ids;arma::vec::fixed<6> ue;for(int j=0;j<6;++j)ue(j)=u(2*t[j/2]+j%2);arma::vec::fixed<3> s=D*(el.B*ue-unit*thermal(e))*1e-6;double x=s(0),y=s(1),z=s(2),avg=(x+y)/2,r=std::hypot((x-y)/2,z);cell.row(e)=arma::rowvec({x,y,z,avg+r,avg-r,std::sqrt(x*x-x*y+y*y+3*z*z)});for(uword j:t)point.row(j)+=el.area*cell.row(e);tc(e)=(T(t[0])+T(t[1])+T(t[2]))/3;area(e)=el.area;}
    for(uword j=0;j<n;++j){if(!(weights(j)>0))throw std::runtime_error("Unconnected node");point.row(j)/=weights(j);disp(j)=1000*std::hypot(u(2*j),u(2*j+1));}
    std::array<std::string,6> names={"sigma_x_MPa","sigma_y_MPa","tau_xy_MPa","sigma1_MPa","sigma2_MPa","von_Mises_MPa"};
    auto vtk=output(out/"wafer_163C.vtk");vtk<<"# vtk DataFile Version 3.0\nSilicon wafer 163 C: coordinates mm; stresses MPa\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS "<<n<<" double\n";for(auto p:xy)vtk<<p[0]*1000<<' '<<p[1]*1000<<" 0\n";
    vtk<<"CELLS "<<m<<' '<<4*m<<'\n';for(auto t:tris)vtk<<"3 "<<t[0]<<' '<<t[1]<<' '<<t[2]<<'\n';vtk<<"CELL_TYPES "<<m<<'\n';for(uword e=0;e<m;++e)vtk<<"5\n";
    vtk<<"POINT_DATA "<<n<<'\n';scalar(vtk,"Temperature_C",T);vtk<<"VECTORS Displacement_mm double\n";for(uword i=0;i<n;++i)vtk<<u(2*i)*1000<<' '<<u(2*i+1)*1000<<" 0\n";scalar(vtk,"Displacement_magnitude_mm",disp);for(int j=0;j<6;++j)scalar(vtk,names[j]+"_recovered",point.col(j));
    vtk<<"CELL_DATA "<<m<<'\n';scalar(vtk,"Temperature_C_cell_mean",tc);scalar(vtk,"Thermal_strain",thermal);for(int j=0;j<6;++j)scalar(vtk,names[j],cell.col(j));
    vtk<<"TENSORS Stress_tensor_MPa double\n";for(uword e=0;e<m;++e)vtk<<cell(e,0)<<' '<<cell(e,2)<<" 0\n"<<cell(e,2)<<' '<<cell(e,1)<<" 0\n0 0 0\n\n";vtk.close();
    auto pn=output(out/"nodal_fields.csv");pn<<"x_mm,y_mm,T_C,sigma_y_recovered_MPa,sigma1_recovered_MPa,sigma2_recovered_MPa,ux_mm,uy_mm\n";for(uword i=0;i<n;++i)pn<<xy[i][0]*1000<<','<<xy[i][1]*1000<<','<<T(i)<<','<<point(i,1)<<','<<point(i,3)<<','<<point(i,4)<<','<<u(2*i)*1000<<','<<u(2*i+1)*1000<<'\n';
    auto pe=output(out/"element_stress.csv");pe<<"x_mm,y_mm,sigma_x_MPa,sigma_y_MPa,tau_xy_MPa,sigma1_MPa,sigma2_MPa\n";for(uword e=0;e<m;++e){auto t=els[e].ids;pe<<(xy[t[0]][0]+xy[t[1]][0]+xy[t[2]][0])*1000/3<<','<<els[e].yc*1000;for(int j=0;j<5;++j)pe<<','<<cell(e,j);pe<<'\n';}
    // Exact waterline intersections for the recovered piecewise-linear fields.
    struct Sample{double x;uword i,j;double f;};std::vector<Sample> linepts;
    for(auto& item:edges){uword i=item.first.first,j=item.first.second;double a=xy[i][1],b=xy[j][1];if(std::abs(a-waterline)<1e-14)linepts.push_back({xy[i][0]*1000,i,i,0});if(std::abs(b-waterline)<1e-14)linepts.push_back({xy[j][0]*1000,j,j,0});if((a-waterline)*(b-waterline)<0){double f=(waterline-a)/(b-a);linepts.push_back({1000*(xy[i][0]+f*(xy[j][0]-xy[i][0])),i,j,f});}}
    std::sort(linepts.begin(),linepts.end(),[](auto a,auto b){return a.x<b.x;});auto pw=output(out/"waterline_profile.csv");pw<<"x_mm,T_C,sigma_y_MPa,sigma1_MPa,sigma2_MPa\n";double wlmax=-1e100,last=-1e100;for(auto p:linepts){if(std::abs(p.x-last)<1e-10)continue;last=p.x;auto interp=[&](const arma::vec& v){return (1-p.f)*v(p.i)+p.f*v(p.j);};double s=interp(point.col(3));wlmax=std::max(wlmax,s);pw<<p.x<<','<<interp(T)<<','<<interp(point.col(1))<<','<<s<<','<<interp(point.col(4))<<'\n';}
    std::ostringstream ss;ss<<std::setprecision(12)<<"Bath temperature (C): "<<bath<<"\nAir temperature (C): "<<air<<"\nh_acid (W/m2/K): "<<ha<<"\nh_air (W/m2/K): "<<hair<<"\nNodes: "<<n<<"\nElements: "<<m<<"\nTemperature min/max (C): "<<T.min()<<", "<<T.max()<<"\nRaw element sigma1 max (MPa): "<<cell.col(3).max()<<"\nRecovered nodal sigma1 max (MPa): "<<point.col(3).max()<<"\nRecovered waterline sigma1 max (MPa): "<<wlmax<<"\nMax in-plane displacement (mm): "<<disp.max()<<"\nRim lengths acid/air (m): "<<La<<", "<<Lg<<"\nThermal residual infinity norm (W): "<<arma::norm(Kt*T-ft,"inf")<<"\nMechanical free-DOF residual infinity norm (N): "<<arma::norm(Km*uf-fm,"inf")<<'\n';auto summary=output(out/"summary.txt");summary<<ss.str();std::cout<<ss.str()<<"VTK: "<<(out/"wafer_163C.vtk")<<'\n';return 0;
} catch(const std::exception& e){std::cerr<<"Error: "<<e.what()<<'\n';return 1;}
