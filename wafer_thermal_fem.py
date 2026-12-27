#!/usr/bin/env python3
"""Steady-state thermal and plane-stress FEM of a partially immersed silicon wafer.
Original Case B mesh, face convection, rim Robin integration and CST assembly.
SI units internally; outputs in mm, MPa and degrees Celsius.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree, Delaunay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation

def setup_mesh(radius, spacing, side_dx):
    # Domain point grid + circular boundary nodes + special support/load nodes.
    vals = np.arange(-radius + spacing / 2, radius, spacing)
    xy = np.array([(x,y) for x in vals for y in vals if x*x + y*y < (radius-0.30*spacing)**2], float)
    yside = -np.sqrt(radius*radius - side_dx*side_dx)
    support = np.array([[-side_dx,yside],[side_dx,yside],[0.,-radius]])
    force_center = np.array([0.,radius])
    n_bound = max(90, round(2*np.pi*radius / spacing))
    angles = np.linspace(0, 2*np.pi, n_bound, endpoint=False)
    special = np.arctan2(np.vstack([support, force_center])[:,1],
                         np.vstack([support, force_center])[:,0]) % (2*np.pi)
    angles = np.unique(np.round(np.r_[angles, special], decimals=12))
    bdry = np.column_stack([radius*np.cos(angles),radius*np.sin(angles)])
    xy = np.unique(np.round(np.vstack([xy,bdry,support,force_center]), 9), axis=0)
    tri = Delaunay(xy).simplices.copy()
    # Enforce counter-clockwise triangles.
    va=xy[tri[:,1]] - xy[tri[:,0]]
    vb=xy[tri[:,2]] - xy[tri[:,0]]
    neg = va[:,0]*vb[:,1] - va[:,1]*vb[:,0] < 0
    tri[neg,1],tri[neg,2] = tri[neg,2].copy(),tri[neg,1].copy()
    return xy, tri, support, force_center


parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--h-acid', type=float, default=None)
parser.add_argument('--h-air', type=float, default=None)
parser.add_argument('--mesh', type=float, default=4.0)
parser.add_argument('--out', type=Path, default=None)
args=parser.parse_args()
TEMP_ACID,H_ACID,H_AIR=163.,264.57,5.56
H_ACID=H_ACID if args.h_acid is None else args.h_acid
H_AIR=H_AIR if args.h_air is None else args.h_air
OUT=args.out or Path(__file__).resolve().parent/'results'/f'{TEMP_ACID:g}C'
OUT.mkdir(parents=True,exist_ok=True)
RADIUS_M=0.15; T_M=0.001; WATERLINE_Y_MM=-60.
TEMP_AIR=25.; TEMP_INIT=25.
RHO=2330.; CP=700.; K=130.
CTE='okada'
E=130e9; NU=0.28; ALPHA=2.6e-6; MESH_MM=args.mesh
if min(H_ACID,H_AIR,MESH_MM)<=0: parser.error('Coefficients and mesh size must be positive')

# mesh, gradients
xy_mm,tri, support,load_center=setup_mesh(150.,MESH_MM,120.)
xy=xy_mm*1e-3
m=len(tri); n=len(xy)
coords=xy[tri]
x0,y0=coords[:,0,0], coords[:,0,1]
x1,y1=coords[:,1,0], coords[:,1,1]
x2,y2=coords[:,2,0], coords[:,2,1]
det=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0)
assert np.all(det>0), det.min()
A=0.5*det
# gradients shape (m,3,2)
grad=np.stack([np.stack([y1-y2,x2-x1],axis=1),np.stack([y2-y0,x0-x2],axis=1),np.stack([y0-y1,x1-x0],axis=1)],axis=1)/det[:,None,None]
cent=coords.mean(axis=1)
acid=cent[:,1] < WATERLINE_Y_MM*1e-3
# heat capacity lumped node integration
mass_node=np.bincount(tri.ravel(),weights=np.repeat((RHO*CP*T_M*A/3),3),minlength=n)
# conduction stiffness: k t A gradNi dot gradNj
k_local=K*T_M*A[:,None,None]*np.einsum('mik,mjk->mij',grad,grad)
I=np.repeat(tri,3,axis=1).ravel()
J=np.tile(tri,(1,3)).ravel()
Kcond=coo_matrix((k_local.ravel(),(I,J)),shape=(n,n)).tocsc()
# 2 exposed faces: lumped convection over triangles; independent heat transfer h in each region
h_local=np.where(acid,H_ACID,H_AIR)
conv_node=np.bincount(tri.ravel(),weights=np.repeat((2*h_local*A/3),3),minlength=n)
source_node=np.bincount(tri.ravel(),weights=np.repeat((2*h_local*A*np.where(acid,TEMP_ACID,TEMP_AIR)/3),3),minlength=n)

# mech plane stress linear triangles
coef=E/(1-NU*NU)
D=coef*np.array([[1,NU,0],[NU,1,0],[0,0,(1-NU)/2]])
B=np.zeros((m,3,6))
for j in range(3):
    bx=grad[:,j,0];by=grad[:,j,1]
    B[:,0,2*j]=bx
    B[:,1,2*j+1]=by
    B[:,2,2*j]=by
    B[:,2,2*j+1]=bx
bt_d=np.einsum('mki,kl->mil',B,D)
ke=T_M*A[:,None,None]*np.einsum('mik,mkj->mij',bt_d,B)
dofs=np.empty((m,6),dtype=int)
dofs[:,0::2]=2*tri; dofs[:,1::2]=2*tri+1
Ir=np.repeat(dofs,6,axis=1).ravel()
Jr=np.tile(dofs,(1,6)).ravel()
Kmech=coo_matrix((ke.ravel(),(Ir,Jr)),shape=(2*n,2*n)).tocsc()
# rigid body constraints only, not fully constrained support patches
kdt=cKDTree(xy_mm)
i0=kdt.query([0,-150])[1]
i1=kdt.query([-120,-90])[1]
fixed=np.array([2*i0,2*i0+1,2*i1+1])
free=np.setdiff1d(np.arange(2*n),fixed)
lu_mech=splu(Kmech[free][:,free].tocsc())
thermal_unit=np.array([1,1,0.])
# B.T D thermal eps / degC * thickness area
f_unit=T_M*A[:,None]*np.einsum('mij,j->mi',bt_d,thermal_unit)

def thermal_strain(T_C):
    # Analytical integral of Okada and Tokumaru (1984), temperature in kelvin.
    Tk=T_C+273.15; T0=TEMP_INIT+273.15
    a=0.00588
    return 1e-6*(3.725*((Tk-T0)+(np.exp(-a*(Tk-124))-np.exp(-a*(T0-124)))/a)+0.0005548/2*(Tk*Tk-T0*T0))

def stress_of(T):
    eth=thermal_strain(T[tri].mean(axis=1))
    f_el=f_unit*eth[:,None]
    f=np.bincount(dofs.ravel(),weights=f_el.ravel(),minlength=2*n)
    u=np.zeros(2*n)
    u[free]=lu_mech.solve(f[free])
    strain=np.einsum('mij,mj->mi',B,u[dofs])
    stress=np.einsum('ij,mj->mi',D,strain-eth[:,None]*thermal_unit)
    sxx,syy,txy=stress.T
    sigma1=(sxx+syy)/2+np.sqrt(((sxx-syy)/2)**2+txy*txy)
    sigma2=(sxx+syy)/2-np.sqrt(((sxx-syy)/2)**2+txy*txy)
    return sigma1*1e-6,sigma2*1e-6,stress*1e-6,u

# ------------------------------------------------------------
# NEW: Robin convection at the narrow cylindrical rim (wafer Edge)
# ------------------------------------------------------------
# For a thin 2D plate model, exposed front and back faces supply 2*h*dA;
# the rim adds h * thickness * ds along the perimeter. Temperature remains
# thickness-averaged. The rim's surface temperature is NOT fixed to ambient.
# The integration splits any boundary mesh edge crossing the liquid level
# into a cold air section and a hot acid section, with consistent 2-node
# line-element integration of both stiffness and ambient forcing.

from scipy.sparse import bmat
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
import csv

pairs = np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]],axis=0),axis=1)
unique,counts=np.unique(pairs,axis=0,return_counts=True)
rim_edges=unique[counts==1]
assert len(rim_edges) > 0

def rim_robin_terms():
    rr=[];cc=[];vv=[];fl=np.zeros(n)
    length_air=0.;length_acid=0.
    level=WATERLINE_Y_MM*1e-3
    for i,j in rim_edges:
        a=xy[i]; b=xy[j]
        edge_length=float(np.linalg.norm(b-a))
        ya,yb=a[1],b[1]
        split=[0.,1.]
        if (ya-level)*(yb-level)<0:
            frac=(level-ya)/(yb-ya)
            if 0.<frac<1.:split=[0.,frac,1.]
        Kloc=np.zeros((2,2));Floc=np.zeros(2)
        for sa,sb in zip(split[:-1],split[1:]):
            mid=0.5*(sa+sb)
            y_mid=ya+mid*(yb-ya)
            wet=y_mid<level
            h=H_ACID if wet else H_AIR
            tamb=TEMP_ACID if wet else TEMP_AIR
            Lseg=(sb-sa)*edge_length
            if wet:length_acid+=Lseg
            else:length_air+=Lseg
            for gg in [-1/np.sqrt(3),1/np.sqrt(3)]:
                ss=mid+(sb-sa)*gg/2
                shape=np.array([1-ss,ss])
                dl=Lseg/2
                Kloc += h*T_M*dl*np.outer(shape,shape)
                Floc += h*T_M*dl*tamb*shape
        ids=[i,j]
        for ia in range(2):
            fl[ids[ia]]+=Floc[ia]
            for ib in range(2):
                rr.append(ids[ia]);cc.append(ids[ib]);vv.append(Kloc[ia,ib])
    Kedge=coo_matrix((vv,(rr,cc)),shape=(n,n)).tocsc()
    return Kedge,fl,length_acid,length_air

Kedge,source_edge,Lacid,Lair=rim_robin_terms()
print('Mesh:',n,'nodes,',m,'triangles. Edge segments:',len(rim_edges),flush=True)
print('Rim lengths [m] acid:',Lacid,'air:',Lair,'total:',Lacid+Lair,flush=True)
print('Exposed rim area [m2] total:',(Lacid+Lair)*T_M,flush=True)

# Direct stationary heat balance; wafer temperatures are solved, not imposed.
LHS=(Kcond+diags(conv_node,format='csc')+Kedge).tocsc()
rhs=source_node+source_edge
T=splu(LHS).solve(rhs)
s1,s2,stress,u=stress_of(T)
residual=np.max(np.abs(LHS@T-rhs))
tr=Triangulation(xy_mm[:,0],xy_mm[:,1],tri)
weights=np.bincount(tri.ravel(),weights=np.repeat(A,3),minlength=n)
def recover(values):
    return np.bincount(tri.ravel(),weights=np.repeat(A*values,3),minlength=n)/weights
nodal={'temperature':T,'sigma_y':recover(stress[:,1]),'sigma1':recover(s1),'sigma2':recover(s2)}
# Exact intersections of piecewise-linear nodal fields with the liquid level.
line=WATERLINE_Y_MM
segments=[]
for ij in unique:
    a,b=xy_mm[ij]; ya,yb=a[1],b[1]
    if ya==line: segments.append((a[0],ij[0],ij[0],0.))
    if yb==line: segments.append((b[0],ij[1],ij[1],0.))
    if (ya-line)*(yb-line)<0:
        f=(line-ya)/(yb-ya); segments.append((a[0]+f*(b[0]-a[0]),ij[0],ij[1],f))
segments=sorted(set(segments))
xline=np.array([r[0] for r in segments]); ia=np.array([r[1] for r in segments]); ib=np.array([r[2] for r in segments]); f=np.array([r[3] for r in segments])
linevals={key:(1-f)*v[ia]+f*v[ib] for key,v in nodal.items()}
labels={'temperature':'Temperature (°C)','sigma_y':'Y-normal stress (MPa)','sigma1':'Maximum principal stress (MPa)','sigma2':'Minimum principal stress (MPa)'}
for key,v in nodal.items():
    lo,hi=float(v.min()),float(v.max()); levels=np.linspace(lo,hi,21)
    if lo==hi: levels=np.linspace(lo-1e-9,hi+1e-9,21)
    fig,ax=plt.subplots(figsize=(7.8,7.2),layout='constrained')
    cs=ax.tricontourf(tr,v,levels=levels,cmap='jet')
    ax.tricontour(tr,v,levels=levels[1:-1],colors='k',linewidths=.35,alpha=.62)
    if key!='temperature' and lo<0<hi:
        ax.tricontour(tr,v,levels=[0],colors='white',linewidths=1.15)
    for idx,tag,marker in [(int(np.argmax(v)),'Max','*'),(int(np.argmin(v)),'Min','v')]:
        x,y=xy_mm[idx]; ax.scatter(x,y,s=90 if tag=='Max' else 42,c='yellow' if tag=='Max' else 'white',marker=marker,edgecolors='black',linewidths=.8,zorder=6)
        ax.annotate(tag,(x,y),xytext=(8 if x<90 else -26,9 if y<130 else -17),textcoords='offset points',fontsize=9,weight='bold',bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=1.5))
    ax.axhline(line,color='black',ls='--',lw=1.3,label='Liquid level')
    ax.set(xlim=(-160,160),ylim=(-160,160),aspect='equal',xlabel='x (mm)',ylabel='y (mm)',title=f'{labels[key]} | {TEMP_ACID:g}°C bath')
    ax.legend(loc='upper right',fontsize=8)
    fig.colorbar(cs,ax=ax,ticks=levels,shrink=.86,label=labels[key],format='%.2f')
    fig.savefig(OUT/f'{key}_contour.png',dpi=220);plt.close(fig)
np.savetxt(OUT/'nodal_fields.csv',np.c_[xy_mm,T,nodal['sigma_y'],nodal['sigma1'],nodal['sigma2'],u.reshape(-1,2)*1000],delimiter=',',header='x_mm,y_mm,T_C,sigma_y_recovered_MPa,sigma1_recovered_MPa,sigma2_recovered_MPa,ux_mm,uy_mm',comments='')
np.savetxt(OUT/'element_stress.csv',np.c_[cent*1000,stress,s1,s2],delimiter=',',header='x_mm,y_mm,sigma_x_MPa,sigma_y_MPa,tau_xy_MPa,sigma1_MPa,sigma2_MPa',comments='')
np.savetxt(OUT/'waterline_profile.csv',np.c_[xline,*linevals.values()],delimiter=',',header='x_mm,T_C,sigma_y_MPa,sigma1_MPa,sigma2_MPa',comments='')
np.savetxt(OUT/'triangles.csv',tri,delimiter=',',fmt='%d',header='node0,node1,node2',comments='')
fig,ax=plt.subplots(figsize=(8,4.2),layout='constrained')
for key in ['sigma_y','sigma1','sigma2']: ax.plot(xline,linevals[key],label=key)
ax.axhline(0,color='k',lw=.6);ax.set(xlabel='x along liquid level (mm)',ylabel='Stress (MPa)',title=f'Waterline stress profile | {TEMP_ACID:g}°C bath');ax.grid(alpha=.25);ax.legend();fig.savefig(OUT/'waterline_profile.png',dpi=200);plt.close(fig)
band=np.abs(cent[:,1]*1000-WATERLINE_Y_MM)<5
summary=f'''Bath temperature (C): {TEMP_ACID}
Air temperature (C): {TEMP_AIR}
h_acid (W/m2/K): {H_ACID}
h_air (W/m2/K): {H_AIR}
CTE model: {CTE}
Nodes: {n}
Elements: {m}
Temperature min/max (C): {T.min():.9f}, {T.max():.9f}
Raw element sigma1 max (MPa): {s1.max():.9f}
Raw element sigma1 max within +/-5 mm of waterline (MPa): {s1[band].max():.9f}
Recovered nodal sigma1 max (MPa): {nodal['sigma1'].max():.9f}
Recovered exact waterline sigma1 max (MPa): {linevals['sigma1'].max():.9f}
Recovered sigma_y min/max (MPa): {nodal['sigma_y'].min():.9f}, {nodal['sigma_y'].max():.9f}
Recovered sigma2 min/max (MPa): {nodal['sigma2'].min():.9f}, {nodal['sigma2'].max():.9f}
Thermal system max absolute residual (W): {residual:.4e}
'''
(OUT/'summary.txt').write_text(summary,encoding='utf-8');print(summary)
