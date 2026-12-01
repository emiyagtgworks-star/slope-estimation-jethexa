import sys,glob,math,csv,collections,statistics as st
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import Axes3D  # noqa
from PIL import Image
sys.path.insert(0,'/tmp/claude-0/rb/dok'); sys.path.insert(0,'/tmp/claude-0/viz')
import slope_node_robot as sn, slope_core
import slope_demo_robot as sd
O='/tmp/claude-0/t3/final/'
INK='#1f2933'; MUT='#6b7280'; BLUE='#1f6feb'; ORG='#d97706'; GRD='#e5e7eb'; GRN='#16a34a'; RED='#dc2626'
plt.rcParams.update({'font.size':12,'axes.edgecolor':MUT,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':13})
OFF=-1.5906
dep_s=np.load(glob.glob('/tmp/claude-0/rb/y/rekam_tangga_gladi/*.npy')[0])
dep_f=np.load(glob.glob('/tmp/claude-0/rb/y/rekam_lantai_naik/*.npy')[0])
def run(dep):
    roi=slope_core.cari_roi(dep); P=sn.titik_3d(dep,roi); n,d,inl=sn.ransac_bidang(P,np.random.RandomState(0))
    return roi,P,n,d,inl,sn.sudut_dari_normal(n)
roi_s,P_s,n_s,d_s,inl_s,raw_s=run(dep_s); roi_f,P_f,n_f,d_f,inl_f,raw_f=run(dep_f)
print('tangga',roi_s,len(P_s),raw_s,100*inl_s.mean(),' lantai',roi_f,len(P_f),raw_f)
def depth_img(dep,roi=None,inl=None,P=None,judul='',fn=''):
    fig,ax=plt.subplots(figsize=(7.4,5.6),dpi=170)
    d=dep.astype(float)/1000; d[(d<0.3)|(d>3)]=np.nan
    cm=plt.get_cmap('jet').copy(); cm.set_bad('#00008b')
    im=ax.imshow(d,cmap=cm,vmin=0.3,vmax=3.0); cb=fig.colorbar(im,ax=ax,fraction=0.046,pad=0.03); cb.set_label('jarak (m)')
    ax.set_xlabel('u (piksel)'); ax.set_ylabel('v (piksel)'); ax.set_title(judul,loc='left',color=INK)
    if roi is not None:
        r0,r1,c0,c1=roi; ax.add_patch(Rectangle((c0,r0),c1-c0,r1-r0,fill=False,ec='white',lw=2.2))
        ax.text(c0,r0-8,'ROI',color='white',fontsize=11,weight='bold',va='bottom')
    fig.text(0.01,0.01,'biru tua = tanpa data (di luar 0,3–3,0 m)',fontsize=9,color=MUT)
    fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig(O+fn); plt.close()
depth_img(dep_s,None,judul='Citra depth tangga SAR (robot, 640×480)',fn='01_depth_tangga.png')
depth_img(dep_s,roi_s,judul='ROI pada citra depth (kolom tengah 38–62%)',fn='02_roi_tangga.png')
# 03 point cloud
rng=np.random.RandomState(1); k=rng.choice(len(P_s),5000,replace=False); Pk=P_s[k]; ik=inl_s[k]
fig=plt.figure(figsize=(7.4,5.8),dpi=170); ax=fig.add_subplot(111,projection='3d')
ax.scatter(Pk[ik,0],Pk[ik,2],-Pk[ik,1],s=2,c=GRN,label='inlier (%.1f%%)'%(100*inl_s.mean()))
ax.scatter(Pk[~ik,0],Pk[~ik,2],-Pk[~ik,1],s=3,c=RED,label='outlier')
ax.set_xlabel('X kanan (m)'); ax.set_ylabel('Z maju (m)'); ax.set_zlabel('tinggi (m)'); ax.view_init(22,-62)
ax.legend(loc='upper left',frameon=False,markerscale=4); ax.set_title('Point cloud ROI (%d titik)'%len(P_s),loc='left',color=INK)
fig.tight_layout(); fig.savefig(O+'03_pointcloud_roi.png'); plt.close()
# 04 bidang side view
def sideplot(P,n,d,inl,raw,judul,fn,lab):
    fig,ax=plt.subplots(figsize=(7.6,4.6),dpi=170)
    kk=np.random.RandomState(2).choice(len(P),min(6000,len(P)),replace=False)
    ax.scatter(P[kk][inl[kk],2],-P[kk][inl[kk],1],s=2,c=GRN,label='inlier'); ax.scatter(P[kk][~inl[kk]][:,2],-P[kk][~inl[kk]][:,1],s=3,c=RED,label='outlier')
    z=np.linspace(P[inl][:,2].min(),P[inl][:,2].max(),2)
    # bidang: n.(x,y,z)+d=0 pada x=0 -> y = -(n_z z + d)/n_y
    y=-(n[2]*z+d)/n[1]; ax.plot(z,-y,'k-',lw=1.6,label='bidang RANSAC')
    ax.set_xlabel('Z maju (m)'); ax.set_ylabel('tinggi (m)'); ax.set_title(judul,loc='left',color=INK)
    ax.text(0.03,0.93 if lab=='tangga' else 0.06,'sudut mentah = %.2f°'%raw,transform=ax.transAxes,fontsize=13,color=INK,weight='bold',va='top' if lab=='tangga' else 'bottom')
    ax.legend(loc='upper center',frameon=False,ncol=3,bbox_to_anchor=(0.5,-0.18),markerscale=4); ax.grid(color=GRD,lw=.7); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(O+fn,bbox_inches='tight'); plt.close()
sideplot(P_s,n_s,d_s,inl_s,raw_s,'Bidang RANSAC pada tangga (tampak samping, sebelum koreksi)','04_bidang_ransac_tangga.png','tangga')
# 05 inlier overlay on depth
fig,ax=plt.subplots(figsize=(7.4,5.6),dpi=170)
d=dep_s.astype(float)/1000; d[(d<0.3)|(d>3)]=np.nan; cm=plt.get_cmap('gray').copy(); cm.set_bad('black')
ax.imshow(d,cmap=cm,vmin=0.3,vmax=3.0)
r0,r1,c0,c1=roi_s; v,u=np.mgrid[r0:r1,c0:c1]; Z=dep_s[r0:r1,c0:c1]/1000.; ok=(Z>0.3)&(Z<3.0)
vv,uu=v[ok],u[ok]; ax.scatter(uu[inl_s],vv[inl_s],s=0.4,c=GRN,alpha=.5); ax.scatter(uu[~inl_s],vv[~inl_s],s=1.2,c=RED)
ax.add_patch(Rectangle((c0,r0),c1-c0,r1-r0,fill=False,ec='white',lw=1.6)); ax.set_xlabel('u (piksel)'); ax.set_ylabel('v (piksel)')
ax.set_title('Sebaran inlier (hijau) dan outlier (merah) di dalam ROI',loc='left',color=INK)
fig.tight_layout(); fig.savefig(O+'05_inlier_outlier_pada_citra.png'); plt.close()
# 06,07 lantai kalibrasi
depth_img(dep_f,roi_f,judul='Kalibrasi: citra depth lantai kosong + ROI',fn='06_kalibrasi_lantai_depth_roi.png')
sideplot(P_f,n_f,d_f,inl_f,raw_f,'Kalibrasi: bidang lantai (tampak samping, sebelum koreksi)','07_kalibrasi_lantai_bidang.png','lantai')
# 08 mentah vs koreksi (data nyata: lantai dan tangga)
R=sd.rot_y(math.radians(OFF))
def tov(P,inl): 
    Pv=sd.ke_view(P[inl]); return Pv, Pv.dot(R.T)
Pf_raw,Pf_cor=tov(P_f,inl_f); Ps_raw,Ps_cor=tov(P_s,inl_s)
fig,axs=plt.subplots(1,2,figsize=(12.5,5),dpi=170,sharey=True)
def ang(P):
    A=np.c_[P[:,0],np.ones(len(P))]; m=np.linalg.lstsq(A,P[:,2],rcond=None)[0][0]; return math.degrees(math.atan(m))
for ax,(Pf,Ps),tt,off in ((axs[0],(Pf_raw,Ps_raw),'MENTAH: sebagaimana dilihat kamera',False),(axs[1],(Pf_cor,Ps_cor),'KOREKSI: sudut mentah − θ₀ (θ₀ = −1,59°)',True)):
    kf=np.random.RandomState(3).choice(len(Pf),2500,replace=False); ks=np.random.RandomState(4).choice(len(Ps),2500,replace=False)
    ax.scatter(Pf[kf,0],Pf[kf,2],s=2,c='#6b7280'); ax.scatter(Ps[ks,0],Ps[ks,2],s=2,c=BLUE)
    af,as_=(raw_f-OFF*(1 if off else 0),raw_s-OFF*(1 if off else 0))
    ax.axhline(0,color='k',lw=.8,ls=':')
    ax.text(0.98,0.30,'lantai: %.2f°'%af,transform=ax.transAxes,ha='right',color='#4b5563',fontsize=13,weight='bold')
    ax.text(0.03,0.92,'tangga: %.2f°'%as_,transform=ax.transAxes,color=BLUE,fontsize=13,weight='bold')
    ax.set_xlabel('X maju (m)'); ax.set_title(tt,loc='left',color=INK); ax.grid(color=GRD,lw=.7); ax.set_axisbelow(True); ax.set_aspect('equal')
axs[0].set_ylabel('tinggi (m)')
fig.text(0.01,0.01,'Data nyata satu frame lantai kosong (abu-abu) dan satu frame tangga (biru), robot sesi 1. Pada koreksi, kamera "diluruskan" sebesar θ₀ sehingga lantai rata-rata menjadi 0°.',fontsize=9,color=MUT)
fig.tight_layout(rect=(0,0.04,1,1)); fig.savefig(O+'08_mentah_vs_koreksi.png'); plt.close()
print('mentah lantai/tangga',ang(Pf_raw),ang(Ps_raw),'koreksi',ang(Pf_cor),ang(Ps_cor))
# 09,10 hasil sesi 3
rows=list(csv.DictReader(open('/tmp/claude-0/t3/hasil/data_tangga3.csv')))
by=collections.defaultdict(list)
for r in rows:
    t=r['info_node'].strip('()"').split(','); by[int(float(r['ulangan']))].append((float(r['sudut_ukur_deg']),float(t[2])))
us=[u for u in sorted(by) if u!=99]; mu=np.array([np.mean([x[0] for x in by[u]]) for u in us]); sdv=np.array([np.std([x[0] for x in by[u]]) for u in us])
fig,ax=plt.subplots(figsize=(7.6,4.6),dpi=170)
ax.axhspan(29.4,30.1,color=ORG,alpha=.13,lw=0); ax.axhline(29.9,color=ORG,ls='--',lw=1.5)
ax.errorbar(us,mu,yerr=sdv,fmt='o',color=BLUE,capsize=3,lw=1.4,ms=6)
ax.axhline(mu.mean(),color=BLUE,lw=1,alpha=.5)
ax.text(10.5,30.0,'acuan 29,9° (Bapak); area = rentang clinometer 29,4–30,1°',color=ORG,ha='right',fontsize=9.5)
ax.text(10.5,mu.mean()-0.03,'rata-rata %.2f°'%mu.mean(),color=BLUE,ha='right',va='top',fontsize=10)
ax.annotate('',xy=(5.5,29.9),xytext=(5.5,mu.mean()),arrowprops=dict(arrowstyle='<->',color=INK,lw=1)); ax.text(5.65,29.6,'bias −0,61°',fontsize=10.5)
ax.set_xlim(0.4,10.6); ax.set_ylim(28.9,30.3); ax.set_xticks(us); ax.set_xlabel('ulangan (tiap titik = rata-rata 10 frame, batang = SD frame)'); ax.set_ylabel('sudut terkoreksi (derajat)')
ax.set_title('Hasil 10 ulangan pada tangga SAR (sesi 3)',loc='left',color=INK); ax.grid(axis='y',color=GRD,lw=.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(O+'09_hasil_10_ulangan.png'); plt.close()
seq=[x[0] for u in us+[99] for x in by[u]]
fig,ax=plt.subplots(figsize=(9,4.2),dpi=170); ax.plot(seq,'-',color=BLUE,lw=1,marker='.',ms=3)
ax.axhline(29.9,color=ORG,ls='--',lw=1.4)
for k,u in enumerate(us+[99]):
    ax.axvspan(k*10-.5,k*10+9.5,color=GRD if k%2==0 else 'white',alpha=.6,lw=0); ax.text(k*10+4.5,28.93,'cek' if u==99 else str(u),ha='center',fontsize=9,color=MUT)
ax.set_ylim(28.9,30.2); ax.set_xlim(-.5,len(seq)-.5); ax.set_xlabel('frame (dikelompokkan per ulangan; "cek" = cek-balik)'); ax.set_ylabel('sudut terkoreksi (derajat)')
ax.set_title('Sudut per frame: stabil, tidak melayang (SD 0,11°)',loc='left',color=INK); fig.tight_layout(); fig.savefig(O+'10_sudut_per_frame.png'); plt.close()
# 11 FINAL jurnal (satu uji): (a) 10 ulangan (b) per frame
fig,axs=plt.subplots(1,2,figsize=(13,4.9),dpi=170,gridspec_kw=dict(width_ratios=[1,1.25]))
ax=axs[0]; ax.axhspan(29.4,30.1,color=ORG,alpha=.13,lw=0); ax.axhline(29.9,color=ORG,ls='--',lw=1.5)
ax.errorbar(us,mu,yerr=sdv,fmt='o',color=BLUE,capsize=3,lw=1.4,ms=6); ax.axhline(mu.mean(),color=BLUE,lw=1,alpha=.5)
ax.text(10.5,30.03,'acuan 29,9° (rentang 29,4–30,1°)',color=ORG,ha='right',fontsize=9.5); ax.text(10.5,mu.mean()-0.03,'rata-rata %.2f°'%mu.mean(),color=BLUE,ha='right',va='top',fontsize=10)
ax.set_xlim(0.4,10.6); ax.set_ylim(28.9,30.3); ax.set_xticks(us); ax.set_xlabel('ulangan (titik = rata-rata 10 frame, batang = SD)'); ax.set_ylabel('sudut terkoreksi (derajat)')
ax.set_title('(a) 10 ulangan: SD 0,04°, selisih −0,61°',loc='left',color=INK); ax.grid(axis='y',color=GRD,lw=.8); ax.set_axisbelow(True)
ax=axs[1]; ax.plot(seq,'-',color=BLUE,lw=1,marker='.',ms=3); ax.axhline(29.9,color=ORG,ls='--',lw=1.4)
ax.axhspan(29.4,30.1,color=ORG,alpha=.13,lw=0)
for k,u in enumerate(us+[99]):
    ax.axvspan(k*10-.5,k*10+9.5,color=GRD if k%2==0 else 'white',alpha=.5,lw=0); ax.text(k*10+4.5,28.93,'cek' if u==99 else str(u),ha='center',fontsize=9,color=MUT)
ax.set_ylim(28.9,30.3); ax.set_xlim(-.5,len(seq)-.5); ax.set_xlabel('frame (per ulangan; "cek" = cek-balik, selisih −0,03°)'); ax.set_ylabel('sudut terkoreksi (derajat)')
ax.set_title('(b) 110 frame: stabil, tidak melayang (SD 0,11°)',loc='left',color=INK)
fig.text(0.01,0.01,'Tangga SAR, robot JetHexa (640×480). Acuan: clinometer + H/D/L dicek pembimbing 29,9°; rentang clinometer 29,4–30,1°. Satu tangga; ulangan = pengukuran berulang.',fontsize=8.5,color=MUT)
fig.tight_layout(rect=(0,0.04,1,1)); fig.savefig(O+'11_FINAL_hasil_jurnal.png'); plt.close()
# 12 RViz crop
Image.open('/mnt/user-data/attachments/7276e0ab-d400-5668-8830-02982e8bb361/4524a49f-image.png').convert('RGB').crop((1328,160,1872,1000)).save(O+'12_rviz_robot_tangkapan_layar.png')
