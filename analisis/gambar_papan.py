import ast
import sys,glob,math,csv,collections,statistics as st
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0,'/tmp/claude-0/rb/dok'); sys.path.insert(0,'/tmp/claude-0/viz')
import slope_node_robot as sn, slope_core
import slope_demo_robot as sd
O='/tmp/claude-0/p2/fig/'
INK='#1f2933'; MUT='#6b7280'; BLUE='#1f6feb'; ORG='#d97706'; GRD='#e5e7eb'; GRN='#16a34a'; RED='#dc2626'
plt.rcParams.update({'font.size':12,'axes.edgecolor':MUT,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':13})
OFF=-4.5673
L=lambda d:np.load(sorted(glob.glob('/tmp/claude-0/p2/'+d+'/*.npy'))[0])
dep_f,dep_a,dep_b=L('rekam_papan2_lantai'),L('rekam_papan2_15'),L('rekam_papan2_39')
def run(dep):
    roi=slope_core.cari_roi(dep); P=sn.titik_3d(dep,roi); n,d,inl=sn.ransac_bidang(P,np.random.RandomState(0))
    return roi,P,n,d,inl,sn.sudut_dari_normal(n)
F=run(dep_f); A=run(dep_a); B=run(dep_b)
for nm,x in (('lantai',F),('15',A),('39',B)): print(nm,dep_f.shape,x[0],len(x[1]),'raw %.2f'%x[5],'cor %.2f'%(x[5]-OFF),'inl %.1f'%(100*x[4].mean()))
def depth_img(dep,roi,judul,fn):
    fig,ax=plt.subplots(figsize=(7.4,5.6),dpi=170)
    d=dep.astype(float)/1000; d[(d<0.3)|(d>3)]=np.nan
    cm=plt.get_cmap('jet').copy(); cm.set_bad('#00008b')
    im=ax.imshow(d,cmap=cm,vmin=0.3,vmax=3.0); cb=fig.colorbar(im,ax=ax,fraction=0.046,pad=0.03); cb.set_label('jarak (m)')
    ax.set_xlabel('u (piksel)'); ax.set_ylabel('v (piksel)'); ax.set_title(judul,loc='left',color=INK)
    if roi is not None:
        r0,r1,c0,c1=roi; ax.add_patch(Rectangle((c0,r0),c1-c0,r1-r0,fill=False,ec='white',lw=2.2)); ax.text(c0,r0-8,'ROI',color='white',fontsize=11,weight='bold',va='bottom')
    fig.text(0.01,0.01,'biru tua = tanpa data (di luar 0,3–3,0 m)',fontsize=9,color=MUT)
    fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig(O+fn); plt.close()
def cloud(x,judul,fn):
    roi,P,n,d,inl,raw=x; rng=np.random.RandomState(1); k=rng.choice(len(P),min(5000,len(P)),replace=False); Pk=P[k]; ik=inl[k]
    fig=plt.figure(figsize=(7.4,5.8),dpi=170); ax=fig.add_subplot(111,projection='3d')
    ax.scatter(Pk[ik,0],Pk[ik,2],-Pk[ik,1],s=2,c=GRN,label='inlier (%.1f%%)'%(100*inl.mean()))
    if (~ik).any(): ax.scatter(Pk[~ik,0],Pk[~ik,2],-Pk[~ik,1],s=3,c=RED,label='outlier')
    ax.set_xlabel('X kanan (m)'); ax.set_ylabel('Z maju (m)'); ax.set_zlabel('tinggi (m)'); ax.view_init(22,-62)
    ax.legend(loc='upper left',frameon=False,markerscale=4); ax.set_title(judul%len(P),loc='left',color=INK); fig.tight_layout(); fig.savefig(O+fn); plt.close()
def side(x,judul,fn,lantai=False):
    roi,P,n,d,inl,raw=x
    fig,ax=plt.subplots(figsize=(7.6,4.6),dpi=170)
    kk=np.random.RandomState(2).choice(len(P),min(6000,len(P)),replace=False)
    ax.scatter(P[kk][inl[kk],2],-P[kk][inl[kk],1],s=2,c=GRN,label='inlier')
    if (~inl[kk]).any(): ax.scatter(P[kk][~inl[kk]][:,2],-P[kk][~inl[kk]][:,1],s=3,c=RED,label='outlier')
    z=np.linspace(P[inl][:,2].min(),P[inl][:,2].max(),2); y=-(n[2]*z+d)/n[1]; ax.plot(z,-y,'k-',lw=1.6,label='bidang RANSAC')
    ax.set_xlabel('Z maju (m)'); ax.set_ylabel('tinggi (m)'); ax.set_title(judul,loc='left',color=INK)
    ax.text(0.03,0.06 if lantai else 0.93,'sudut mentah = %.2f°'%raw,transform=ax.transAxes,fontsize=13,color=INK,weight='bold',va='bottom' if lantai else 'top')
    ax.legend(loc='upper center',frameon=False,ncol=3,bbox_to_anchor=(0.5,-0.18),markerscale=4); ax.grid(color=GRD,lw=.7); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(O+fn,bbox_inches='tight'); plt.close()
depth_img(dep_a,None,'Citra depth papan ± 15° (robot, 640×480)','01_depth_papan15.png')
depth_img(dep_a,A[0],'ROI pada citra depth (kolom tengah 38–62%)','02_roi_papan15.png')
cloud(A,'Point cloud ROI papan ± 15° (%d titik)','03_pointcloud_papan15.png')
side(A,'Bidang RANSAC papan ± 15° (tampak samping, sebelum koreksi)','04_bidang_ransac_papan15.png')
depth_img(dep_b,B[0],'Papan ± 39°: citra depth dan ROI','05_depth_roi_papan39.png')
cloud(B,'Point cloud ROI papan ± 39° (%d titik)','06_pointcloud_papan39.png')
side(B,'Bidang RANSAC papan ± 39° (tampak samping, sebelum koreksi)','07_bidang_ransac_papan39.png')
depth_img(dep_f,F[0],'Kalibrasi: citra depth lantai kosong + ROI','08_kalibrasi_lantai_depth_roi.png')
side(F,'Kalibrasi: bidang lantai (tampak samping, sebelum koreksi)','09_kalibrasi_lantai_bidang.png',True)
# 10 mentah vs koreksi
R=sd.rot_y(math.radians(OFF))
def tov(x):
    Pv=sd.ke_view(x[1][x[4]]); return Pv,Pv.dot(R.T)
Pf=tov(F); Pa=tov(A); Pb=tov(B)
fig,axs=plt.subplots(1,2,figsize=(12.5,5),dpi=170,sharey=True)
for ax,k,tt,cor in ((axs[0],0,'MENTAH: sebagaimana dilihat kamera',False),(axs[1],1,'KOREKSI: sudut mentah − θ₀ (θ₀ = −4,57°)',True)):
    for P,c in ((Pf[k],'#6b7280'),(Pa[k],BLUE),(Pb[k],'#7c3aed')):
        kk=np.random.RandomState(3).choice(len(P),min(2500,len(P)),replace=False); ax.scatter(P[kk,0],P[kk,2],s=2,c=c)
    s=(lambda r: r-OFF if cor else r)
    ax.axhline(0,color='k',lw=.8,ls=':')
    ax.text(0.98,0.12,'lantai: %.2f°'%s(F[5]),transform=ax.transAxes,ha='right',color='#4b5563',fontsize=12,weight='bold')
    ax.text(0.03,0.80,'papan ±15°: %.2f°'%s(A[5]),transform=ax.transAxes,color=BLUE,fontsize=12,weight='bold')
    ax.text(0.03,0.92,'papan ±39°: %.2f°'%s(B[5]),transform=ax.transAxes,color='#7c3aed',fontsize=12,weight='bold')
    ax.set_xlabel('X maju (m)'); ax.set_title(tt,loc='left',color=INK); ax.grid(color=GRD,lw=.7); ax.set_axisbelow(True); ax.set_aspect('equal')
axs[0].set_ylabel('tinggi (m)')
fig.text(0.01,0.01,'Data nyata satu frame lantai kosong (abu-abu), papan ±15° (biru), dan papan ±39° (ungu). Koreksi "meluruskan" kamera sebesar θ₀ sehingga lantai menjadi 0°.',fontsize=9,color=MUT)
fig.tight_layout(rect=(0,0.04,1,1)); fig.savefig(O+'10_mentah_vs_koreksi.png'); plt.close()
# hasil: acuan eksak dari rumus (6): a = L sin(th) + t cos(th), a = H_cm + t
LL=58.0; TT=1.7
def ref_exact(Hcm):
    a=Hcm+TT; lo,hi=0.0,60.0
    for _ in range(80):
        mid=(lo+hi)/2
        if LL*math.sin(math.radians(mid))+TT*math.cos(math.radians(mid))<a: lo=mid
        else: hi=mid
    return (lo+hi)/2
import json
U=collections.OrderedDict(); Href={}; HP={}
for f in sorted(glob.glob('/tmp/claude-0/p2/hasil/papan2_*.csv'),key=lambda q:int(q.split('_')[-1][:-4])):
    for r in csv.DictReader(open(f)):
        if r['ulangan']=='99' and float(r['H_cm'])!=10.1: continue
        key=(float(r['H_cm']),r['ulangan']); U.setdefault(key,[]).append((float(r['sudut_ukur_deg']),ast.literal_eval(r['info_node'])))
        Href[float(r['H_cm'])]=float(r['sudut_ref_deg']); HP[float(r['H_cm'])]=float(r['label'].replace('papan_hp',''))
Hs=sorted({k[0] for k in U}); ex={h:ref_exact(h) for h in Hs}
rep={h:[np.mean([x[0] for x in v]) for k,v in U.items() if k[0]==h and k[1]!='99'] for h in Hs}
chk={k[0]:np.mean([x[0] for x in v]) for k,v in U.items() if k[1]=='99'}
frames={h:[x[0] for k,v in U.items() if k[0]==h and k[1]!='99' for x in v] for h in Hs}
allE=[m-ex[h] for h in Hs for m in rep[h]]
MAE=np.mean(np.abs(allE)); RMSE=math.sqrt(np.mean(np.square(allE))); MX=np.max(np.abs(allE)); BI=np.mean(allE)
print('EKSAK N',len(allE),'MAE %.3f RMSE %.3f max %.3f bias %.3f'%(MAE,RMSE,MX,BI))
rows_out=[]
for h in Hs:
    m=np.mean(rep[h]); print('H %.1f a %.1f ref_pemandu %.2f ref_eksak %.2f mean %.2f galat %.2f SD %.2f SDframe %.2f HP %.2f'%(h,h+TT,Href[h],ex[h],m,m-ex[h],np.std(rep[h],ddof=1),np.std(frames[h],ddof=1),HP[h]))
    rows_out.append(dict(H=h,a=h+TT,ref_pemandu=Href[h],ref=ex[h],mean=m,galat=m-ex[h],sd=float(np.std(rep[h],ddof=1)),sdframe=float(np.std(frames[h],ddof=1)),hp=HP[h],reps=rep[h]))
print('cek',chk)
c=[];l=[];pn=[];inl=[]
for k,v in U.items():
    for x in v: t=x[1]; inl.append(t[3]); pn.append(t[4]); c.append(t[5]); l.append(t[6])
perf=dict(n=len(c),comp_mean=float(np.mean(c)),comp_p95=float(np.percentile(c,95)),lat_mean=float(np.mean(l)),lat_p95=float(np.percentile(l,95)),pts=float(np.mean(pn)),inl=float(np.mean(inl)),inl_min=float(np.min(inl)))
print(perf)
refs=[ex[h] for h in Hs]
json.dump(dict(rows=rows_out,MAE=MAE,RMSE=RMSE,MX=MX,BI=BI,chk={str(k):v for k,v in chk.items()},perf=perf),open('/tmp/claude-0/p2/stat.json','w'))
# figure 11 (besar)
fig,axs=plt.subplots(1,2,figsize=(12.5,4.9),dpi=170,gridspec_kw=dict(width_ratios=[1,1.1]))
ax=axs[0]; lim=(7,42); ax.plot(lim,lim,color=ORG,ls='--',lw=1.5,label='acuan (garis 1:1)')
for h in Hs: ax.scatter([ex[h]]*len(rep[h]),rep[h],s=26,c=BLUE,zorder=3)
ax.scatter([],[],s=26,c=BLUE,label='ulangan (rata-rata 10 frame)'); ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect('equal')
ax.set_xlabel('sudut acuan (derajat)'); ax.set_ylabel('sudut terukur (derajat)'); ax.legend(frameon=False,loc='upper left',fontsize=10); ax.grid(color=GRD,lw=.7); ax.set_axisbelow(True)
ax.set_title('(a) Terukur vs acuan, 6 sudut × 5 ulangan',loc='left',color=INK)
ax=axs[1]; xs=np.arange(len(Hs)); mE=[np.mean(rep[h])-ex[h] for h in Hs]; sE=[np.std(rep[h],ddof=1) for h in Hs]
ax.axhline(0,color=ORG,ls='--',lw=1.4); ax.bar(xs,mE,color=BLUE,width=.55,yerr=sE,capsize=3,ecolor=INK)
for x,m in zip(xs,mE): ax.text(x+0.33,0.03,'%.2f'%m,ha='center',va='bottom',fontsize=10,color=INK)
ax.set_xticks(xs); ax.set_xticklabels(['%.1f°'%ex[h] for h in Hs]); ax.set_ylim(-1.05,0.25); ax.set_xlabel('sudut acuan'); ax.set_ylabel('galat = terukur − acuan (derajat)')
ax.set_title('(b) Galat tiap sudut (batang = SD antar ulangan)',loc='left',color=INK); ax.grid(axis='y',color=GRD,lw=.8); ax.set_axisbelow(True)
fig.text(0.01,0.01,'Robot JetHexa (Jetson Nano), 640×480; papan L = 58 cm, t = 1,7 cm. MAE %.2f°, RMSE %.2f°, galat maks. %.2f°, bias %+.2f° (n = %d ulangan).'%(MAE,RMSE,MX,BI,len(allE)),fontsize=9,color=MUT)
fig.tight_layout(rect=(0,0.04,1,1)); fig.savefig(O+'11_FINAL_hasil_papan.png'); plt.close()
# ---- gambar jurnal (lebar kolom 3,4 in)
plt.rcParams.update({'font.size':7,'axes.titlesize':7.5})
fig=plt.figure(figsize=(3.4,5.6),dpi=300)
ax=fig.add_subplot(3,1,1)
d=dep_a.astype(float)/1000; d[(d<0.3)|(d>3)]=np.nan; cm=plt.get_cmap('jet').copy(); cm.set_bad('#00008b')
im=ax.imshow(d,cmap=cm,vmin=0.3,vmax=3.0); cb=fig.colorbar(im,ax=ax,fraction=0.035,pad=0.02); cb.set_label('jarak (m)',fontsize=6.5); cb.ax.tick_params(labelsize=6)
r0,r1,c0,c1=A[0]; ax.add_patch(Rectangle((c0,r0),c1-c0,r1-r0,fill=False,ec='white',lw=1.2)); ax.text(c0,r0-6,'ROI',color='white',fontsize=7,weight='bold',va='bottom')
ax.set_xlabel('u (piksel)',fontsize=6.5); ax.set_ylabel('v (piksel)',fontsize=6.5); ax.tick_params(labelsize=6); ax.set_title('(a) Citra depth dan ROI',loc='left',color=INK)
roi,P,n,dd,inl,raw=A
ax=fig.add_subplot(3,1,2,projection='3d'); k=np.random.RandomState(1).choice(len(P),3000,replace=False); Pk=P[k]; ik=inl[k]
ax.scatter(Pk[ik,0],Pk[ik,2],-Pk[ik,1],s=0.6,c=GRN,label='inlier (%.1f%%)'%(100*inl.mean()))
if (~ik).any(): ax.scatter(Pk[~ik,0],Pk[~ik,2],-Pk[~ik,1],s=1,c=RED,label='outlier')
ax.set_xlabel('X (m)',fontsize=6); ax.set_ylabel('Z (m)',fontsize=6); ax.set_zlabel('tinggi (m)',fontsize=6); ax.tick_params(labelsize=5.5); ax.view_init(22,-62)
ax.legend(loc='upper left',frameon=False,markerscale=4,fontsize=6); ax.set_title('(b) Point cloud ROI (%d titik)'%len(P),loc='left',color=INK)
ax=fig.add_subplot(3,1,3); kk=np.random.RandomState(2).choice(len(P),4000,replace=False)
ax.scatter(P[kk][inl[kk],2],-P[kk][inl[kk],1],s=0.8,c=GRN,label='inlier')
z=np.linspace(P[inl][:,2].min(),P[inl][:,2].max(),2); y=-(n[2]*z+dd)/n[1]; ax.plot(z,-y,'k-',lw=1,label='bidang RANSAC')
ax.set_xlabel('Z maju (m)',fontsize=6.5); ax.set_ylabel('tinggi (m)',fontsize=6.5); ax.tick_params(labelsize=6); ax.grid(color=GRD,lw=.5)
ax.text(0.04,0.92,'sudut mentah = %.2f°'%raw,transform=ax.transAxes,fontsize=7,weight='bold',va='top'); ax.legend(loc='lower right',frameon=False,fontsize=6,markerscale=4)
ax.set_title('(c) Bidang RANSAC, tampak samping',loc='left',color=INK)
fig.tight_layout(); fig.savefig(O+'J3_alur.png'); plt.close()
fig,ax=plt.subplots(1,2,figsize=(3.4,2.35),dpi=300,sharey=True)
for a_,k,tt,cor in ((ax[0],0,'(a) Mentah',False),(ax[1],1,'(b) Koreksi (θ₀ = −4,57°)',True)):
    for P_,c_ in ((Pf[k],'#6b7280'),(Pa[k],BLUE),(Pb[k],'#7c3aed')):
        q=np.random.RandomState(3).choice(len(P_),min(1500,len(P_)),replace=False); a_.scatter(P_[q,0],P_[q,2],s=0.6,c=c_)
    a_.axhline(0,color='k',lw=.5,ls=':')
    a_.set_xlabel('X maju (m)',fontsize=6.5); a_.set_title(tt,loc='left',fontsize=7); a_.tick_params(labelsize=6); a_.grid(color=GRD,lw=.4); a_.set_aspect('equal')
    s_=(lambda r: r-OFF if cor else r)
    a_.set_xlim(0.55,1.8); a_.set_ylim(-0.6,0.05)
    lab=['lantai %.2f°'%s_(F[5]),'papan 15°: %.2f°'%s_(A[5]),'papan 39°: %.2f°'%s_(B[5])]
    for (c_,t_) in zip(('#6b7280',BLUE,'#7c3aed'),lab): a_.scatter([],[],s=8,c=c_,label=t_)
    a_.legend(loc='upper center',bbox_to_anchor=(0.5,-0.62),frameon=False,fontsize=6,markerscale=1.5,ncol=1,handletextpad=0.2)
ax[0].set_ylabel('tinggi (m)',fontsize=6.5); fig.tight_layout(); fig.savefig(O+'J4_mentah_koreksi.png',bbox_inches='tight'); plt.close()
fig,axs=plt.subplots(2,1,figsize=(3.4,4.3),dpi=300)
ax=axs[0]; lim=(7,42); ax.plot(lim,lim,color=ORG,ls='--',lw=1,label='acuan (1:1)')
for h in Hs: ax.scatter([ex[h]]*len(rep[h]),rep[h],s=7,c=BLUE,zorder=3)
ax.scatter([],[],s=7,c=BLUE,label='ulangan (rata-rata 10 frame)'); ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect('equal')
ax.set_xlabel('sudut acuan (derajat)',fontsize=6.5); ax.set_ylabel('terukur (derajat)',fontsize=6.5); ax.legend(frameon=False,loc='upper left',fontsize=6); ax.grid(color=GRD,lw=.4); ax.tick_params(labelsize=6)
ax.set_title('(a) Terukur vs acuan',loc='left',color=INK)
ax=axs[1]; ax.axhline(0,color=ORG,ls='--',lw=1); ax.bar(xs,mE,color=BLUE,width=.55,yerr=sE,capsize=2,ecolor=INK,error_kw=dict(lw=.7))
for x,m in zip(xs,mE): ax.text(x,0.04,'%.2f'%m,ha='center',va='bottom',fontsize=6,color=INK)
ax.set_xticks(xs); ax.set_xticklabels(['%.1f°'%ex[h] for h in Hs],fontsize=6); ax.set_ylim(-1.15,0.35); ax.tick_params(labelsize=6)
ax.set_xlabel('sudut acuan',fontsize=6.5); ax.set_ylabel('galat (derajat)',fontsize=6.5); ax.grid(axis='y',color=GRD,lw=.4); ax.set_title('(b) Galat tiap sudut (batang = SD antar ulangan)',loc='left',color=INK)
fig.tight_layout(); fig.savefig(O+'J5_hasil.png'); plt.close()
