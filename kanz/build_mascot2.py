import json,struct,numpy as np,sys
from PIL import Image, ImageOps, ImageDraw, ImageFont

def read_glb(p):
    d=open(p,'rb').read()
    ln=struct.unpack('<I',d[12:16])[0]
    j=json.loads(d[20:20+ln])
    off=20+ln
    blen=struct.unpack('<I',d[off:off+4])[0]
    return j,d[off+8:off+8+blen]

def acc(j,b,i):
    a=j['accessors'][i]; bv=j['bufferViews'][a['bufferView']]
    nc={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
    dt={5120:np.int8,5121:np.uint8,5122:np.int16,5123:np.uint16,5125:np.uint32,5126:np.float32}[a['componentType']]
    start=bv.get('byteOffset',0)+a.get('byteOffset',0)
    n=a['count']*nc
    arr=np.frombuffer(b,dtype=dt,count=n,offset=start)
    return arr.reshape(a['count'],nc) if nc>1 else arr

rj,rb=read_glb('models/char/runner2.glb')
nodes=rj['nodes']
joints=rj['skins'][0]['joints']
name2slot={nodes[x].get('name'):k for k,x in enumerate(joints)}
body_idx=[i for i,m in enumerate(rj['meshes']) if m.get('name')=='RealBody'][0]
prim=rj['meshes'][body_idx]['primitives'][0]
P=acc(rj,rb,prim['attributes']['POSITION']).astype(np.float64)
N=acc(rj,rb,prim['attributes']['NORMAL']).astype(np.float64)
UV=acc(rj,rb,prim['attributes']['TEXCOORD_0']).astype(np.float64)
JI=acc(rj,rb,prim['attributes']['JOINTS_0']).astype(np.uint16)
Ws=acc(rj,rb,prim['attributes']['WEIGHTS_0']).astype(np.float64)
Ws=Ws/np.maximum(Ws.sum(axis=1,keepdims=True),1e-6)
IDX=acc(rj,rb,prim['indices']).astype(np.int64)
print('body verts',len(P),'tris',len(IDX)//3,'joints',len(joints))
Y0=P[:,1]
print('height range %.3f .. %.3f'%(Y0.min(),Y0.max()))

# =====================================================================
# KANZ mascot: cartoon proportions, flat palette, helmet, cape, plate
# =====================================================================
from PIL import Image, ImageDraw, ImageFont

# ---- cartoon proportions (lateral / depth profile by height)
XS=[(0.00,1.00),(0.76,0.96),(0.92,0.80),(1.08,0.78),(1.24,1.16),(1.38,1.36),(1.50,1.30),(1.58,1.05),(1.66,1.18),(1.83,1.16)]
ZS=[(0.00,1.00),(0.92,0.94),(1.08,0.92),(1.26,1.18),(1.42,1.22),(1.56,1.05),(1.83,1.12)]
def prof(y,pts):
    if y<=pts[0][0]: return pts[0][1]
    for i in range(len(pts)-1):
        y0,v0=pts[i]; y1,v1=pts[i+1]
        if y<=y1:
            t=(y-y0)/max(y1-y0,1e-6)
            return v0+(v1-v0)*t
    return pts[-1][1]
_fx=np.ones(len(P)); _fz=np.ones(len(P))
for i in range(len(P)):
    y=P[i,1]; ax=abs(P[i,0])
    # keep arms untouched: full effect near the body midline, none past the shoulder
    wgt=1.0 if ax<0.30 else max(0.0, 1.0-(ax-0.30)/0.09)
    _fx[i]=1.0+(prof(y,XS)-1.0)*wgt
    _fz[i]=1.0+(prof(y,ZS)-1.0)*wgt
    P[i,0]*=_fx[i]
    P[i,2]*=_fz[i]
armm=np.abs(P[:,0])>0.36
# ---- normals follow the non-uniform scale via the inverse-transpose (diagonal)
_fy=np.ones(len(P)); _fy[armm]=1.20; _fz[armm]*=1.20
N=np.asarray(N,dtype=np.float64)
N[:,0]/=_fx; N[:,1]/=_fy; N[:,2]/=_fz
N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-9)
P[armm,1]=1.44+(P[armm,1]-1.44)*1.20
P[armm,2]=P[armm,2]*1.20
tor=(np.abs(P[:,0])<0.34)&(P[:,1]>1.38)&(P[:,1]<1.50)
print('proportions applied; torso half-width at shoulders %.3f'%P[tor,0].max())
hdm=JI[:,0]==name2slot['DEF-head']
HEAD_TOP=float(P[hdm,1].max()); HEAD_FRONT=float(P[hdm,2].max())
CHEST_Z=float(P[(np.abs(P[:,0])<0.16)&(P[:,1]>1.14)&(P[:,1]<1.38),2].max())
print('head top %.3f front %.3f | chest front %.3f'%(HEAD_TOP,HEAD_FRONT,CHEST_Z))

# ---- palette
TEAL=np.array([0.07,0.25,0.24],dtype=np.float32)
TEAL_D=np.array([0.05,0.17,0.16],dtype=np.float32)
YELL=np.array([0.97,0.76,0.13],dtype=np.float32)
BLACK=np.array([0.045,0.045,0.055],dtype=np.float32)
PURP=np.array([0.26,0.10,0.34],dtype=np.float32)
WHITE=np.array([0.94,0.94,0.92],dtype=np.float32)
SOLE=np.array([0.74,0.74,0.72],dtype=np.float32)

Y=P[:,1]; X=P[:,0]; Z=P[:,2]
VC=np.tile(TEAL,(len(P),1)).astype(np.float32)
VC[(Y<0.92)]=PURP                      # tights (hidden by the trousers)
VC[(Y<0.92)&(Y>0.15)]=BLACK            # long black trousers
VC[(Y<=0.15)]=WHITE                    # socks
VC[(Y<=0.045)]=SOLE                    # soles
VC[(Y>0.046)&(Y<0.074)]=np.array([0.10,0.10,0.12],dtype=np.float32)  # dark line between sole and shoe
gl=(np.abs(X)>0.60)&(Y>1.30)
VC[gl]=PURP                            # gloves
fa=(np.abs(X)>0.30)&(np.abs(X)<=0.60)&(Y>1.30)
VC[fa]=TEAL                            # forearms
VC[(Y>1.62)]=TEAL                      # head
VC=np.concatenate([VC,np.ones((len(VC),1),dtype=np.float32)],axis=1)

# ---- logo texture for the chest plate
LOGO_W,LOGO_H=512,300
lg=Image.new('RGB',(1200,600),(8,8,10))
d=ImageDraw.Draw(lg)
try:
    f=ImageFont.truetype('/downloads/work/kanz/fonts/Tajawal-Bold.ttf',320)
except Exception:
    f=ImageFont.load_default()
d.text((60,60),'كانز',font=f,fill=(255,205,58))
bb=d.textbbox((60,60),'كانز',font=f)
lg=lg.crop((bb[0]-6,bb[1]-6,bb[2]+6,bb[3]+6))
pad=18
canvas=Image.new('RGB',(lg.width+pad*2,lg.height+pad*2),(8,8,10))
canvas.paste(lg,(pad,pad))
sc=min(LOGO_W/canvas.width, LOGO_H/canvas.height)
nw,nh=max(1,int(canvas.width*sc)),max(1,int(canvas.height*sc))
canvas=canvas.resize((nw,nh),Image.LANCZOS)
out=Image.new('RGB',(LOGO_W,LOGO_H),(8,8,10))
out.paste(canvas,((LOGO_W-nw)//2,(LOGO_H-nh)//2))
d2=ImageDraw.Draw(out)
d2.rectangle([4,4,LOGO_W-5,LOGO_H-5],outline=(255,205,58),width=8)
out.resize((256,150),Image.LANCZOS).save('/tmp/kanz_logo.png')
_word=Image.new('L',(1200,600),0)
ImageDraw.Draw(_word).text((60,60),'كانز',font=f,fill=255)
_wb=_word.getbbox()
_word=_word.crop(_wb)
_word=ImageOps.fit(_word,(96,48),Image.LANCZOS)
_word.save('/tmp/kanz_word.png')
tw,th=nw,nh
print('logo texture',LOGO_W,LOGO_H,'text',tw,th)

# ---- glb assembly helpers
newbin=bytearray(rb)
def add_view(data):
    global newbin
    while len(newbin)%4: newbin.append(0)
    off=len(newbin); newbin.extend(data)
    rj['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':len(data)})
    return len(rj['bufferViews'])-1
def add_acc(arr,ctype,atype,minmax=False):
    a={'bufferView':add_view(arr.tobytes()),'componentType':ctype,'count':int(arr.shape[0]),'type':atype}
    if minmax:
        a['min']=[float(x) for x in arr.min(axis=0)]; a['max']=[float(x) for x in arr.max(axis=0)]
    rj['accessors'].append(a); return len(rj['accessors'])-1
prims=[]
def add_prim(verts,norms,uvs,jidx,wts,tris,mat,cols=None):
    prims.append({'attributes':{'POSITION':add_acc(verts.astype(np.float32),5126,'VEC3',True),
        'NORMAL':add_acc(norms.astype(np.float32),5126,'VEC3'),
        'TEXCOORD_0':add_acc(uvs.astype(np.float32),5126,'VEC2'),
        'JOINTS_0':add_acc(jidx.astype(np.uint16),5123,'VEC4'),
        'WEIGHTS_0':add_acc(wts.astype(np.float32),5126,'VEC4'),
        'COLOR_0':add_acc((cols if cols is not None else np.ones((len(verts),4))).astype(np.float32),5126,'VEC4')},
        'indices':add_acc(np.asarray(tris).reshape(-1).astype(np.uint32),5125,'SCALAR'),'material':mat,'mode':4})

def mat_flat(name,col,rough=0.55,metal=0.0,tex=None):
    pbr={'baseColorFactor':[1.0,1.0,1.0,1.0],'metallicFactor':metal,'roughnessFactor':rough}
    m={'name':name,'pbrMetallicRoughness':pbr,'doubleSided':False}
    if tex is not None:
        rj.setdefault('images',[]).append({'bufferView':add_view(tex),'mimeType':'image/png'})
        rj.setdefault('samplers',[]).append({'magFilter':9729,'minFilter':9987,'wrapS':33071,'wrapT':33071})
        rj.setdefault('textures',[]).append({'source':len(rj['images'])-1,'sampler':len(rj['samplers'])-1})
        pbr['baseColorTexture']={'index':len(rj['textures'])-1}
    rj['materials'].append(m)
    return len(rj['materials'])-1

m_body=mat_flat('M_Body',None,0.44)
m_helmet=mat_flat('M_Helmet',None,0.16)
m_cape=mat_flat('M_Cape',None,0.86)
rj['materials'][m_cape]['doubleSided']=True
rj['materials'][m_cape]['emissiveFactor']=[0.035,0.004,0.005]
m_plate=mat_flat('M_Plate',None,0.40,tex=open('/tmp/kanz_logo.png','rb').read())
m_yellow=mat_flat('M_Yellow',None,0.38)
_pl=rj['materials'][m_plate]
_pl['extensions']={'KHR_materials_unlit':{}}

NB=N.copy()
ln=np.linalg.norm(NB,axis=1); ln[ln<1e-6]=1.0
NB=NB/ln[:,None]
tri=IDX.reshape(-1,3)
_fa=np.cross(P[tri[:,1]]-P[tri[:,0]], P[tri[:,2]]-P[tri[:,0]])
NB[:]=0.0
for _k in range(3):
    np.add.at(NB, tri[:,_k], _fa)
ln=np.linalg.norm(NB,axis=1); ln[ln<1e-6]=1.0
NB=NB/ln[:,None]
# smooth the vertex normals so low-poly facets stop reading as patches
_e=np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]])
_deg=np.bincount(_e.ravel(),minlength=len(P)).astype(np.float64)
for _ in range(4):
    _acc=np.zeros((len(P),3)); np.add.at(_acc,_e[:,0],NB[_e[:,1]]); np.add.at(_acc,_e[:,1],NB[_e[:,0]])
    NB=0.45*NB+0.55*(_acc/np.maximum(_deg,1)[:,None])
NB/=np.maximum(np.linalg.norm(NB,axis=1)[:,None],1e-6)
# ---- baked form shading: multiply into vertex colours (fake AO + gradient)
shade=np.ones(len(P),dtype=np.float64)
shade*=1.0-0.26*np.clip(-NB[:,1],0.0,1.0)          # downward-facing surfaces sit in shade
for _cx in (-0.31,0.31):
    _d=np.sqrt(((np.abs(P[:,0])-_cx)**2)*2.2+((P[:,1]-1.335)**2)*3.2+(P[:,2]**2)*0.35)
    shade*=1.0-0.20*np.exp(-(_d/0.19)**2)           # armpit / under-shoulder cavity
_d=np.sqrt(((P[:,1]-1.50)**2)*6.0+(P[:,0]**2)*1.6+((P[:,2]-0.02)**2)*1.2)
shade*=1.0-0.18*np.exp(-(_d/0.19)**2)               # under the chin / neck shadow
_t=np.clip((P[:,1]-0.06)/1.70,0.0,1.0)
shade*=0.86+0.14*_t                                 # vertical falloff, darkest at the feet
# smooth the field over the mesh graph so it cannot read as blotches
for _ in range(10):
    _a2=np.zeros(len(P)); np.add.at(_a2,_e[:,0],shade[_e[:,1]]); np.add.at(_a2,_e[:,1],shade[_e[:,0]])
    shade=0.45*shade+0.55*(_a2/np.maximum(_deg,1))
VC[:,:3]=np.clip(VC[:,:3]*shade[:,None],0.0,1.0)
print('form shading: min %.2f max %.2f mean %.2f'%(shade.min(),shade.max(),shade.mean()))

# ---- split the body into one prim per colour region so shading uses real
# ---- materials instead of interpolated vertex colours (vertex colours caused
# ---- blotchy patches on curved areas)
_CLASSES=[
 ('M_Body',   TEAL),
 ('M_Pants',  BLACK),
 ('M_Socks',  WHITE),
 ('M_Sole',   SOLE),
 ('M_Glove',  PURP),
]
_vcls=np.zeros(len(P),dtype=np.int64)          # 0 M_Body
_vcls[(Y<0.92)]=4                              # PURP tights
_vcls[(Y<0.92)&(Y>0.15)]=1                     # BLACK trousers
_vcls[(Y<=0.15)]=2                             # WHITE socks/shoes
_vcls[(Y<=0.045)]=3                            # SOLE
_vcls[(np.abs(X)>0.60)&(Y>1.30)]=4             # PURP gloves
_tcls=_vcls[tri]
_maj=np.array([np.bincount(t,minlength=len(_CLASSES)).argmax() for t in _tcls])
# one continuous mesh: paint the region colours into vertex colours and smooth
# them over the mesh graph, so the borders between regions are gradients, not
# a sawtooth of triangles
_VCC=np.array([_CLASSES[int(c)][1] for c in _vcls],dtype=np.float64)
_adj=np.zeros((len(P),len(_CLASSES)))
for _ci in range(len(_CLASSES)):
    _adj[_vcls==_ci,_ci]=1.0
for _ in range(14):
    _a3=np.zeros_like(_adj); np.add.at(_a3,_e[:,0],_adj[_e[:,1]]); np.add.at(_a3,_e[:,1],_adj[_e[:,0]])
    _adj=0.40*_adj+0.60*(_a3/np.maximum(_deg,1)[:,None])
_s=0.001+_adj.sum(axis=1)
_VCC=np.zeros((len(P),3))
for _ci in range(len(_CLASSES)):
    _VCC+= (_adj[:,_ci]/_s)[:,None]*np.asarray(_CLASSES[_ci][1],dtype=np.float64)
_VCC=np.clip(_VCC,0.0,1.0)
def _s2l(c):
    c=np.asarray(c,dtype=np.float64)
    return np.where(c<=0.04045,c/12.92,((c+0.055)/1.055)**2.4)
_mi=mat_flat('M_Hero',None,0.92)
_rj_mat=rj['materials'][_mi]
_rj_mat['pbrMetallicRoughness']['baseColorFactor']=[1.0,1.0,1.0,1.0]
_rj_mat['pbrMetallicRoughness']['metallicFactor']=0.0
_VCC4=np.concatenate([_VCC,np.ones((len(P),1))],axis=1)
add_prim(P,NB,UV,JI,Ws,tri,_mi,_VCC4)
print('body: one mesh, vertex-colour regions')
print('body prim added')

# ---- one-bone part helper
def bone_w(n,bone):
    slot=name2slot[bone]
    j=np.zeros((n,4),dtype=np.uint16); j[:,0]=slot
    w=np.zeros((n,4),dtype=np.float32); w[:,0]=1.0
    return j,w

def sphere(center,rad,seg=18,rings=10,ymax=1.0):
    verts=[];norms=[];tris=[]
    for i in range(rings+1):
        th=(i/rings)*np.pi*0.62
        for j in range(seg):
            ph=(j/seg)*2*np.pi
            nx=np.sin(th)*np.cos(ph); ny=np.cos(th); nz=np.sin(th)*np.sin(ph)
            verts.append([center[0]+nx*rad[0],center[1]+ny*rad[1],center[2]+nz*rad[2]])
            norms.append([nx,ny,nz])
    for i in range(rings):
        for j in range(seg):
            a=i*seg+j; b=i*seg+(j+1)%seg; c=(i+1)*seg+j; e=(i+1)*seg+(j+1)%seg
            tris.append([a,c,b]); tris.append([b,c,e])
    return np.array(verts),np.array(norms),np.array(tris)

# helmet: dome over the skull + white band
HB=HEAD_TOP-0.118
hv,hn,ht=sphere((0.0,HB,0.012),(0.130,0.152,0.134),seg=20,rings=10)
hv[:,1]=np.maximum(hv[:,1],HB-0.002)
j,w=bone_w(len(hv),'DEF-head')
add_prim(hv,hn,np.zeros((len(hv),2)),j,w,ht,m_helmet,np.tile([0.07,0.25,0.24,1],(len(hv),1)))
band=[];bn=[];bt=[]
for k in range(24):
    a0=(k/24)*2*np.pi; a1=((k+1)/24)*2*np.pi
    for y in (HB-0.040,HB-0.002):
        for a in (a0,a1):
            band.append([0.0+np.cos(a)*0.128, y, 0.012+np.sin(a)*0.128])
            bn.append([np.cos(a),0.0,np.sin(a)])
for k in range(24):
    b0=k*4; b1=((k+1)%24)*4
    bt.append([b0,b0+2,b1]); bt.append([b1,b0+2,b1+2])
    bt.append([b0+1,b1+1,b0+3]); bt.append([b1+1,b1+3,b0+3])
bv=np.array(band); bnn=np.array(bn)
j,w=bone_w(len(bv),'DEF-head')
add_prim(bv,bnn,np.zeros((len(bv),2)),j,w,np.array(bt),m_helmet,np.tile([0.96,0.96,0.95,1],(len(bv),1)))
print('helmet prims added')
for ex in (-0.042,0.042):
    ev,en,et=sphere((ex,HB-0.088,HEAD_FRONT-0.004),(0.026,0.030,0.016),seg=18,rings=9)
    j,w=bone_w(len(ev),'DEF-head')
    add_prim(ev,en,np.zeros((len(ev),2)),j,w,et,m_helmet,np.tile([0.03,0.03,0.04,1],(len(ev),1)))
print('eyes added')

# cape: smooth-edged sheet that follows the body's own back surface
_bm=(P[:,2]<-0.02)&(P[:,1]>0.95)&(P[:,1]<1.50)&(np.abs(P[:,0])<0.32)
_bP=P[_bm]
print('cape ref verts %d'%len(_bP))
nu,nv=27,17
_y0,_y1=1.44,0.58
_cpts=[];_cnrm=[];_ccols=[]
for j in range(nv):
    v=j/float(nv-1)
    # wavy hem: the lower edge undulates instead of ending on a straight line
    y=_y0+(_y1-_y0)*v + 0.030*np.sin(4.4*np.pi*(0.5+0.5*0.0)+4.4*np.pi*0.0)*(v**2.2)*0.0
    W=0.145+0.185*v                # narrow at the shoulders, flaring to the hem
    for i in range(nu):
        t=-1.0+2.0*i/float(nu-1)
        x=W*t
        yy=y+0.030*np.sin(4.4*np.pi*(0.5+0.5*t))*(v**2.2)
        d=(x-_bP[:,0])**2+(yy-_bP[:,1])**2
        k=int(np.argmin(d))
        arc=0.080*(1.0-t*t)                       # centre bows away from the back
        lean=0.040+0.155*v                        # hem hangs further out than the top
        fold=0.024*np.sin(3.0*np.pi*t)*(v**1.3)   # vertical folds, deeper toward the hem
        fold+=0.010*np.sin(7.0*np.pi*t)*(v**1.6)
        z=float(_bP[k,2])-lean-arc-fold
        _cpts.append([x,yy,z])
        n=np.array([t*0.60,0.0,-1.0]); n/=np.linalg.norm(n)
        _cnrm.append(n)
        _shade=(0.44+0.74*(1.0-v))*(1.0-0.14*abs(t)**2)
        _ccols.append([0.46*_shade,0.055*_shade,0.065*_shade,1.0])
cv=np.array(_cpts,dtype=np.float64); cn=np.array(_cnrm,dtype=np.float64)
# rebuild cape normals from the folded sheet so the creases actually shade
_cn2=np.zeros_like(cv)
for _j in range(nv-1):
    for _i in range(nu-1):
        _a=_j*nu+_i; _b=_a+1; _c=_a+nu; _d=_c+1
        _fn2=np.cross(cv[_c]-cv[_a],cv[_b]-cv[_a])
        for _v2 in (_a,_b,_c,_d):
            _cn2[_v2]+=_fn2
_cn2/=-np.maximum(np.linalg.norm(_cn2,axis=1,keepdims=True),1e-9)
cn=_cn2
_ct=[]
for j in range(nv-1):
    for i in range(nu-1):
        a=j*nu+i; b=a+1; c=a+nu; d=c+1
        _ct.append([a,c,b]); _ct.append([b,c,d])
_jc,_wc=bone_w(len(cv),'DEF-spine.002')
ct=np.array(_ct,dtype=np.int64)
print('cape sheet verts %d tris %d'%(len(cv),len(ct)))
add_prim(cv,cn,np.zeros((len(cv),2)),_jc,_wc,ct,m_cape,np.array(_ccols))
print('cape prim added')

# chest: curved yellow panel + black logo plate on top
def panel(hx,y0,y1,zoff,mat,cols,flat=False):
    GX,GY=8,5
    vv=[];nn=[];uv=[];tt=[]
    for i in range(GY+1):
        ty=i/GY; y=y0+(y1-y0)*ty
        for j2 in range(GX+1):
            u=j2/GX; x=(u-0.5)*2*hx
            vv.append([x,y,CHEST_Z+zoff-(0.0 if flat else 0.85*x*x)])
            nn.append([0.9*x*2,0,1]); uv.append([u,1.0-ty])
    ln=np.array(nn); ln/=np.linalg.norm(ln,axis=1)[:,None]
    for i in range(GY):
        for j2 in range(GX):
            a=i*(GX+1)+j2; b=a+1; c=a+GX+1; d=c+1
            tt.append([a,b,c]); tt.append([b,d,c])
    vv=np.array(vv); uv=np.array(uv)
    jj,ww=bone_w(len(vv),'DEF-spine.002')
    add_prim(vv,ln,uv,jj,ww,np.array(tt),mat,np.tile(cols,(len(vv),1)))
panel(0.158,1.140,1.418,0.030,m_yellow,[0.98,0.78,0.10,1])
panel(0.144,1.160,1.398,0.038,m_plate,[0.02,0.02,0.03,1])
_m=Image.open('/tmp/kanz_word.png').convert('L')
_mw,_mh=_m.size
_pw=0.256; _ph=0.132
_cx0=CHEST_Z+0.0425
_wv=[];_wn=[];_wt=[]
for _iy in range(_mh):
    for _ix in range(_mw):
        if _m.getpixel((_ix,_iy))<110: continue
        x0=-_pw/2+_pw*_ix/_mw; x1=-_pw/2+_pw*(_ix+1)/_mw
        y1=1.213+_ph*(1-_iy/_mh); y0=1.213+_ph*(1-(_iy+1)/_mh)
        b=len(_wv)
        _z0=_cx0-0.85*x0*x0; _z1=_cx0-0.85*x1*x1
        _wv += [[x0,y0,_z0],[x1,y0,_z1],[x1,y1,_z1],[x0,y1,_z0]]
        _wn += [[0,0,1]]*4
        _wt += [[b,b+1,b+2],[b,b+2,b+3]]
_wv=np.array(_wv); _wn=np.array(_wn); _wt=np.array(_wt)
_jw,_ww=bone_w(len(_wv),'DEF-spine.002')
add_prim(_wv,_wn,np.zeros((len(_wv),2)),_jw,_ww,_wt,m_yellow,np.tile([1.0,0.80,0.10,1],(len(_wv),1)))
print('word quads',len(_wv)//4)
print('plate prim added')


# ---- shoes: white uppers + light soles, measured from the foot verts
def box(cx,cy,cz,sx,sy,sz):
    v=np.array([[cx-sx,cy-sy,cz-sz],[cx+sx,cy-sy,cz-sz],[cx+sx,cy-sy,cz+sz],[cx-sx,cy-sy,cz+sz],
                [cx-sx,cy+sy,cz-sz],[cx+sx,cy+sy,cz-sz],[cx+sx,cy+sy,cz+sz],[cx-sx,cy+sy,cz+sz]],dtype=np.float64)
    n=v-np.array([cx,cy,cz],dtype=np.float64)
    n=n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-6)
    t=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[3,7,6],[3,6,2],[1,2,6],[1,6,5],[0,4,7],[0,7,3]])
    return v,n,t
for fb in ():  # shoe boxes off: painted white feet read better than oversized boxes
    slot=name2slot[fb]
    fm=(JI[:,0]==slot)
    if fm.sum()<10:
        print('no foot verts for',fb); continue
    fx0,fx1=P[fm,0].min(),P[fm,0].max()
    fy0,fy1=P[fm,1].min(),P[fm,1].max()
    fz0,fz1=P[fm,2].min(),P[fm,2].max()
    cx=(fx0+fx1)/2; cz=(fz0+fz1)/2
    sx=(fx1-fx0)/2+0.012; sz=(fz1-fz0)/2+0.012
    # upper
    v,n,t=box(cx,fy0+0.052,cz,sx,0.045,sz)
    j,w=bone_w(len(v),fb)
    add_prim(v,n,np.zeros((len(v),2)),j,w,t,m_helmet,np.tile([0.95,0.95,0.93,1],(len(v),1)))
    # sole
    v,n,t=box(cx,fy0+0.014,cz,sx*1.03,0.016,sz*1.02)
    j,w=bone_w(len(v),fb)
    add_prim(v,n,np.zeros((len(v),2)),j,w,t,m_helmet,np.tile([0.72,0.72,0.70,1],(len(v),1)))
    print('shoe',fb,'bbox x %.2f..%.2f y %.2f..%.2f z %.2f..%.2f'%(fx0,fx1,fy0,fy1,fz0,fz1))

mesh={'name':'Mascot','primitives':prims}
rj['meshes'].append(mesh); midx=len(rj['meshes'])-1
man=[i for i,n in enumerate(nodes) if n.get('name')=='Mannequin'][0]
rj['nodes'][man]['mesh']=midx
rj['buffers']=[{'byteLength':len(newbin)}]
jb=json.dumps(rj,separators=(',',':')).encode()
while len(jb)%4: jb+=b' '
while len(newbin)%4: newbin.append(0)
out=b'glTF'+struct.pack('<II',2,12+8+len(jb)+8+len(newbin))+struct.pack('<I',len(jb))+b'JSON'+jb+struct.pack('<I',len(newbin))+b'BIN\x00'+bytes(newbin)
open('models/char/mascot.glb','wb').write(out)
print('WROTE mascot.glb',len(out),'bytes prims',len(prims))
