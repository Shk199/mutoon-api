import json,struct,numpy as np,sys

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
    arr=np.frombuffer(b,dtype=dt,count=n,offset=start).astype(np.float32 if dt==np.float32 else np.uint32)
    return arr.reshape(a['count'],nc) if nc>1 else arr

rj,rb=read_glb('models/char/runner.glb')
mj,mb=read_glb('/home/sandbox/assets/char/mint-a-pose-male.glb')

# ---- global rest transforms of runner skeleton
def q2m(q):
    x,y,z,w=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]],dtype=np.float64)
nodes=rj['nodes']
glob={}
def walk(idx,pR,pT):
    n=nodes[idx]
    t=np.array(n.get('translation',[0,0,0]),dtype=np.float64)
    r=n.get('rotation',[0,0,0,1]); s=np.array(n.get('scale',[1,1,1]),dtype=np.float64)
    R=pR@q2m(r); T=pT+pR@(t*s)
    glob[idx]=(T,R)
    for c in n.get('children',[]): walk(c,R,T)
I=np.eye(3)
for root in rj['scenes'][rj.get('scene',0)]['nodes']: walk(root,I,np.zeros(3))
joints=rj['skins'][0]['joints']
jname={x:nodes[x].get('name') for x in joints}
name2slot={nodes[x].get('name'):k for k,x in enumerate(joints)}
pos={nodes[x].get('name'):glob[x][0] for x in joints}
# children origins per bone
kids={}
for i,n in enumerate(nodes):
    for c in n.get('children',[]):
        kids.setdefault(n.get('name'),[]).append(nodes[c].get('name'))

# ---- mint mesh
prim=mj['meshes'][0]['primitives'][0]
P=acc(mj,mb,prim['attributes']['POSITION']).astype(np.float64)
N=acc(mj,mb,prim['attributes']['NORMAL']).astype(np.float64)
UV=acc(mj,mb,prim['attributes']['TEXCOORD_0']).astype(np.float64)
IDX=acc(mj,mb,prim['indices']).astype(np.int64)
# scale + place feet at 0
H=1.829177975654602
h=P[:,1].max()-P[:,1].min()
s=H/h
P=P*s
P[:,1]-=P[:,1].min()
print('mint scale %.4f height %.3f'%(s,P[:,1].max()))

# ---- A-pose skeleton: rotate arm chains down to match mesh
armL=['DEF-upper_arm.L','DEF-forearm.L','DEF-hand.L']
armR=['DEF-upper_arm.R','DEF-forearm.R','DEF-hand.R']
shL=pos['DEF-upper_arm.L'].copy(); shR=pos['DEF-upper_arm.R'].copy()
# estimate A-pose angle from mesh: arm tip verts on +X side above y 0.7
m=(P[:,0]>0.25)&(P[:,1]>0.75)
tip=P[m]
# farthest from shoulder
d=np.linalg.norm(tip-shL,axis=1)
t=tip[np.argmax(d)]
ang=float(np.arctan2(shL[1]-t[1],t[0]-shL[0]))
print('A-pose angle deg %.1f (tip %s)'%(np.degrees(ang),np.round(t,3)))
apose={}
for n_,p_ in pos.items():
    apose[n_]=p_.copy()
def rot_about(p,piv,a):
    c,sn=np.cos(a),np.sin(a)
    v=p-piv
    return piv+np.array([v[0]*c-v[1]*sn, v[0]*sn+v[1]*c, v[2]])
for nm in pos:
    for side,sh in (('.L',shL),('.R',shR)):
        if nm.endswith(side) and (('arm' in nm) or ('hand' in nm) or ('f_' in nm) or ('thumb' in nm)):
            apose[nm]=rot_about(pos[nm],sh,-ang if side=='.L' else ang)
# segments from apose positions
segs=[]
order=[nodes[x].get('name') for x in joints]
for nm in order:
    o=apose[nm]; ch=[apose[c] for c in kids.get(nm,[]) if c in apose]
    if ch:
        for c in ch: segs.append((nm,o,c))
    else:
        # leaf: short stub toward parent dir
        par=[p for p,cs in kids.items() if nm in cs]
        if par and par[0] in apose:
            dvec=o-apose[par[0]]; L=np.linalg.norm(dvec)
            if L<1e-6: dvec=np.array([0,0.05,0.0]); L=0.05
            segs.append((nm,o,o+dvec/L*0.06))
        else:
            segs.append((nm,o,o+np.array([0,0.06,0])))
print('segments',len(segs))

# ---- weights
K=4
n=len(P)
D=np.empty((n,len(segs)),dtype=np.float64)
for k,(nm,a,b) in enumerate(segs):
    ab=b-a; L2=float(ab@ab)
    if L2<1e-9: L2=1e-9
    t=np.clip(((P-a)@ab)/L2,0,1)
    proj=a+np.outer(t,ab)
    D[:,k]=np.linalg.norm(P-proj,axis=1)
W=1.0/np.maximum(D,0.004)**4
idx=np.argsort(-W,axis=1)[:,:K]
Ws=np.take_along_axis(W,idx,axis=1)
Ws/=Ws.sum(axis=1,keepdims=True)
jn=np.array([name2slot[segs[k][0]] for k in range(len(segs))])
JI=jn[idx]
print('weights done; zero-weight verts',int((Ws.sum(axis=1)<0.5).sum()))

# ---- rotate arm verts to T-pose (blend by arm weight)
armbones=set(armL+armR)
armcol=np.array([segs[k][0] in armbones or ('f_' in segs[k][0]) or ('thumb' in segs[k][0]) for k in range(len(segs))])
f=(Ws*armcol[idx]).sum(axis=1)
left=P[:,0]>0
out=P.copy()
for side,mask,piv,sign in ((True,left&(f>0.001),shL,1.0),(False,(~left)&(f>0.001),shR,-1.0)):
    a=ang*f[mask]*sign
    v=P[mask]-piv
    c=np.cos(a); sn=np.sin(a)
    out[mask,0]=piv[0]+v[:,0]*c-v[:,1]*sn
    out[mask,1]=piv[1]+v[:,0]*sn+v[:,1]*c
    out[mask,2]=v[:,2]+piv[2]
P=out
dom=np.array([segs[k][0] for k in idx[:,0]])

# =====================================================================
# KANZ mascot: cartoon proportions, flat palette, helmet, cape, plate
# =====================================================================
from PIL import Image, ImageDraw, ImageFont

# ---- cartoon proportions (lateral / depth profile by height)
XS=[(0.00,1.00),(0.78,1.00),(0.92,0.84),(1.10,0.86),(1.26,1.10),(1.40,1.21),(1.52,1.16),(1.60,1.02),(1.68,1.16),(1.83,1.14)]
ZS=[(0.00,1.00),(0.92,0.96),(1.10,0.98),(1.30,1.13),(1.45,1.14),(1.58,1.03),(1.83,1.10)]
def prof(y,pts):
    if y<=pts[0][0]: return pts[0][1]
    for i in range(len(pts)-1):
        y0,v0=pts[i]; y1,v1=pts[i+1]
        if y<=y1:
            t=(y-y0)/max(y1-y0,1e-6)
            return v0+(v1-v0)*t
    return pts[-1][1]
for i in range(len(P)):
    y=P[i,1]
    P[i,0]*=prof(y,XS); P[i,2]*=prof(y,ZS)
print('proportions applied; shoulder width %.3f'%(P[(P[:,1]>1.40)&(P[:,1]<1.50),0].max()*2))

# ---- palette
TEAL=np.array([0.09,0.66,0.60],dtype=np.float32)
TEAL_D=np.array([0.06,0.52,0.49],dtype=np.float32)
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
gl=(np.abs(X)>0.52)&(Y>1.30)
VC[gl]=PURP                            # gloves
fa=(np.abs(X)>0.30)&(np.abs(X)<=0.52)&(Y>1.30)
VC[fa]=TEAL                            # forearms
chest=(Y>1.02)&(Y<1.42)&(np.abs(X)<0.24)&(Z>0.02)
VC[chest]=YELL                         # chest panel
VC[(Y>1.62)]=TEAL                      # head
VC=np.concatenate([VC,np.ones((len(VC),1),dtype=np.float32)],axis=1)

# ---- logo texture for the chest plate
LOGO_W,LOGO_H=512,256
lg=Image.new('RGB',(LOGO_W,LOGO_H),(10,10,12))
d=ImageDraw.Draw(lg)
try:
    f=ImageFont.truetype('/downloads/work/kanz/fonts/Tajawal-Bold.ttf',150)
except Exception:
    f=ImageFont.load_default()
tw,th=d.textsize('كانز',font=f)
d.text(((LOGO_W-tw)//2,(LOGO_H-th)//2-6),'كانز',font=f,fill=(255,214,42))
d.rectangle([6,6,LOGO_W-7,LOGO_H-7],outline=(255,214,42),width=4)
lg.save('/tmp/kanz_logo.png')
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
        rj.setdefault('textures',[]).append({'source':len(rj['images'])-1})
        pbr['baseColorTexture']={'index':len(rj['textures'])-1}
    rj['materials'].append(m)
    return len(rj['materials'])-1

m_body=mat_flat('M_Body',None,0.52)
m_helmet=mat_flat('M_Helmet',None,0.22)
m_cape=mat_flat('M_Cape',None,0.75)
m_plate=mat_flat('M_Plate',None,0.40,tex=open('/tmp/kanz_logo.png','rb').read())

NB=N.copy()
flip=np.einsum('ij,ij->i',NB,DIR)<0
NB[flip]=-NB[flip]
add_prim(P,NB,UV,JI,Ws,tri,m_body,VC)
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
hv,hn,ht=sphere((0.0,1.735,0.015),(0.135,0.155,0.135),seg=20,rings=10)
hv[:,1]=np.maximum(hv[:,1],1.735-0.005)
j,w=bone_w(len(hv),'DEF-head')
add_prim(hv,hn,np.zeros((len(hv),2)),j,w,ht,m_helmet,np.tile([1,1,1,1],(len(hv),1)))
band=[];bn=[];bt=[]
for k in range(24):
    a0=(k/24)*2*np.pi; a1=((k+1)/24)*2*np.pi
    for y in (1.676,1.706):
        for a in (a0,a1):
            band.append([0.0+np.cos(a)*0.138, y, 0.015+np.sin(a)*0.138])
            bn.append([np.cos(a),0.0,np.sin(a)])
for k in range(24):
    b0=k*4; b1=((k+1)%24)*4
    bt.append([b0,b0+2,b1]); bt.append([b1,b0+2,b1+2])
    bt.append([b0+1,b1+1,b0+3]); bt.append([b1+1,b1+3,b0+3])
bv=np.array(band); bnn=np.array(bn)
j,w=bone_w(len(bv),'DEF-head')
add_prim(bv,bnn,np.zeros((len(bv),2)),j,w,np.array(bt),m_helmet,np.tile([0.96,0.96,0.95,1],(len(bv),1)))
print('helmet prims added')

# cape: curved sheet behind the shoulders
CW=6; CH=6
cv=[];cn=[];ct=[]
for i in range(CH+1):
    t=i/CH
    y=1.50-0.62*t
    for j2 in range(CW+1):
        u=j2/CW
        x=(u-0.5)*0.46*(1.0+0.45*t)
        z=-0.14-0.16*t-0.05*np.sin(u*np.pi)
        cv.append([x,y,z]); cn.append([0,0,-1])
for i in range(CH):
    for j2 in range(CW):
        a=i*(CW+1)+j2; b=a+1; c=a+CW+1; d=c+1
        ct.append([a,b,c]); ct.append([b,d,c])
cv=np.array(cv); cn=np.array(cn)
jc=np.zeros((len(cv),4),dtype=np.uint16); wc=np.zeros((len(cv),4),dtype=np.float32)
for i2 in range(len(cv)):
    t=i2//(CW+1)/CH
    if t<0.5:
        jc[i2,0]=name2slot['DEF-spine.003']; wc[i2,0]=1.0-t*0.6; wc[i2,1]=t*0.6; jc[i2,1]=name2slot['DEF-spine.002']
    else:
        jc[i2,0]=name2slot['DEF-spine.002']; wc[i2,0]=0.7; wc[i2,1]=0.3; jc[i2,1]=name2slot['DEF-spine.001']
add_prim(cv,cn,np.zeros((len(cv),2)),jc,wc,np.array(ct),m_cape,np.tile([0.95,0.36,0.30,1],(len(cv),1)))
print('cape prim added')

# chest plate: raised quad with the كانز logo
px0,px1,py0,py1,pz=0.115,0.115,1.14,1.40,0.152
pv=np.array([[-px0,py0,pz],[px0,py0,pz],[px0,py1,pz],[-px0,py1,pz]],dtype=np.float64)
pn=np.tile([0,0,1],(4,1)).astype(np.float64)
puv=np.array([[0,1],[1,1],[1,0],[0,0]],dtype=np.float64)
pt=np.array([[0,1,2],[0,2,3]])
j,w=bone_w(4,'DEF-spine.002')
add_prim(pv,pn,puv,j,w,pt,m_plate,np.tile([1,1,1,1],(4,1)))
print('plate prim added')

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
