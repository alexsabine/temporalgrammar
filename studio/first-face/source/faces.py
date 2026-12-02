# Real faces: Face Research Lab London Set (DeBruine & Jones 2017, CC BY 4.0, doi 10.6084/m9.figshare.5047666). Shape-and-texture morphing from the set's 189-point templates.
import numpy as np, cv2, os, csv, glob
from scipy.spatial import Delaunay
DB='/tmp/claude-0/-home-user/1edd5cc0-6987-5771-b57b-68d2ef3dbc39/scratchpad/facedb/'; Z=512; SC=Z/1350; CACHE=os.path.dirname(os.path.abspath(__file__))+'/facecache.npz'
def tem(p):
    L=open(p).read().split('\n'); n=int(L[0]); return np.array([[float(v) for v in L[1+i].split()[:2]] for i in range(n)])*SC
EDGE=np.array([(0,0),(Z/2,0),(Z-1,0),(Z-1,Z/2),(Z-1,Z-1),(Z/2,Z-1),(0,Z-1),(0,Z/2)],float)
def full(p): return np.concatenate([p,EDGE])
_GX,_GY=np.meshgrid(np.arange(Z,dtype=np.float32),np.arange(Z,dtype=np.float32))
def warp(img,src,dst,tri):
    """Piecewise-affine warp: every output pixel is given one source position, then the image is sampled once."""
    src=full(src).astype(np.float32); dst=full(dst).astype(np.float32); mx=_GX.copy(); my=_GY.copy()
    for t in tri:
        s=src[t]; d=dst[t]
        c2=lambda u,v: u[0]*v[1]-u[1]*v[0]
        if abs(c2(d[1]-d[0],d[2]-d[0]))<.5 or abs(c2(s[1]-s[0],s[2]-s[0]))<.05: continue
        x,y,w,h=cv2.boundingRect(d); x=max(0,x-1); y=max(0,y-1); w=min(Z-x,w+2); h=min(Z-y,h+2)
        if w<=0 or h<=0: continue
        M=cv2.getAffineTransform(d,s); mask=np.zeros((h,w),np.uint8); cv2.fillConvexPoly(mask,np.int32(np.round(d-np.float32([x,y]))),1); mm=mask.astype(bool)
        gx=_GX[y:y+h,x:x+w]; gy=_GY[y:y+h,x:x+w]; mx[y:y+h,x:x+w][mm]=(M[0,0]*gx+M[0,1]*gy+M[0,2])[mm]; my[y:y+h,x:x+w][mm]=(M[1,0]*gx+M[1,1]*gy+M[1,2])[mm]
    return cv2.remap(img,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
def build():
    info={r['face_id']:r for r in csv.DictReader(open(DB+'london_faces_info.csv'))}; ids=[]; P=[]; I=[]; PS=[]; IS=[]
    for f in sorted(glob.glob(DB+'neutral/neutral_front/*.jpg')):
        k=os.path.basename(f)[:3]; fs=glob.glob(DB+f'smiling/smiling_front/{k}_*.jpg')
        if not fs or not os.path.exists(f[:-4]+'.tem'): continue
        ids.append(k); P.append(tem(f[:-4]+'.tem')); PS.append(tem(f[:-4]+'.tem')); I.append(cv2.resize(cv2.imread(f),(Z,Z),interpolation=cv2.INTER_AREA)[:,:,::-1]); IS.append(cv2.resize(cv2.imread(fs[0]),(Z,Z),interpolation=cv2.INTER_AREA)[:,:,::-1])
    P=np.array(P); PS=np.array(PS); mean=P.mean(0); tri=Delaunay(full(mean)).simplices
    T=np.array([warp(np.ascontiguousarray(im).astype(np.float32),p,mean,tri) for im,p in zip(I,P)]).astype(np.uint8); TS=np.array([warp(np.ascontiguousarray(im).astype(np.float32),p,mean,tri) for im,p in zip(IS,PS)]).astype(np.uint8)
    np.savez_compressed(CACHE,ids=np.array(ids),P=P,PS=PS,mean=mean,tri=tri,T=T,TS=TS,eth=np.array([info[k]['face_eth'] for k in ids]),gen=np.array([info[k]['face_gender'] for k in ids]),age=np.array([int(info[k]['face_age'] or 0) for k in ids]))
_D=None
def db():
    global _D
    if _D is None:
        if not os.path.exists(CACHE): build()
        z=np.load(CACHE); _D={k:z[k] for k in z.files}; _D['Tf']=None
    return _D
_M=None
def meanmask():
    global _M
    if _M is None:
        d=db(); hull=cv2.convexHull(np.float32(d['mean'])).astype(np.int32); m=np.zeros((Z,Z),np.float32); cv2.fillConvexPoly(m,hull,1.0); m=cv2.erode(m,np.ones((3,3),np.uint8),iterations=15); cx=d['mean'][:,0].mean()
        m*=np.clip(1.25-np.abs(_GX-cx)/(.5*(d['mean'][:,0].max()-d['mean'][:,0].min()))*1.0,0,1)**.0; _M=np.clip(cv2.GaussianBlur(m,(0,0),9)*1.0,0,1)
    return _M
def cutout(tex,shape,size,bg=(9,16,22),gain=1.22):
    """The face alone, on the screen's dark ground, cropped to the face: returns size x size uint8 RGB."""
    d=db(); r=render(tex,shape); m=warp(meanmask(),d['mean'],shape,d['tri'])[:,:,None]; r=255*(1-np.exp(-r*gain/255*1.55))/(1-np.exp(-1.55*gain))*1.0; out=np.clip(r,0,255)*m+np.array(bg,np.float32)*(1-m)
    cx=(shape[:,0].min()+shape[:,0].max())/2; cy=(shape[:,1].min()+shape[:,1].max())/2; h=max(shape[:,0].max()-shape[:,0].min(),shape[:,1].max()-shape[:,1].min())*.56; x0,y0,x1,y1=[int(round(v)) for v in (cx-h,cy-h,cx+h,cy+h)]
    pad=cv2.copyMakeBorder(out,Z,Z,Z,Z,cv2.BORDER_CONSTANT,value=bg); crop=pad[y0+Z:y1+Z,x0+Z:x1+Z]; return cv2.resize(crop,(size,size),interpolation=cv2.INTER_AREA if size<crop.shape[0] else cv2.INTER_CUBIC).clip(0,255).astype(np.uint8)
def render(tex,shape):
    """tex: float image in the mean shape; shape: 189 landmarks. Returns the face drawn in that shape (512x512 float RGB)."""
    d=db(); return warp(np.ascontiguousarray(tex,dtype=np.float32),d['mean'],shape,d['tri'])
def person(i,smile=0.):
    smile=float(np.clip((smile-.5)*5+.5,0,1)); smile=smile*smile*(3-2*smile)      # the smiling pictures have no templates, so pass quickly between the two
    d=db(); return (1-smile)*d['T'][i].astype(np.float32)+smile*d['TS'][i].astype(np.float32), (1-smile)*d['P'][i]+smile*d['PS'][i]
def mix(items):
    """items: list of (weight, index, smile). Weighted blend of people in shape and texture."""
    w=np.array([a for a,_,_ in items],float); w/=w.sum(); tex=0; shp=0
    for ww,(a,i,s) in zip(w,items): t,p=person(i,s); tex=tex+ww*t; shp=shp+ww*p
    return tex,shp
if __name__=='__main__':
    d=db(); n=len(d['ids']); print(n,'people'); import collections; print(collections.Counter(d['eth'].tolist()),collections.Counter(d['gen'].tolist()),d['age'].min(),d['age'].max())
    from PIL import Image
    sheet=Image.new('RGB',(13*128,8*128))
    for i in range(min(n,104)): t,p=person(i); sheet.paste(Image.fromarray(render(t,p).clip(0,255).astype(np.uint8)).resize((128,128)),((i%13)*128,(i//13)*128))
    sheet.save('faces_sheet.jpg',quality=85)
    avg=mix([(1,i,0) for i in range(n)]); a,b=person(0),person(40); row=[render(*avg)]
    for u in (0,.33,.66,1): row.append(render((1-u)*a[0]+u*b[0],(1-u)*a[1]+u*b[1]))
    t0,p0=person(0); row.append(render(*person(0,1.))); row.append(render(avg[0]+1.6*(t0-avg[0]),avg[1]+1.6*(p0-avg[1])))
    Image.fromarray(np.concatenate(row,1).clip(0,255).astype(np.uint8)).resize((len(row)*256,256)).save('faces_test.jpg',quality=90)
