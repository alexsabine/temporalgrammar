# The author's two framed prints of a London panorama, photographed through glass: cropped to the plate, glare divided out, the engraved line restored, re-tinted as ink on warm paper.
import numpy as np, cv2
I='/tmp/claude-0/-home-user/1edd5cc0-6987-5771-b57b-68d2ef3dbc39/images/'
def clean(name,quad,w,h,side='L'):
    im=cv2.imread(I+name); M=cv2.getPerspectiveTransform(np.float32(quad),np.float32([(0,0),(w,0),(w,h),(0,h)])); im=cv2.warpPerspective(im,M,(w,h),flags=cv2.INTER_CUBIC)
    g=im.astype(np.float32).min(2)                                   # the darkest channel: blue sky in the reflection lifts blue, so the minimum sees the ink best
    def flat(k,sg):
        bg=cv2.morphologyEx(g,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))); bg=cv2.GaussianBlur(bg,(0,0),sg); return 1-np.clip(g/np.maximum(bg,1),0,1)
    fine=flat(9,2.5); coarse=flat(27,7)                              # fine keeps only thin sharp lines (the engraving); coarse keeps tone as well, and with it the soft edges of reflections
    dens=cv2.GaussianBlur((fine>.10).astype(np.float32),(0,0),9); mask=np.clip((dens-.10)/.16,0,1)                  # where engraved line is dense, trust the coarse tone; elsewhere (sky, margins) only the thin line
    ink=np.maximum(fine*1.5,coarse*mask); loc=cv2.GaussianBlur(cv2.dilate(ink,np.ones((41,41),np.uint8)),(0,0),25); gain=np.clip(.5/np.maximum(loc,.1),1.,2.4)*mask+(1-mask); ink=np.clip(ink*gain,0,1)
    ink=np.clip((ink-.09)/.5,0,1)**.85
    sparse=(mask<.5).astype(np.uint8); binv=((ink>.22)&(sparse>0)).astype(np.uint8); n,lab,st,_=cv2.connectedComponentsWithStats(binv,8); kill=np.zeros(n,bool)       # in the empty parts of the sheet, a long thin stroke is the edge of a reflection, not engraving
    for i in range(1,n):
        x,y,w_,h_,ar=st[i]
        if max(w_,h_)>30 or ar>150: kill[i]=True
    ghost=cv2.dilate(kill[lab].astype(np.uint8),np.ones((5,5),np.uint8)).astype(np.float32); ghost=cv2.GaussianBlur(ghost,(0,0),2); ink=ink*(1-np.clip(ghost*1.8,0,1)*(1-mask*.6)); ink=np.where(mask<.12,np.clip((ink-.25)/.75,0,1),ink)          # in the emptiest parts keep only firm strokes
    edge=np.ones_like(ink); m=46; ramp=np.linspace(0,1,m); edge[:,:m]*=ramp[None,:]; edge[:,-m:]*=ramp[::-1][None,:] if False else 1; edge[:m,:]*=ramp[:,None]; edge[-m//2:,:]*=np.linspace(1,0,m//2)[:,None]
    if side=='L': pass
    else: edge=edge[:,::-1] if False else edge
    return ink*edge if side=='L' else ink*np.maximum(edge,np.tile((np.arange(w)>m)[None,:],(h,1)))*np.tile(np.clip((w-np.arange(w))/m,0,1)[None,:],(h,1))
def tint(ink):
    paper=np.array([236,226,200],np.float32); dark=np.array([34,30,26],np.float32); out=paper[None,None,:]*(1-ink[:,:,None])+dark[None,None,:]*ink[:,:,None]; return out.clip(0,255).astype(np.uint8)[:,:,::-1]
if __name__=='__main__':
    L=clean('12.jpg',[(170,95),(1832,100),(1815,1378),(172,1380)],1660,1280); R=clean('13.jpg',[(205,128),(1768,118),(1760,1352),(222,1358)],1660,1280,'R')
    cv2.imwrite('london_L.png',tint(L)); cv2.imwrite('london_R.png',tint(R)); pano=np.concatenate([L,R],1); cv2.imwrite('london_pano.png',tint(pano)); cv2.imwrite('t_lon.jpg',cv2.resize(tint(pano),(1660,640)),[cv2.IMWRITE_JPEG_QUALITY,88])
    cv2.imwrite('t_lonA.jpg',tint(L)[100:800,0:1100],[cv2.IMWRITE_JPEG_QUALITY,90]); cv2.imwrite('t_lonB.jpg',tint(R)[0:700,0:1100],[cv2.IMWRITE_JPEG_QUALITY,90])
