import sys; from film3 import *
name=sys.argv[1]; n=int(sys.argv[2]); fn,t0,t1=SEGS[name]; cols=4; rows=(n+cols-1)//cols; o=Image.new('RGB',(cols*640,rows*360),'white')
ts=[float(x) for x in sys.argv[3].split(',')] if len(sys.argv)>3 else [t0+(i+.5)/n*(t1-t0) for i in range(n)]
for i,t in enumerate(ts): o.paste(fn(t).resize((640,360),Image.LANCZOS),((i%cols)*640,(i//cols)*360))
o.save(f'{S}/t_{name}.jpg',quality=88); print(name,[round(t,1) for t in ts])
