import sys; from film5b import *
ts=[float(x) for x in sys.argv[2].split(',')]; cols=4; rows=(len(ts)+cols-1)//cols; o=Image.new('RGB',(cols*640,rows*360),'white')
for i,t in enumerate(ts): o.paste(programme(t).resize((640,360),Image.LANCZOS),((i%cols)*640,(i//cols)*360))
o.save(f'{S}/t_{sys.argv[1]}.jpg',quality=88)
