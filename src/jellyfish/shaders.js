/* ---------- shaders ---------- */
const GL_COMMON = `
uniform float uTime,uTm,uDepth0,uSunFrac,uX,uLayer,uB,uUp;
uniform vec3 uCam,uSun,uE0,uKd,uC,uGlowP,uGlowC,uLampC,uSky,uSunAir,uSunC,uBio;
uniform vec2 uWxz;
const float PI=3.14159265;
float hash11(float p){p=fract(p*.1031);p*=p+33.33;p*=p+p;return fract(p);}
float hash21(vec2 p){vec3 p3=fract(vec3(p.xyx)*.1031);p3+=dot(p3,p3.yzx+33.33);return fract((p3.x+p3.y)*p3.z);}
vec2 hash22(vec2 p){vec3 p3=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));p3+=dot(p3,p3.yzx+33.33);return fract((p3.xx+p3.yz)*p3.zy);}
float vnoise(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(hash21(i),hash21(i+vec2(1,0)),f.x),mix(hash21(i+vec2(0,1)),hash21(i+vec2(1,1)),f.x),f.y);}
float fbm(vec2 p){float a=.5,s=0.;for(int i=0;i<4;i++){s+=a*vnoise(p);p=p*2.03+7.1;a*=.5;}return s;}
float depthOf(vec3 p){return max(0.,uDepth0-p.y);}
vec3 Ed(float z){return uE0*exp(-uKd*z);}
float hg(float mu,float g){return (1.-g*g)/(4.*PI*pow(1.+g*g-2.*g*mu,1.5));}
/* light focused by a wavy surface: a ray through the surface at x lands at x + d grad h, so the brightness is 1/|det(I + d H)|, H the Hessian of the surface height */
float caust(vec2 x,float d){
  float hxx=0.,hxy=0.,hyy=0.;
  for(int i=0;i<6;i++){float fi=float(i);float an=fi*2.399+.6;float kk=3.2+2.1*fi;vec2 k=vec2(cos(an),sin(an))*kk;float a=.030/(1.+1.3*fi);
    float s=a*sin(dot(k,x)+uTime*(.55+.22*fi)*sqrt(kk)+fi*1.7);hxx-=s*k.x*k.x;hxy-=s*k.x*k.y;hyy-=s*k.y*k.y;}
  float det=(1.+d*hxx)*(1.+d*hyy)-d*d*hxy*hxy;
  return min(.62/(abs(det)+.16),4.5);
}
vec2 waveGrad(vec2 x){vec2 g=vec2(0.);for(int i=0;i<6;i++){float fi=float(i);float an=fi*2.399+.6;float kk=3.2+2.1*fi;vec2 k=vec2(cos(an),sin(an))*kk;float a=.030/(1.+1.3*fi);g+=a*k*cos(dot(k,x)+uTime*(.55+.22*fi)*sqrt(kk)+fi*1.7);}
  g+=.035*vec2(cos(x.x*.7+uTime*.6),cos(x.y*.55+x.x*.2+uTime*.45));
  for(int i=0;i<4;i++){float fi=float(i);float an=fi*1.9+2.2;float kk=19.+9.*fi;vec2 k=vec2(cos(an),sin(an))*kk;g+=(.055/kk)*k*cos(dot(k,x)+uTime*(1.6+.5*fi)+fi*4.1)*.9;}return g;}
float causticAt(vec3 p){float z=depthOf(p);vec2 uv=p.xz+uWxz+uSun.xz*(z/max(uSun.y,.3));float k=exp(-z/13.)*smoothstep(0.,1.2,z);return mix(1.,caust(uv,clamp(z*.3,.5,2.6)),k);}
float shaft(vec2 x){float s=0.;for(int i=0;i<4;i++){float fi=float(i);float an=fi*2.1+.4;vec2 k=vec2(cos(an),sin(an))*(.8+.85*fi);s+=sin(dot(k,x)+uTime*(.25+.12*fi)+fi*2.3)/(1.+.3*fi);}return exp(1.05*s)-1.2;}
vec3 inscatter(vec3 rd,float z,float tmax){vec3 k=max(uC-uKd*rd.y,vec3(.012));float mu=dot(rd,uSun);float ph=.30+uSunFrac*(hg(mu,.72)*1.6);
  vec3 L=uB*ph*Ed(z)*(1.-exp(-k*tmax))/k;
  L+=Ed(z)*uUp*pow(max(rd.y,0.),2.5)*(1.-exp(-tmax*.25));return L;}
vec3 fogged(vec3 col,vec3 p){vec3 d=p-uCam;float t=length(d);return col*exp(-uC*t)+inscatter(d/max(t,1e-4),depthOf(uCam),t);}
/* light falling on a soft, clear body: sun through the caustic field, the blue all round, a lamp, and the animal's own glow */
vec3 lightGel(vec3 P,vec3 N,vec3 V,float thin){
  float z=depthOf(P);vec3 E=Ed(z);float cs=causticAt(P);
  float ndl=dot(N,uSun);float wrap=clamp((ndl+.75)/1.75,0.,1.);
  float back=pow(clamp(dot(V,-normalize(uSun+N*.35)),0.,1.),3.)*thin;
  vec3 direct=E*uSunFrac*cs*(wrap*1.05+back*3.2);
  float up=N.y*.5+.5;vec3 amb=E*(1.-.55*uSunFrac)*(.22+.78*up*up)*.62+E*.10;
  float dl=length(uCam-P);vec3 lamp=uLampC*(.35+.65*abs(dot(N,V)))/(1.+dl*dl*3.5);
  vec3 gd=uGlowP-P;vec3 glow=uGlowC/(1.+dot(gd,gd)*900.);
  return direct+amb+lamp+glow;
}
vec3 heat(float t){t=clamp(t,0.,1.);return vec3(smoothstep(0.,.45,t)*1.0,smoothstep(.25,.85,t)*.85,smoothstep(.7,1.,t)*.9+.06*(1.-t));}
`;

const DOME_VS = `varying vec3 vDir;void main(){vDir=position;vec4 p=projectionMatrix*viewMatrix*vec4(position+cameraPosition,1.);gl_Position=p.xyww;}`;
const DOME_FS = GL_COMMON + `
varying vec3 vDir;
float ign(vec2 p){return fract(52.9829189*fract(dot(p,vec2(.06711056,.00583715))));}
void main(){
  vec3 rd=normalize(vDir);float zc=depthOf(uCam);
  float tS=rd.y>1e-3?zc/rd.y:1e5;float tmax=min(tS,500.);
  vec3 col=inscatter(rd,zc,tmax);
  /* shafts: march a little way and ask how much focused sunlight reaches each point */
  float sh=uSunFrac*exp(-zc/26.);
  if(sh>.004){float acc=0.;float tEnd=min(tmax,22.);float j=ign(gl_FragCoord.xy+fract(uTime)*37.);
    for(int i=0;i<22;i++){float t=tEnd*(float(i)+j)/22.;vec3 p=uCam+rd*t;float z=depthOf(p);vec2 uv=p.xz+uWxz+uSun.xz*(z/max(uSun.y,.3));
      acc+=shaft(uv)*exp(-.10*t)*exp(-.05*max(z-zc,0.));}
    float mu=dot(rd,uSun);col+=Ed(zc)*sh*uB*(hg(mu,.6)*5.+.3)*acc*tEnd*.036;}
  col=max(col,vec3(0.));
  /* the underside of the surface: sky through Snell's window, a mirror of the deep outside it */
  if(rd.y>1e-3&&tS<400.){vec3 ps=uCam+rd*tS;vec2 g=waveGrad(ps.xz+uWxz)*smoothstep(260.,8.,tS);vec3 n=normalize(vec3(-g.x,1.,-g.y));
    float ci=dot(rd,n);float s2=1.777*(1.-ci*ci);float tir=smoothstep(.62,1.22,s2);
    vec3 rf=reflect(rd,-n);rf.y=-abs(rf.y);vec3 srf=inscatter(rf,.5,80.)*.6*tir;
    if(tir<1.){vec3 tr=refract(rd,-n,1.333);if(dot(tr,tr)<.5)tr=normalize(vec3(rd.x,.05,rd.z));float ct=max(tr.y,0.);float F=.0204+.9796*pow(1.-ct,5.);float sd=max(dot(tr,uSunAir),0.);
      vec3 sky=uSky*(.9+1.6*ct)+uSunC*(pow(sd,900.)*60.+pow(sd,40.)*.9+pow(sd,6.)*.12);srf+=sky*(1.-F)*1.777*(1.-tir);}
    col+=srf*exp(-uC*tS);}
  gl_FragColor=vec4(col,1.);
}`;

const BELL_VS = `
attribute vec2 aUv;attribute vec4 aDyn;
varying vec3 vPos,vN;varying vec2 vUv;varying vec4 vDyn;
void main(){vec4 w=modelMatrix*vec4(position,1.);vPos=w.xyz;vN=mat3(modelMatrix)*normal;vUv=aUv;vDyn=aDyn;gl_Position=projectionMatrix*viewMatrix*w;}`;
const BELL_FS = GL_COMMON + `
uniform float uSurf,uLs,uGut,uCharge,uFlip,uDim;
uniform vec4 uStim[4];uniform vec4 uStimW;uniform vec4 uDnn[4];
varying vec3 vPos,vN;varying vec2 vUv;varying vec4 vDyn;
vec3 voro(vec2 p){vec2 i=floor(p),f=fract(p);float d1=9.,d2=9.;float id=0.;for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){vec2 g=vec2(float(x),float(y));vec2 o=hash22(i+g);vec2 r=g+o-f;float d=dot(r,r);if(d<d1){d2=d1;d1=d;id=hash21(i+g+3.7);}else if(d<d2)d2=d;}return vec3(sqrt(d1),sqrt(d2),id);}
float kern(float age){return age<0.?0.:(1.-exp(-age/.12))*exp(-age/1.7);}
void main(){
  float s=vUv.x,th=vUv.y;vec2 dp=s*vec2(cos(th),sin(th));
  vec3 N=normalize(vN)*uFlip;vec3 V=normalize(uCam-vPos);float nv=abs(dot(N,V));
  float rim=pow(1.-nv,2.6);
  vec3 alb;float dens;vec3 emi=vec3(0.);vec3 xr=vec3(0.);float wart=0.;
  float sec=cos(th*16.);float septa=smoothstep(.985,1.,abs(cos(th*8.)))*smoothstep(.26,.36,s)*smoothstep(1.,.86,s);
  float grain=fbm(dp*34.);
  if(uSurf<.5){
    /* outer skin: clear jelly, pink towards the margin, with warts that carry stinging cells and light cells */
    vec3 w=voro(dp*21.+3.);float r0=.22+.20*w.z;wart=smoothstep(r0,r0*.5,w.x)*smoothstep(.04,.14,s)*(.6+.4*w.z)*smoothstep(.98,.80,s);
    /* towards the margin the warts draw out into streaks along each lappet */
    vec3 wm=voro(vec2(s*5.5,th*10.186)+vec2(1.3,0.));float wst=smoothstep(.30,.12,wm.x)*smoothstep(.72,.88,s)*smoothstep(1.12,1.02,s);wart=max(wart,wst*.9);
    float core=smoothstep(r0*.75,r0*.2,w.x)*smoothstep(.04,.14,s)*smoothstep(.98,.80,s);
    float w2=smoothstep(.20,.05,voro(dp*58.).x)*.5*smoothstep(.12,.5,s);
    float lap=smoothstep(.80,1.02,s);float bar=smoothstep(.25,.85,.5+.5*cos(th*32.))*lap;
    alb=mix(vec3(.95,.70,.58),vec3(.95,.50,.66),smoothstep(.25,1.0,s));alb=mix(alb,vec3(.93,.38,.58),bar*.6);
    alb=mix(alb,mix(vec3(.72,.20,.26),vec3(.58,.14,.36),w.z),clamp(wart*.95+w2*.55,0.,1.));alb=mix(alb,vec3(.36,.07,.16),core*.7*(1.-.8*smoothstep(.45,1.3,length(vPos-uCam))));
    dens=.085+.13*smoothstep(.5,1.05,s)+2.0*wart+1.2*core+.32*w2+.14*grain*s+.30*bar+.25*smoothstep(1.0,1.1,s);
    /* light: a wave from each touch, brightest in the warts */
    float I=0.;for(int i=0;i<4;i++){vec4 st=uStim[i];float d=length(dp-st.xy)*uLs;float wide=i==0?uStimW.x:i==1?uStimW.y:i==2?uStimW.z:uStimW.w;
      float a=kern(uTm-st.z-d/.22)*st.w;a*=mix(smoothstep(.022,.004,d),1.,wide);I+=a;}
    float sparkle=.10+1.5*wart+.8*w2+.45*smoothstep(.55,.8,vnoise(dp*90.+uTm*.7))+.25*rim;
    emi=uBio*I*sparkle;
    if(uLayer>.5&&uLayer<1.5)xr=vec3(.30,.42,1.)*vDyn.y*vDyn.y*.55*(.6+.4*grain);
    if(uLayer>1.5&&uLayer<2.5){vec3 v2=voro(dp*8.+11.);float net=smoothstep(.045,.0,v2.y-v2.x);float sig=0.;for(int i=0;i<4;i++){vec4 dn=uDnn[i];float d=length(dp-dn.xy)*uLs;float age=uTm-dn.z-d/.15;sig+=dn.w*(age<0.?0.:exp(-age/.35));}
      xr=vec3(.75,.35,1.)*net*(.12+1.6*sig);}
    if(uLayer>4.5)xr=vec3(.15,.55,1.)*(wart*(.10+.5*uCharge))+vec3(1.,.45,.2)*w2*.5;
  }else{
    /* under-surface: stomach in the middle, four folded gonads, sixteen pouches, the ring of swimming muscle */
    float stom=smoothstep(.31,.25,s);float q4=cos(th*4.);
    float gband=smoothstep(.055,.0,abs(s-(.345+.032*sin(th*44.+sin(th*9.)*2.))))*smoothstep(-.05,.45,q4);
    float fil=smoothstep(.5,.9,vnoise(dp*80.))*stom*smoothstep(-.2,.6,q4);
    float mus=smoothstep(.40,.47,s)*smoothstep(.97,.90,s);float fib=.5+.5*sin(s*330.+grain*3.);
    alb=mix(vec3(.96,.78,.80),vec3(.92,.34,.50),gband);alb=mix(alb,vec3(.98,.62,.50),stom*.75);alb=mix(alb,vec3(.80,.36,.44),septa*.7);
    float rib=smoothstep(.3,.9,.5+.5*cos(th*32.))*smoothstep(.36,.5,s)*smoothstep(1.02,.9,s);alb=mix(alb,vec3(.95,.50,.62),rib*.5);
    dens=.07+.10*mus*fib+1.7*gband+.55*stom+.6*fil+.45*septa+.22*rib+.14*smoothstep(1.,1.1,s);
    if(uLayer>.5&&uLayer<1.5){float f2=smoothstep(.2,.9,fib);xr=mix(vec3(.55,.10,.05),vec3(1.,.62,.15),vDyn.x)*mus*(.10+.95*vDyn.x)*(.15+.85*f2*f2);
      float rad=smoothstep(.6,1.,abs(sin(th*48.)))*smoothstep(.82,.95,s)*smoothstep(1.1,1.,s);xr+=vec3(.9,.75,.3)*rad*(.1+.8*vDyn.y);}
    if(uLayer>1.5&&uLayer<2.5){vec3 v2=voro(dp*13.+5.);float net=smoothstep(.05,.0,v2.y-v2.x)*smoothstep(.2,.3,s);xr=vec3(.25,.75,1.)*(net*(.16+1.5*vDyn.z)+.10*vDyn.z);}
    if(uLayer>2.5&&uLayer<3.5){float pou=smoothstep(.30,.34,s)*smoothstep(.98,.9,s)*(1.-septa);
      xr=vec3(1.,.62,.18)*(stom*(.15+1.5*uGut)*(.6+.4*vnoise(dp*30.+uTm*.5))+pou*(.05+1.25*vDyn.w)*(.75+.25*sin(s*40.-uTm*2.)))+vec3(.9,.3,.5)*gband*.25+vec3(.5,.7,1.)*septa*.3;}
  }
  alb=pow(alb,vec3(1.55));
  float a=1.-exp(-dens*uDim/max(nv,.14));
  float thin=1.-.6*a;
  vec3 L=lightGel(vPos,N,V,thin);
  vec3 col=alb*L*a+Ed(depthOf(vPos))*rim*.11*(1.-a);
  {float zz=depthOf(vPos);vec3 H=normalize(uSun+V);float sp=pow(max(dot(N,H),0.),70.)*(.5+1.5*wart);col+=(Ed(zz)*uSunFrac*causticAt(vPos)*sp*.55+uLampC*pow(nv,48.)*.04)*(1.-uSurf);}
  float xa=uX;col*=mix(1.,.16,xa);a*=mix(1.,.42,xa);
  col+=xa*(vec3(.16,.34,.55)*rim*.55+xr)+emi;
  gl_FragColor=vec4(col*exp(-uC*length(vPos-uCam)),a);
}`;

const ARM_VS = `
attribute vec2 aUv;attribute vec2 aSig;
varying vec3 vPos,vN;varying vec2 vUv;varying vec2 vSig;
void main(){vPos=position;vN=normal;vUv=aUv;vSig=aSig;gl_Position=projectionMatrix*viewMatrix*vec4(position,1.);}`;
const ARM_FS = GL_COMMON + `
uniform float uKind;
varying vec3 vPos,vN;varying vec2 vUv;varying vec2 vSig;
void main(){
  vec3 V=normalize(uCam-vPos);vec3 N=normalize(vN);if(dot(N,V)<0.)N=-N;float nv=abs(dot(N,V));
  float u=vUv.x,v=vUv.y,av=abs(v);vec3 alb;float dens;vec3 xr=vec3(0.);vec3 emi=vec3(0.);
  if(uKind<.5){ /* oral arm: a folded, frilled curtain with a groove down the middle */
    /* a firm spotted rod down the middle, a thin pleated frill either side */
    float rod=smoothstep(.40,.24,av);float rr=sqrt(max(0.,1.-av*av/.16));
    vec2 q=vec2(u*64.,v*5.)+3.;vec2 qi=floor(q),qf=fract(q);float d1=9.,idv=0.;for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){vec2 g=vec2(float(x),float(y));vec2 r=g+hash22(qi+g)-qf;float d=dot(r,r);if(d<d1){d1=d;idv=hash21(qi+g+1.7);}}
    float sp=smoothstep(.30+.12*idv,.10,sqrt(d1))*rod;
    float edge=smoothstep(.34,.8,av);float groove=smoothstep(.10,.0,av);
    float pleat=.5+.5*sin(u*430.+sin(u*31.)*4.+av*5.);float lip=smoothstep(.84,.97,av);
    alb=mix(vec3(.96,.50,.66),vec3(.84,.50,.88),edge);alb=mix(alb,vec3(.98,.84,.97),lip*.55);alb*=mix(1.,.72+.28*rr,rod);
    alb=mix(alb,mix(vec3(.50,.11,.24),vec3(.42,.12,.38),idv),sp*.9);
    dens=.10+rod*(.75+.35*rr)+1.3*sp+edge*(.13+.26*pleat*pleat)+.45*lip+.15*groove+.06*vnoise(vec2(u*40.,v*3.));dens*=smoothstep(1.,.93,u)*.9+.1;
    if(uLayer>2.5&&uLayer<3.5)xr=vec3(1.,.62,.18)*groove*(.25+.4*sin(u*60.+uTm*3.)*.5+.3);
    if(uLayer>1.5&&uLayer<2.5)xr=vec3(.85,.42,1.)*(groove*.12+vSig.x*1.6);
    if(uLayer>4.5)xr=vec3(1.,.45,.2)*sp*.5;
    emi=uBio*vSig.y*(.06+1.1*sp+.25*edge);
  }else{ /* tentacle: a thin tube beaded with batteries of stinging cells */
    float bead=smoothstep(.42,.75,vnoise(vec2(u*120.,2.7)));float round=sqrt(max(0.,1.-v*v));
    alb=mix(vec3(.97,.80,.86),vec3(.84,.36,.52),bead*.8);dens=(.34+.55*bead)*round*round;nv=mix(.45,1.,round);
    if(uLayer>1.5&&uLayer<2.5)xr=vec3(.85,.42,1.)*(.10+vSig.x*2.6)*round;
    if(uLayer>4.5)xr=vec3(1.,.45,.2)*bead*round*.9;
    if(uLayer>2.5&&uLayer<3.5)xr=vec3(1.,.62,.18)*.06*round;
    emi=uBio*vSig.y*(.08+.9*bead)*round;
  }
  alb=pow(alb,vec3(1.55));
  float a=1.-exp(-dens*1.7/max(nv,.2));
  vec3 col=alb*lightGel(vPos,N,V,1.-.5*a)*a;
  col*=mix(1.,.16,uX);a*=mix(1.,.5,uX);col+=uX*(xr+vec3(.16,.34,.55)*pow(1.-nv,2.)*.25)+emi;
  gl_FragColor=vec4(col*exp(-uC*length(vPos-uCam)),a);
}`;

/* drifting specks: marine snow far and near, prey, food on its way in */
const PT_VS = `
uniform float uPx,uBox,uSnowT,uMode,uFocus;uniform vec3 uOff;
uniform float uTime,uDepth0,uLayer,uX;uniform vec3 uCam;
attribute vec4 aA;
varying vec4 vA;varying float vFade,vDist;varying vec3 vP;
void main(){
  vec3 p=position;
  if(uMode<.5){p=p*uBox-uOff;p.y-=uSnowT*(.5+aA.x);p+=.02*sin(uTime*.3*vec3(1.,1.3,.8)+aA.y*40.);p=mod(p-uCam+uBox*.5,uBox)-uBox*.5+uCam;}
  vec4 mv=viewMatrix*vec4(p,1.);gl_Position=projectionMatrix*mv;float d=-mv.z;vDist=d;vP=p;vA=aA;
  float size=uMode<.5?(.00035+.0014*aA.z*aA.z*aA.z):uMode<1.5?(.0005+.0016*aA.z):uMode<2.5?.0034:uMode<3.5?.0042:(uLayer>1.5&&uLayer<2.5?.0016+.0016*uX:.0016);
  float blur=uMode<1.5?abs(d-uFocus)/uFocus:0.;
  float px=uPx*size/max(d,.02)*(1.+min(blur,2.)*1.1);
  if(uMode>.5&&uMode<1.5&&uLayer>3.5&&uLayer<4.5)px=max(px,2.2)*1.4;
  vFade=smoothstep(.02,.10,d)/(1.+blur*blur*3.)*min(1.,px/1.2);
  if(uMode<.5)vFade*=smoothstep(uBox*.5,uBox*.36,length(p-uCam));
  gl_PointSize=clamp(px,1.2,64.);
}`;
const PT_FS = GL_COMMON + `
uniform float uMode;
varying vec4 vA;varying float vFade,vDist;varying vec3 vP;
void main(){
  vec2 c=gl_PointCoord*2.-1.;float r=length(c);if(r>1.)discard;
  float z=depthOf(vP);vec3 E=Ed(z)*(.5+.5*uSunFrac*causticAt(vP)+.5);
  vec3 gd=uGlowP-vP;vec3 lit=E+uLampC/(1.+vDist*vDist*3.5)+uGlowC/(1.+dot(gd,gd)*500.);
  vec3 col;float a;
  if(uMode<1.5){ /* snow */
    a=smoothstep(1.,.2,r)*(.25+.5*vA.w);col=lit*vec3(.9,.92,.95)*.30;
    if(uMode>.5){ if(uLayer>3.5&&uLayer<4.5){float sp=clamp(vA.x*45.,0.,1.);col=mix(col*.3,mix(vec3(.05,.20,.45),vec3(.55,.95,1.),sp)*(.25+1.6*sp),uX);a=mix(a,.9*smoothstep(1.,.3,r),uX);}
      col+=uBio*vA.y*1.4; }
  }else if(uMode<2.5){ /* a copepod: body, tail, two long antennae */
    float an=vA.x*6.283;vec2 q=mat2(cos(an),-sin(an),sin(an),cos(an))*c;
    float body=smoothstep(.36,.2,length(q*vec2(1.,2.3)+vec2(.12,0.)));float tail=smoothstep(.07,.0,abs(q.y))*step(.2,q.x)*step(q.x,.85);
    float ant=smoothstep(.07,.0,abs(q.x+.34+.25*q.y*q.y))*step(abs(q.y),.9);
    a=clamp(body+tail*.7+ant*.6,0.,1.)*.75;col=lit*mix(vec3(.75,.82,.9),vec3(1.,.5,.25),body*.6)*.42;
    if(uLayer>2.5&&uLayer<3.5)col+=uX*vec3(1.,.62,.18)*.5*a;
    if(a<.02)discard;
  }else if(uMode<3.5){ /* food being carried to the mouth */
    a=smoothstep(1.,.3,r);col=lit*vec3(1.,.75,.5)*.9;if(uLayer>2.5&&uLayer<3.5)col+=uX*vec3(1.,.62,.18)*2.2*a;
  }else{ /* rhopalia */
    a=smoothstep(1.,.4,r)*.9;col=lit*vec3(.95,.8,.7)*.6;if(uLayer>1.5&&uLayer<2.5){col=uX*mix(vec3(.08,.3,.4),vec3(.3,.9,1.)*1.2,vA.x*vA.x)+vA.y*vec3(1.,.8,.3)*2.4*uX;a=1.-r*r;}else a*=.55;
  }
  a*=vFade;gl_FragColor=vec4(col*a*exp(-uC*vDist),uMode<1.5?0.:a);
}`;
const LINE_VS = `attribute float aK;varying float vK;void main(){vK=aK;gl_Position=projectionMatrix*viewMatrix*vec4(position,1.);}`;
const LINE_FS = `uniform vec3 uCol;uniform float uA;varying float vK;void main(){gl_FragColor=vec4(uCol*uA*(.25+.75*vK),1.);}`;

const POST_VS = `varying vec2 vUv;void main(){vUv=uv;gl_Position=vec4(position.xy,0.,1.);}`;
const BRIGHT_FS = `uniform sampler2D tA;uniform vec2 uTexel;varying vec2 vUv;
void main(){vec3 c=vec3(0.);c+=texture2D(tA,vUv+uTexel*vec2(-1.,-1.)).rgb;c+=texture2D(tA,vUv+uTexel*vec2(1.,-1.)).rgb;c+=texture2D(tA,vUv+uTexel*vec2(-1.,1.)).rgb;c+=texture2D(tA,vUv+uTexel*vec2(1.,1.)).rgb;c*=.25;
  c=min(c,vec3(40.));float l=max(c.r,max(c.g,c.b));float k=max(l-.85,0.);k=k*k/(k+.5);gl_FragColor=vec4(c*k/max(l,1e-4)+c*.035,1.);}`;
const DOWN_FS = `uniform sampler2D tA;uniform vec2 uTexel;varying vec2 vUv;
void main(){vec3 c=texture2D(tA,vUv).rgb*4.;c+=texture2D(tA,vUv+uTexel*vec2(-1.,-1.)).rgb;c+=texture2D(tA,vUv+uTexel*vec2(1.,-1.)).rgb;c+=texture2D(tA,vUv+uTexel*vec2(-1.,1.)).rgb;c+=texture2D(tA,vUv+uTexel*vec2(1.,1.)).rgb;gl_FragColor=vec4(c/8.,1.);}`;
const UP_FS = `uniform sampler2D tA,tB;uniform vec2 uTexel;uniform float uMix;varying vec2 vUv;
void main(){vec3 c=vec3(0.);c+=texture2D(tA,vUv+uTexel*vec2(-1.,0.)).rgb;c+=texture2D(tA,vUv+uTexel*vec2(1.,0.)).rgb;c+=texture2D(tA,vUv+uTexel*vec2(0.,-1.)).rgb;c+=texture2D(tA,vUv+uTexel*vec2(0.,1.)).rgb;
  c+=(texture2D(tA,vUv+uTexel*vec2(-.7,-.7)).rgb+texture2D(tA,vUv+uTexel*vec2(.7,-.7)).rgb+texture2D(tA,vUv+uTexel*vec2(-.7,.7)).rgb+texture2D(tA,vUv+uTexel*vec2(.7,.7)).rgb);
  gl_FragColor=vec4(c/8.*uMix+texture2D(tB,vUv).rgb,1.);}`;
const FINAL_FS = `uniform sampler2D tA,tB;uniform float uTime,uBloom,uMes,uGrain;varying vec2 vUv;
vec3 aces(vec3 x){return clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.);}
float h(vec2 p){vec3 p3=fract(vec3(p.xyx)*.1031);p3+=dot(p3,p3.yzx+33.33);return fract((p3.x+p3.y)*p3.z);}
void main(){vec2 d=vUv-.5;float r2=dot(d,d);vec2 o=d*r2*.012;
  vec3 c=vec3(texture2D(tA,vUv-o).r,texture2D(tA,vUv).g,texture2D(tA,vUv+o).b);
  c+=texture2D(tB,vUv).rgb*uBloom;
  float l=dot(c,vec3(.2126,.7152,.0722));c=mix(c,vec3(l)*vec3(.82,.95,1.12),uMes*.45);
  c*=1.-.55*smoothstep(.12,.62,r2);
  c=aces(c*1.05);c=pow(c,vec3(1./2.2));
  c+=(h(gl_FragCoord.xy+vec2(fract(uTime*7.13)*173.,fract(uTime*3.71)*119.))-.5)*uGrain*(.4+.6*smoothstep(0.,.25,dot(c,vec3(.33))));
  gl_FragColor=vec4(c,1.);}`;
