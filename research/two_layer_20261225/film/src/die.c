// Two bone dice on a table: rounded cubes, ring-and-dot pips, one window light, soft shadow. gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC die.c -o libdie.so -lm
#include <math.h>
typedef struct{float x,y,z;}V; static inline V v(float a,float b,float c){V r={a,b,c};return r;} static inline V add(V a,V b){return v(a.x+b.x,a.y+b.y,a.z+b.z);} static inline V sub(V a,V b){return v(a.x-b.x,a.y-b.y,a.z-b.z);} static inline V mul(V a,float s){return v(a.x*s,a.y*s,a.z*s);} static inline float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;} static inline V nrm(V a){return mul(a,1.f/sqrtf(dot(a,a)+1e-12f));}
static inline V loc(const float*R,V p){return v(R[0]*p.x+R[3]*p.y+R[6]*p.z,R[1]*p.x+R[4]*p.y+R[7]*p.z,R[2]*p.x+R[5]*p.y+R[8]*p.z);} // R^T p
static inline V wor(const float*R,V p){return v(R[0]*p.x+R[1]*p.y+R[2]*p.z,R[3]*p.x+R[4]*p.y+R[5]*p.z,R[6]*p.x+R[7]*p.y+R[8]*p.z);}
#define HS .5f
#define RD .085f
static inline float box(V p){float a=fabsf(p.x)-(HS-RD),b=fabsf(p.y)-(HS-RD),c=fabsf(p.z)-(HS-RD);float ax=a>0?a:0,bx=b>0?b:0,cx=c>0?c:0;float m=a>b?(a>c?a:c):(b>c?b:c);return sqrtf(ax*ax+bx*bx+cx*cx)+(m<0?m:0)-RD;}
static const float PX[7][6][2]={{{0}},{{0,0}},{{-1,-1},{1,1}},{{-1,-1},{0,0},{1,1}},{{-1,-1},{1,-1},{-1,1},{1,1}},{{-1,-1},{1,-1},{0,0},{-1,1},{1,1}},{{-1,-1},{-1,0},{-1,1},{1,-1},{1,0},{1,1}}};
static float pip(V p){ // darkness of the marks at a point on the surface, in die space. +z 1, -z 6, +x 2, -x 5, +y 3, -y 4
 float ax=fabsf(p.x),ay=fabsf(p.y),az=fabsf(p.z),a,b;int n; if(az>ax&&az>ay){n=p.z>0?1:6;a=p.x;b=p.y;}else if(ax>ay){n=p.x>0?2:5;a=p.y;b=p.z;}else{n=p.y>0?3:4;a=p.x;b=p.z;}
 float d=9;for(int i=0;i<n;i++){float u=a-PX[n][i][0]*.24f,w=b-PX[n][i][1]*.24f,q=sqrtf(u*u+w*w);if(q<d)d=q;} float dotk=1.f-fminf(1.f,fmaxf(0.f,(d-.036f)/.016f)); float ring=1.f-fminf(1.f,fabsf(d-.083f)/.017f); return fmaxf(dotk,ring*.85f);}
// out: rgba float; cam looks at (0,0,.3) ; pos[2][3], R[2][9]; col[2][3]
void render(int W,int H,const float*pos,const float*R,const float*col,const float*cam,float fov,float*out,float*shad){
 V eye=v(cam[0],cam[1],cam[2]),at=v(cam[3],cam[4],cam[5]);V f=nrm(sub(at,eye));V up=v(0,0,1);V r=nrm(v(f.y*up.z-f.z*up.y,f.z*up.x-f.x*up.z,f.x*up.y-f.y*up.x));V u=v(r.y*f.z-r.z*f.y,r.z*f.x-r.x*f.z,r.x*f.y-r.y*f.x);V L=nrm(v(-.62f,.55f,.95f));
 #pragma omp parallel for schedule(dynamic,8)
 for(int y=0;y<H;y++)for(int x=0;x<W;x++){float acc[4]={0,0,0,0},sh=0;
  for(int s=0;s<4;s++){float px=(x+.25f+.5f*(s&1)-W*.5f)/H*fov,py=(H*.5f-y-.25f-.5f*(s>>1))/H*fov;V d=nrm(add(f,add(mul(r,px),mul(u,py))));float t=0;int hit=-1;
   for(int i=0;i<90;i++){V p=add(eye,mul(d,t));float m=1e9;int k=-1;for(int q=0;q<2;q++){float e=box(loc(R+9*q,sub(p,v(pos[3*q],pos[3*q+1],pos[3*q+2]))));if(e<m){m=e;k=q;}}if(m<.0012f){hit=k;break;}t+=m;if(t>40)break;}
   if(hit>=0){V p=add(eye,mul(d,t));V c=v(pos[3*hit],pos[3*hit+1],pos[3*hit+2]);V q=loc(R+9*hit,sub(p,c));float e=.002f;V n=nrm(v(box(v(q.x+e,q.y,q.z))-box(v(q.x-e,q.y,q.z)),box(v(q.x,q.y+e,q.z))-box(v(q.x,q.y-e,q.z)),box(v(q.x,q.y,q.z+e))-box(v(q.x,q.y,q.z-e))));V N=wor(R+9*hit,n);
    float df=fmaxf(0,dot(N,L));float occ=1;V o=add(p,mul(N,.02f));float st=.03f;int oq=1-hit;for(int i=0;i<24;i++){float g=box(loc(R+9*oq,sub(add(o,mul(L,st)),v(pos[3*oq],pos[3*oq+1],pos[3*oq+2]))));occ=fminf(occ,.5f+6.f*g/st);if(g<.001f){occ=0;break;}st+=fmaxf(g,.03f);if(st>5)break;}if(occ<0)occ=0;if(occ>1)occ=1;
    float sky=.5f+.5f*N.z;float gnd=fminf(1.f,.35f+p.z*1.1f);float k=pip(q);V h=nrm(sub(L,d));float sp=powf(fmaxf(0,dot(N,h)),46.f)*.35f*occ;float gr=.94f+.06f*sinf(q.x*31+4*sinf(q.y*9)+q.z*17);
    const float*C=col+3*hit;float li=(.36f*sky*gnd+.86f*df*occ);for(int z=0;z<3;z++){float a=C[z]*gr*(1-k*.86f);acc[z]+=(a*li*(z==0?.94f:z==1?.99f:1.05f)+sp);}acc[3]+=1;}
   else{float tp=-eye.z/d.z;if(tp>0){V p=add(eye,mul(d,tp));float occ=1;float st=.02f;for(int i=0;i<34;i++){V w=add(p,mul(L,st));float m=1e9;for(int q=0;q<2;q++){float g=box(loc(R+9*q,sub(w,v(pos[3*q],pos[3*q+1],pos[3*q+2]))));if(g<m)m=g;}occ=fminf(occ,.35f+4.2f*m/(st+.08f));if(m<.001f){occ=0;break;}st+=fmaxf(m*.8f,.02f);if(st>6)break;}if(occ<0)occ=0;if(occ>1)occ=1;float ao=1;for(int q=0;q<2;q++){V w=sub(p,v(pos[3*q],pos[3*q+1],pos[3*q+2]));float g=sqrtf(dot(w,w))-.5f;float h=pos[3*q+2]-.5f;ao*=1-.42f*expf(-fmaxf(g,0)*3.2f)*expf(-fmaxf(h,0)*2.2f);}sh+=1-(.30f+.70f*occ)*ao;}}}
  float*o=out+4*(y*W+x);for(int z=0;z<4;z++)o[z]=acc[z]*.25f;shad[y*W+x]=sh*.25f;}}
