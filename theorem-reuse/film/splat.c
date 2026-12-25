#include <stdint.h>
/* additive soft dots on a BGR uint8 frame */
void splat(uint8_t*im,int W,int H,int n,const float*x,const float*y,const float*a,const float*r,const uint8_t*c){
 for(int i=0;i<n;i++){ if(a[i]<=.004f)continue; float R=r[i];int x0=(int)(x[i]-R-1),x1=(int)(x[i]+R+2),y0=(int)(y[i]-R-1),y1=(int)(y[i]+R+2);
  if(x0<0)x0=0;if(y0<0)y0=0;if(x1>W)x1=W;if(y1>H)y1=H;
  for(int Y=y0;Y<y1;Y++)for(int X=x0;X<x1;X++){float dx=X+.5f-x[i],dy=Y+.5f-y[i],d2=dx*dx+dy*dy;float lim=R+.5f;if(d2>=lim*lim)continue;
   float d=__builtin_sqrtf(d2),k=lim-d;if(k>1)k=1;k*=a[i];uint8_t*p=im+3*(Y*W+X);for(int q=0;q<3;q++){float v=p[q]+k*c[3*i+q];p[q]=v>255?255:(uint8_t)v;}}}}
