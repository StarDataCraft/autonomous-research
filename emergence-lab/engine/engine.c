/* Emergence Lab engine. One file, no libc, no libm: compiled natively for experiments
 * and to WebAssembly for the browser. Only + - * / and sqrt are used on floats and
 * -ffp-contract=off is required, so both builds give bit-identical trajectories.
 *
 * PROGRAMMED RULES live here. Nothing in this file scores or rewards a strategy:
 * reproduction happens when an organism has gathered enough energy, and that is all. */
typedef unsigned int u32; typedef int i32; typedef float f32;
#define ENGINE_VERSION 100
#define MAXL 96
#define MAXN (MAXL*MAXL)
#define NTR 16              /* trait genes  */
#define NH 8                /* hidden units */
#define NI 18               /* inputs       */
#define NO 10               /* outputs: 7 actions, signal, 2 memory writes */
#define NG (NTR+NH+NI*NH+NH*NO+NO)   /* 258 genes */
#define GW1 (NTR+NH)
#define GW2 (GW1+NI*NH)
#define GB  (GW2+NH*NO)
#define NPROBE 32
#define NASSAY 24
#define MAXBLOB 32
enum {FWD,LEFT,RIGHT,EAT,ATTACK,SHARE,BUILD,NACT};
/* trait gene indices */
enum {T_DA,T_DB,T_DC,T_RANGE,T_SPEED,T_THR,T_FRAC,T_TOPT,T_WEAP,T_ARM,T_TAG1,T_TAG2,T_MEM};
#define EXPORT __attribute__((visibility("default")))

typedef struct { /* every field is 4 bytes; order mirrored in emlab/engine.py and web/engine.ts */
  i32 L, n0, env, crossfeed, build, share, attack, signal, memory, dispersal, shadow, repro;
  i32 blobs, shift_every, period, reserved;
  f32 regrow, rmax, season_amp, temp_amp, mut, share_b, share_c, build_gain, build_cost, build_decay;
  f32 waste, waste_decay, waste_supply, c_base, c_move, c_range, c_hidden, c_weapon, c_attack, c_signal;
  f32 c_temp, c_repro, hazard, meat_eff, steal, max_age, gamma_generalist, c_mem;
} Config;

typedef struct {
  i32 cell, dir; f32 e, m0, m1, sig, hurt; u32 id, parent, founder, birth, mk0, mk1, code;
  i32 act, target, team, gen;
  f32 inA, inB, inC, inMeat, given, got; i32 nact[NACT]; i32 noff; f32 dist, tsum;
} Org;                                   /* 34 words */

typedef struct { u32 a,b,c,d; } Rng;
typedef struct { f32 x,y,s,w; } Blob;
#define NSTAT 64
typedef struct {
  Config c; i32 n, t; u32 next_id; f32 toff; Rng r, rs; i32 ns; i32 extinct_t;
  Blob bl[2][MAXBLOB];
  double st[NSTAT]; double jh[4][NACT];
  f32 K[2][MAXN], R[3][MAXN], F[MAXN];
  i32 occ[MAXN];
  Org o[MAXN]; f32 g[MAXN][NG];
  f32 sg[MAXN][NG];
  i32 order[MAXN]; i32 dead[MAXN]; f32 tmp[MAXN];
} World;
static World W;
static f32 xfer[MAXN*4 + NG*4];          /* scratch for JS/Python exchange */

/* window statistics */
enum {S_BIRTH,S_DSTARVE,S_DAGE,S_DKILL,S_ACT0, S_INA=S_ACT0+NACT,S_INB,S_INC,S_MEAT,S_SHARE,S_SHAREHAM,
 S_FACE,S_FACEHAM,S_ATK,S_ATKHAM,S_ATKHIT,S_STEPS,S_POPSUM,S_WASTE,S_GENSUM,S_SHARE_LOW,S_LIFESUM,S_BUILD,S_MOVEFOOD,S_NOMOVE};

/* ---------- helpers ---------- */
#ifdef __wasm__   /* bulk-memory instructions; natively libc provides these */
void *memcpy(void*d,const void*s,__SIZE_TYPE__ n){__builtin_memcpy(d,s,n);return d;}
void *memset(void*d,int v,__SIZE_TYPE__ n){__builtin_memset(d,v,n);return d;}
#else
void *memcpy(void*,const void*,__SIZE_TYPE__);void *memset(void*,int,__SIZE_TYPE__);
#endif
static u32 rnd(Rng*r){u32 t=r->a+r->b+r->d++;r->a=r->b^(r->b>>9);r->b=r->c+(r->c<<3);r->c=(r->c<<21)|(r->c>>11);r->c+=t;return t;}
static f32 uf(Rng*r){return (f32)(rnd(r)>>8)*(1.0f/16777216.0f);}
static u32 ri(Rng*r,u32 n){return (u32)(((unsigned long long)rnd(r)*n)>>32);}
static void seed(Rng*r,u32 s,u32 k){r->a=s;r->b=k*2654435769u;r->c=s^0x9E3779B9u;r->d=1;for(int i=0;i<16;i++)rnd(r);}
static f32 gauss(Rng*r){f32 s=0;for(int i=0;i<6;i++)s+=uf(r);return (s-3.0f)*1.41421356f;}
static f32 clampf(f32 x,f32 a,f32 b){return x<a?a:x>b?b:x;}
static f32 th(f32 x){x=clampf(x,-3.0f,3.0f);f32 q=x*x;return x*(27.0f+q)/(27.0f+9.0f*q);}
static f32 fabsx(f32 x){return x<0?-x:x;}
static i32 popc(u32 x){x-=(x>>1)&0x55555555u;x=(x&0x33333333u)+((x>>2)&0x33333333u);return (i32)((((x+(x>>4))&0x0F0F0F0Fu)*0x01010101u)>>24);}
static i32 ham(const Org*a,const Org*b){return popc(a->mk0^b->mk0)+popc(a->mk1^b->mk1);}
static f32 tri(f32 p){p-=(f32)(i32)p;return p<0.5f?p*2.0f:2.0f-p*2.0f;}  /* 0..1..0 */

/* diet: shares s_i of a unit budget, efficiency s_i^1.5 -> generalists pay */
static void diet(const f32*g,f32*eff){f32 s=g[0]+g[1]+g[2]+1e-6f;for(int i=0;i<3;i++){f32 q=g[i]/s;eff[i]=W.c.gamma_generalist>0?q*__builtin_sqrtf(q):q;}}
static f32 tagsim(const f32*a,const f32*b){f32 d1=fabsx(a[T_TAG1]-b[T_TAG1]),d2=fabsx(a[T_TAG2]-b[T_TAG2]);return clampf(1.0f-2.0f*(d1+d2),0,1);}

/* ---------- genome ---------- */
static void random_genome(f32*g,Rng*r){
  for(int i=0;i<NTR;i++)g[i]=uf(r);
  g[T_WEAP]*=0.2f;g[T_ARM]*=0.2f;
  for(int i=0;i<NH;i++)g[NTR+i]=i<2?1.0f:0.0f;             /* start simple: 2 of 8 units on */
  for(int i=GW1;i<NG;i++)g[i]=gauss(r);
}
static void mutate(f32*g,Rng*r,f32 m){
  if(m<=0)return;
  for(int i=0;i<NTR;i++)if(uf(r)<0.05f*m)g[i]=clampf(g[i]+0.12f*gauss(r),0,1);
  for(int i=0;i<NH;i++)if(uf(r)<0.004f*m)g[NTR+i]=1.0f-g[NTR+i];
  /* geometric skipping over the 234 weights, p=0.015*m each */
  f32 lam=0.015f*m*(NG-GW1);i32 k=(i32)lam;if(uf(r)<lam-(f32)k)k++;
  for(int j=0;j<k;j++){i32 i=GW1+ri(r,NG-GW1);
    if(ri(r,10)==0)g[i]=gauss(r);else g[i]=clampf(g[i]+0.5f*gauss(r),-4,4);}
}
/* ---------- controller: gated tanh hidden layer with 2 memory registers ---------- */
static i32 think(const f32*g,const f32*in,f32*out){
  f32 o[NO];for(int j=0;j<NO;j++)o[j]=g[GB+j];
  for(int h=0;h<NH;h++)if(g[NTR+h]>0.5f){
    const f32*w=g+GW1+h*NI;f32 s=0;for(int i=0;i<NI;i++)s+=w[i]*in[i];
    s=th(s);const f32*v=g+GW2+h*NO;for(int j=0;j<NO;j++)o[j]+=v[j]*s;}
  i32 b=0;for(int a=1;a<NACT;a++)if(o[a]>o[b])b=a;
  if(out)for(int j=0;j<NO;j++)out[j]=o[j];
  return b;
}
/* ---------- common-garden assay: same 32 synthetic contexts for every genome.
 * Input levels are set to the 10-90% range organisms experience in evolved worlds. ---------- */
static void probe(int p,f32*in,const f32*eff){
  for(int i=0;i<NI;i++)in[i]=0;in[0]=1;in[12]=0.35f;
  if(p<24){int food=p%4,nb=(p/4)%3,lo=p/12;
    if(food)in[food]=0.4f;
    if(nb){in[7]=1;in[8]=nb==1?1.0f:0.0f;in[9]=0.5f;in[11]=0.25f;}
    in[12]=lo?0.1f:0.35f;
  }else if(p<30){int k=(p-24)%3;in[4+k]=0.25f;in[12]=p<27?0.35f:0.1f;}
  else {in[10]=0.9f;in[11]=0.25f;in[12]=p==30?0.35f:0.1f;}
  (void)eff;
}
/* out[NASSAY] + acts[NPROBE]; returns discrete strategy code */
static u32 assay(const f32*g,f32*q,i32*acts){
  f32 in[NI],eff[3];i32 a0[NPROBE];diet(g,eff);
  i32 mv=0,nmv=0,ak=0,an=0,sk=0,sn=0,bd=0,ms=0,ss=0,eatf=0,tropic=0;
  for(int p=0;p<NPROBE;p++){probe(p,in,eff);i32 a=think(g,in,0);a0[p]=a;
    int nb=p<24?(p/4)%3:0,food=p<24?p%4:0;
    if(p<24&&nb==0&&food==0){nmv++;mv+=a<=RIGHT;} 
    if(p<24&&nb==0&&food)eatf+=a==EAT;
    if(p>=24&&p<30){nmv++;mv+=a<=RIGHT;tropic+=a==(p-24)%3;}
    if(nb==1){ak+=a==ATTACK;sk+=a==SHARE;} if(nb==2){an+=a==ATTACK;sn+=a==SHARE;}
    bd+=a==BUILD;
    if(W.c.memory){i32 d=0;in[15]=in[16]=1;d|=think(g,in,0)!=a;in[16]=-1;d|=think(g,in,0)!=a;in[15]=-1;d|=think(g,in,0)!=a;in[16]=1;d|=think(g,in,0)!=a;in[15]=in[16]=0;ms+=d;}
    f32 old=in[10];in[10]=old>0?0:0.9f;ss+=think(g,in,0)!=a;in[10]=old;
  }
  /* effective complexity: active hidden units whose knock-out changes any probe decision */
  i32 nact=0,neff=0;static f32 kg[NG];
  for(int h=0;h<NH;h++)if(g[NTR+h]>0.5f){nact++;memcpy(kg,g,sizeof(kg));kg[NTR+h]=0;i32 d=0;
    for(int p=0;p<NPROBE&&!d;p++){probe(p,in,eff);d=think(kg,in,0)!=a0[p];}neff+=d;}
  i32 seen[NACT]={0},rep=0;for(int p=0;p<NPROBE;p++)if(!seen[a0[p]]++)rep++;
  f32 s=g[0]+g[1]+g[2]+1e-6f;f32 dA=g[0]/s,dB=g[1]/s,dC=g[2]/s;
  if(q){q[0]=dA;q[1]=dB;q[2]=dC;q[3]=mv/7.0f;q[4]=ak/8.0f;q[5]=an/8.0f;q[6]=sk/8.0f;q[7]=sn/8.0f;q[8]=bd/32.0f;
    q[9]=ms/32.0f;q[10]=ss/32.0f;q[11]=nact/8.0f;q[12]=neff/8.0f;q[13]=(i32)(g[T_RANGE]*4.999f)/4.0f;q[14]=g[T_SPEED]>0.5f;
    q[15]=g[T_WEAP];q[16]=g[T_ARM];q[17]=g[T_TOPT];q[18]=g[T_THR];q[19]=g[T_FRAC];q[20]=eatf/6.0f;q[21]=tropic/6.0f;q[22]=rep/7.0f;q[23]=g[T_MEM];}
  if(acts)for(int p=0;p<NPROBE;p++)acts[p]=a0[p];
  u32 d=dA>0.6f?0:dB>0.6f?1:dC>0.6f?2:3;
  return d|(u32)(mv>=4)<<2|(u32)(ak+an>=4)<<3|(u32)(sk+sn>=4)<<4|(u32)(bd>=4)<<5|(u32)(ms>=8)<<6|(u32)(ss>=8)<<7;
}
/* ---------- environment ---------- */
static void make_maps(void){
  i32 L=W.c.L;
  for(int k=0;k<2;k++){double sum=0;
    for(int y=0;y<L;y++)for(int x=0;x<L;x++){f32 v=0.08f;
      for(int b=0;b<W.c.blobs;b++){Blob*B=&W.bl[k][b];f32 dx=fabsx(x-B->x),dy=fabsx(y-B->y);
        if(dx>L*0.5f)dx=L-dx;if(dy>L*0.5f)dy=L-dy;f32 q=1.0f+(dx*dx+dy*dy)/(B->s*B->s);v+=B->w/(q*q);}
      W.K[k][y*L+x]=v;sum+=v;}
    f32 sc=(f32)((double)(L*L)/sum);for(int i=0;i<L*L;i++)W.K[k][i]*=sc;}   /* mean productivity fixed at 1 */
}
static void new_blob(Blob*b,Rng*r){b->x=uf(r)*W.c.L;b->y=uf(r)*W.c.L;b->s=W.c.L*(0.05f+0.08f*uf(r));b->w=0.5f+uf(r);}
static void env_step(void){
  Config*c=&W.c;i32 N=c->L*c->L;f32 fa=1,fb=1;
  if(c->env==1||c->env==3){f32 s=2.0f*tri((f32)(W.t%c->period)/(f32)c->period+0.25f)-1.0f;fa=1.0f+c->season_amp*s;fb=1.0f-c->season_amp*s;W.toff=c->temp_amp*s;}
  if((c->env==2||c->env==3)&&W.t%c->shift_every==0&&W.t>0){
    new_blob(&W.bl[ri(&W.r,2)][ri(&W.r,c->blobs)],&W.r);make_maps();
    if(c->env==2)W.toff=clampf(W.toff+0.1f*c->temp_amp*gauss(&W.r),-c->temp_amp*1.5f,c->temp_amp*1.5f);}
  f32 g=c->regrow,bg=c->build_gain,bd=1.0f-c->build_decay,wd=1.0f-c->waste_decay,rm=c->rmax;
  f32*A=W.R[0],*B=W.R[1],*C=W.R[2],*F=W.F,*KA=W.K[0],*KB=W.K[1];f32 ga=g*fa,gb=g*fb;
  for(int i=0;i<N;i++){f32 m=1.0f+bg*F[i];A[i]+=ga*KA[i]*m*(rm-A[i]);B[i]+=gb*KB[i]*m*(rm-B[i]);}
  for(int i=0;i<N;i++){F[i]*=bd;C[i]*=wd;}
  if(c->crossfeed==3){f32 amt=c->waste_supply*N;i32 k=(i32)(amt*10.0f);for(int j=0;j<k;j++)W.R[2][ri(&W.r,N)]+=0.1f;}
}
static f32 temp_at(i32 y){return tri((f32)y/(f32)W.c.L)+W.toff;}
static i32 stepcell(i32 cell,i32 d,i32 k){i32 L=W.c.L,x=cell%L,y=cell/L;
  if(d==0)y-=k;else if(d==1)x+=k;else if(d==2)y+=k;else x-=k;
  x%=L;y%=L;if(x<0)x+=L;if(y<0)y+=L;return y*L+x;}
static void drop_waste(i32 cell,f32 x){
  if(W.c.crossfeed==1){W.R[2][cell]+=x;W.st[S_WASTE]+=x;}
  else if(W.c.crossfeed==2){W.R[2][ri(&W.r,W.c.L*W.c.L)]+=x;W.st[S_WASTE]+=x;}
}
/* ---------- births, deaths, neutral shadow ---------- */
static void shadow_birth(void){if(!W.c.shadow||W.ns<=0||W.ns>=MAXN)return;i32 p=ri(&W.rs,W.ns);memcpy(W.sg[W.ns],W.sg[p],sizeof(W.sg[0]));mutate(W.sg[W.ns],&W.rs,W.c.mut);W.ns++;}
static void shadow_death(void){if(!W.c.shadow||W.ns<=1)return;i32 p=ri(&W.rs,W.ns);W.ns--;if(p!=W.ns)memcpy(W.sg[p],W.sg[W.ns],sizeof(W.sg[0]));}
static i32 add_org(i32 cell,f32 e,u32 parent){i32 k=W.n++;Org*o=&W.o[k];memset(o,0,sizeof(Org));
  o->cell=cell;o->dir=ri(&W.r,4);o->e=e;o->id=W.next_id++;o->parent=parent;o->birth=W.t;o->target=-1;W.occ[cell]=k;W.dead[k]=0;return k;}
static void reproduce(i32 k){
  Org*p=&W.o[k];const f32*g=W.g[k];f32 thr=0.5f+3.5f*g[T_THR];
  if(p->e<thr||W.n>=W.c.L*W.c.L*9/10)return;
  i32 cell=-1;
  if(W.c.dispersal==0){i32 s=ri(&W.r,4);for(int j=0;j<4;j++){i32 c=stepcell(p->cell,(s+j)&3,1);if(W.occ[c]<0){cell=c;break;}}}
  else for(int j=0;j<8;j++){i32 c=ri(&W.r,W.c.L*W.c.L);if(W.occ[c]<0){cell=c;break;}}
  if(cell<0)return;
  f32 give=p->e*(0.2f+0.6f*g[T_FRAC]);p->e-=give;give-=W.c.c_repro;p->noff++;
  if(give<=0)return;                              /* undersized offspring are lost */
  i32 q=add_org(cell,give,p->id);Org*o=&W.o[q];p=&W.o[k];
  memcpy(W.g[q],W.g[k],sizeof(W.g[0]));mutate(W.g[q],&W.r,W.c.mut);
  o->founder=p->founder;o->team=p->team;o->gen=p->gen+1;o->mk0=p->mk0;o->mk1=p->mk1;
  u32 b=ri(&W.r,64);if(b<32)o->mk0^=1u<<b;else o->mk1^=1u<<(b-32);   /* neutral molecular clock */
  W.st[S_BIRTH]++;shadow_birth();
}
/* ---------- one organism's turn ---------- */
static void act(i32 k){
  Config*c=&W.c;Org*o=&W.o[k];const f32*g=W.g[k];f32 in[NI],out[NO],eff[3];
  i32 L=c->L,cell=o->cell;diet(g,eff);
  i32 range=(i32)(g[T_RANGE]*4.999f);
  in[0]=1;in[1]=W.R[0][cell];in[2]=W.R[1][cell];in[3]=clampf(W.R[2][cell],0,2);
  static const i32 rel[3]={0,3,1};                 /* ahead, left, right */
  for(int j=0;j<3;j++){f32 s=0;i32 d=(o->dir+rel[j])&3;
    for(int q=1;q<=range;q++){i32 x=stepcell(cell,d,q);s+=eff[0]*W.R[0][x]+eff[1]*W.R[1][x]+eff[2]*clampf(W.R[2][x],0,2);}
    in[4+j]=range?s/(f32)range:0;}
  i32 ahead=stepcell(cell,o->dir,1),nb=W.occ[ahead];if(nb>=0&&W.dead[nb])nb=-1;
  in[7]=nb>=0;in[8]=nb>=0?tagsim(g,W.g[nb]):0;in[9]=nb>=0?W.o[nb].e/(W.o[nb].e+o->e+1e-6f):0;
  f32 sg=0;i32 cnt=0;for(int d=0;d<4;d++){i32 q=W.occ[stepcell(cell,d,1)];if(q>=0&&!W.dead[q]){cnt++;if(W.o[q].sig>sg)sg=W.o[q].sig;}}
  if(c->signal==2&&cnt)sg=W.o[ri(&W.r,W.n)].sig;   /* scrambled control: signal of a random organism */
  in[10]=c->signal?sg:0;in[11]=cnt*0.25f;in[12]=o->e/(o->e+1.0f);
  f32 dT=temp_at(cell/L)-g[T_TOPT];in[13]=dT;in[14]=o->hurt;o->hurt=0;
  in[15]=o->m0;in[16]=o->m1;in[17]=2.0f*uf(&W.r)-1.0f;
  i32 a=think(g,in,out);
  if(cnt){i32 sb=sg<0.05f?0:sg<0.35f?1:sg<0.7f?2:3;W.jh[sb][a]++;}
  if(nb>=0){W.st[S_FACE]++;W.st[S_FACEHAM]+=ham(o,&W.o[nb]);}
  o->act=a;o->target=-1;o->nact[a]++;o->tsum+=temp_at(cell/L);W.st[S_ACT0+a]++;
  if(c->memory){f32 mg=g[T_MEM];o->m0+=mg*(th(out[8])-o->m0);o->m1+=mg*(th(out[9])-o->m1);}
  o->sig=c->signal?0.5f+0.5f*th(out[7]):0; if(o->sig<0.05f)o->sig=0;
  i32 nh=0;for(int h=0;h<NH;h++)nh+=g[NTR+h]>0.5f;
  f32 cost=c->c_base*(1.0f+c->c_temp*dT*dT)+c->c_range*range+c->c_hidden*nh+c->c_weapon*(g[T_WEAP]+g[T_ARM])+c->c_signal*o->sig+(c->memory?c->c_mem*g[T_MEM]:0);
  if(a==FWD){i32 sp=g[T_SPEED]>0.5f?2:1;cost+=c->c_move*sp*sp;i32 m=0;
    for(int s=0;s<sp;s++){i32 x=stepcell(o->cell,o->dir,1);if(W.occ[x]>=0)break;W.occ[o->cell]=-1;W.occ[x]=k;o->cell=x;m++;}
    o->dist+=m;if(!m)W.st[S_NOMOVE]++;}
  else if(a==LEFT){o->dir=(o->dir+3)&3;cost+=c->c_move*0.25f;}
  else if(a==RIGHT){o->dir=(o->dir+1)&3;cost+=c->c_move*0.25f;}
  else if(a==EAT){f32 tot=0;f32 s=g[0]+g[1]+g[2]+1e-6f;f32 got[3];
    for(int r=0;r<3;r++){f32 t=W.R[r][cell]*0.8f*clampf(2.0f*g[r]/s,0,1);W.R[r][cell]-=t;got[r]=t*eff[r];if(r<2)tot+=t;}
    o->e+=got[0]+got[1]+got[2];o->inA+=got[0];o->inB+=got[1];o->inC+=got[2];
    W.st[S_INA]+=got[0];W.st[S_INB]+=got[1];W.st[S_INC]+=got[2];
    if(tot>0)drop_waste(cell,c->waste*tot);}
  else if(a==ATTACK){cost+=c->c_attack;if(nb>=0&&c->attack){Org*v=&W.o[nb];o->target=nb;
      W.st[S_ATK]++;W.st[S_ATKHAM]+=ham(o,v);f32 w=0.02f+g[T_WEAP],d=0.1f+W.g[nb][T_ARM];
      if(uf(&W.r)*(w+d)<w){f32 s=v->e<c->steal?v->e:c->steal;v->e-=s;v->hurt=1;o->e+=s*c->meat_eff;o->inMeat+=s*c->meat_eff;W.st[S_MEAT]+=s*c->meat_eff;W.st[S_ATKHIT]++;
        if(v->e<=1e-6f&&!W.dead[nb]){W.dead[nb]=3;W.occ[v->cell]=-1;}}}}
  else if(a==SHARE){if(nb>=0&&c->share&&o->e>2.0f*c->share_c){Org*v=&W.o[nb];o->target=nb;f32 x=c->share_c;o->e-=x;
      if(c->share==1){v->e+=x*c->share_b;v->got+=x*c->share_b;}      /* share==2: donor pays, nobody gains */
      else if(c->share==4){                                         /* share==4: energy-conserving synergy; the bonus is food extracted from the recipient's cell */
        f32 want=x*(c->share_b-1.0f),av=W.R[0][v->cell]+W.R[1][v->cell],ex=want<av?want:av;
        if(av>1e-6f){f32 k=1.0f-ex/av;W.R[0][v->cell]*=k;W.R[1][v->cell]*=k;}v->e+=x+ex;v->got+=x+ex;}
      else if(c->share==3)o->e+=x;                                  /* share==3: act is free and does nothing */
      o->given+=x;W.st[S_SHARE]++;W.st[S_SHAREHAM]+=ham(o,v);if(v->e<0.5f)W.st[S_SHARE_LOW]++;}}
  else if(a==BUILD){cost+=c->build_cost;if(c->build){i32 q=c->build==2?(i32)ri(&W.r,L*L):cell;W.F[q]+=(1.0f-W.F[q])*0.5f;W.st[S_BUILD]++;}}
  o->e-=cost;
}
EXPORT void step(i32 steps){
  while(steps-->0){
    if(W.n==0)return;
    env_step();i32 n=W.n;
    for(int i=0;i<n;i++)W.order[i]=i;
    for(int i=n-1;i>0;i--){i32 j=ri(&W.r,i+1),t=W.order[i];W.order[i]=W.order[j];W.order[j]=t;}
    for(int q=0;q<n;q++){i32 k=W.order[q];if(W.dead[k])continue;act(k);Org*o=&W.o[k];
      i32 why=0;if(o->e<=0)why=1;else if(uf(&W.r)<W.c.hazard||(f32)(W.t-(i32)o->birth)>W.c.max_age)why=2;
      if(why){W.dead[k]=why;W.occ[o->cell]=-1;if(o->e>0)drop_waste(o->cell,o->e*0.5f);}
      else if(W.c.repro)reproduce(k);}
    for(int k=W.n-1;k>=0;k--)if(W.dead[k]){
      W.st[W.dead[k]==1?S_DSTARVE:W.dead[k]==2?S_DAGE:S_DKILL]++;W.st[S_LIFESUM]+=W.t-(i32)W.o[k].birth;
      W.n--;if(k!=W.n){W.o[k]=W.o[W.n];memcpy(W.g[k],W.g[W.n],sizeof(W.g[0]));W.occ[W.o[k].cell]=k;}
      W.dead[k]=0;W.dead[W.n]=0;shadow_death();}
    W.t++;W.st[S_STEPS]++;W.st[S_POPSUM]+=W.n;
    if(W.n==0)W.extinct_t=W.t;
  }
}
/* ---------- setup and exchange ---------- */
EXPORT void init(u32 s){                              /* Config must have been written via cfg_ptr() */
  Config c=W.c;i32 N=c.L*c.L;
  W.n=W.ns=W.t=0;W.next_id=1;W.toff=0;W.extinct_t=-1;seed(&W.r,s,1);seed(&W.rs,s,2);
  memset(W.st,0,sizeof(W.st));memset(W.jh,0,sizeof(W.jh));memset(W.F,0,sizeof(W.F));memset(W.dead,0,sizeof(W.dead));
  for(int k=0;k<2;k++)for(int b=0;b<c.blobs;b++)new_blob(&W.bl[k][b],&W.r);
  make_maps();
  for(int i=0;i<N;i++){W.occ[i]=-1;W.R[0][i]=0.5f*c.rmax;W.R[1][i]=0.5f*c.rmax;W.R[2][i]=0;}
  for(int i=0;i<c.n0;i++){i32 cell=ri(&W.r,N);if(W.occ[cell]>=0)continue;
    i32 k=add_org(cell,1.5f,0);random_genome(W.g[k],&W.r);W.o[k].founder=W.o[k].id;W.o[k].mk0=rnd(&W.r);W.o[k].mk1=rnd(&W.r);
    if(c.shadow)memcpy(W.sg[W.ns++],W.g[k],sizeof(W.g[0]));}
}
EXPORT i32 place(const f32*g,f32 e,i32 team){         /* add one organism with a given genome */
  i32 N=W.c.L*W.c.L;for(int j=0;j<64;j++){i32 cell=ri(&W.r,N);if(W.occ[cell]>=0)continue;
    i32 k=add_org(cell,e,0);memcpy(W.g[k],g,sizeof(W.g[0]));Org*o=&W.o[k];o->team=team;o->founder=o->id;o->mk0=rnd(&W.r);o->mk1=rnd(&W.r);
    if(W.c.shadow)memcpy(W.sg[W.ns++],g,sizeof(W.g[0]));return k;}
  return -1;}
EXPORT void perturb(i32 kind,f32 x){ /* user interventions in the lab */
  i32 N=W.c.L*W.c.L;
  if(kind==0){for(int i=0;i<N;i++){W.R[0][i]*=x;W.R[1][i]*=x;}}                       /* famine */
  else if(kind==1){for(int k=0;k<2;k++)for(int b=0;b<W.c.blobs;b++)new_blob(&W.bl[k][b],&W.r);make_maps();}
  else if(kind==2){W.toff+=x;}
  else if(kind==3){for(int k=0;k<W.n;k++)if(uf(&W.r)<x)W.o[k].e=1e-9f;}                /* mass mortality */
}
/* Solo evaluation for the generational algorithms (Experiment 2): one organism, no reproduction. */
EXPORT f32 eval_solo(const f32*g,u32 s,i32 steps,f32*bd){
  i32 n0=W.c.n0,rep=W.c.repro,sh=W.c.shadow;W.c.n0=0;W.c.repro=0;W.c.shadow=0;init(s);
  place(g,1.5f,0);static i32 seen[MAXN];memset(seen,0,sizeof(seen));i32 uniq=0,alive=0;Org last=W.o[0];
  for(int i=0;i<steps&&W.n;i++){i32 c=W.o[0].cell;if(!seen[c]){seen[c]=1;uniq++;}last=W.o[0];step(1);alive++;}
  if(W.n)last=W.o[0];
  f32 in=last.inA+last.inB+last.inC;i32 tot=0;for(int a=0;a<NACT;a++)tot+=last.nact[a];f32 T=tot>0?tot:1;
  bd[0]=in>1e-6f?last.inA/in:0.5f;bd[1]=last.nact[FWD]/T;bd[2]=last.tsum/T;bd[3]=(f32)uniq/T;bd[4]=last.nact[EAT]/T;bd[5]=alive/(f32)steps;
  W.c.n0=n0;W.c.repro=rep;W.c.shadow=sh;
  return (W.n?last.e:0.0f)-1.5f+ (W.n?0:-(1.0f-alive/(f32)steps));   /* net energy; early death penalised */
}
EXPORT f32 pop_ham(i32 k){double s=0;if(W.n<2)return 0;for(int i=0;i<k;i++){i32 a=ri(&W.rs,W.n),b=ri(&W.rs,W.n-1);if(b>=a)b++;s+=ham(&W.o[a],&W.o[b]);}return (f32)(s/k);}
EXPORT u32 do_assay(const f32*g,f32*q,i32*acts){return assay(g,q,acts);}
EXPORT void assay_pop(i32 which,f32*q,i32*acts,u32*codes){i32 n=which?W.ns:W.n;for(int i=0;i<n;i++)codes[i]=assay(which?W.sg[i]:W.g[i],q+i*NASSAY,acts+i*NPROBE);}
/* fill in strategy codes for display; codes never feed back into the dynamics */
EXPORT void code_all(void){for(int i=0;i<W.n;i++)W.o[i].code=assay(W.g[i],0,0);}
EXPORT void think_ext(const f32*g,const f32*in,f32*out){out[NO]=(f32)think(g,in,out);}
EXPORT void rand_genome(f32*g,u32 s){Rng r;seed(&r,s,7);random_genome(g,&r);}
EXPORT void mut_genome(f32*g,u32 s,f32 m){Rng r;seed(&r,s,9);mutate(g,&r,m);}
EXPORT void reset_stats(void){memset(W.st,0,sizeof(W.st));memset(W.jh,0,sizeof(W.jh));}
/* compact, exact checkpoint: header + fields + live organisms. Returns bytes. */
static i32 blk(char*b,i32 p,void*d,i32 n,i32 load){if(b){if(load)memcpy(d,b+p,n);else memcpy(b+p,d,n);}return p+n;}
static i32 serial(char*b,i32 load){i32 p=0;p=blk(b,p,&W.c,sizeof(Config),load);
  p=blk(b,p,&W.n,(i32)((char*)W.K-(char*)&W.n),load);i32 N=W.c.L*W.c.L*4;
  for(int k=0;k<2;k++)p=blk(b,p,W.K[k],N,load);for(int k=0;k<3;k++)p=blk(b,p,W.R[k],N,load);p=blk(b,p,W.F,N,load);
  p=blk(b,p,W.o,W.n*(i32)sizeof(Org),load);p=blk(b,p,W.g,W.n*(i32)sizeof(W.g[0]),load);p=blk(b,p,W.sg,W.ns*(i32)sizeof(W.g[0]),load);
  if(load){for(int i=0;i<N/4;i++)W.occ[i]=-1;memset(W.dead,0,sizeof(W.dead));for(int k=0;k<W.n;k++)W.occ[W.o[k].cell]=k;}return p;}
EXPORT i32 save_size(void){return serial(0,0);}
EXPORT i32 save(char*b){return serial(b,0);}
EXPORT i32 load(char*b){return serial(b,1);}
EXPORT u32 hash(void){u32 h=2166136261u;u32*p=(u32*)W.o;for(i32 i=0;i<W.n*(i32)(sizeof(Org)/4);i++)h=(h^p[i])*16777619u;p=(u32*)W.R[0];for(i32 i=0;i<W.c.L*W.c.L;i++)h=(h^p[i])*16777619u;p=(u32*)W.g;for(i32 i=0;i<W.n*NG;i++)h=(h^p[i])*16777619u;return h;}
/* pointers */
EXPORT Config*cfg_ptr(void){return &W.c;} EXPORT Org*org_ptr(void){return W.o;} EXPORT f32*gen_ptr(void){return &W.g[0][0];}
EXPORT f32*sgen_ptr(void){return &W.sg[0][0];} EXPORT f32*field_ptr(i32 k){return k<3?W.R[k]:k==3?W.F:W.K[k-4];}
EXPORT double*stat_ptr(void){return W.st;} EXPORT double*jh_ptr(void){return &W.jh[0][0];} EXPORT f32*xfer_ptr(void){return xfer;}
EXPORT i32 get(i32 k){return k==0?W.n:k==1?W.t:k==2?W.ns:k==3?W.extinct_t:k==4?(i32)sizeof(Org):k==5?NG:k==6?ENGINE_VERSION:k==7?(i32)sizeof(Config):0;}
EXPORT f32 get_toff(void){return W.toff;}
