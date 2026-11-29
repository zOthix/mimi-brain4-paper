#include <stdio.h>
#include <malloc.h>
#include "brain4.h"
#include "brain4_modes.h"
int main(int c,char**v){ B4*b=b4_load_path(v[1]); const char*D=v[2];
 B4*w=b4_with_sil(b,4); b4_free(b); b=w; b4_retune(b,D); b4_fast_clear(b);
 const B4K*k=&b->k; const B4Set*s=&b->set;
 printf("after with_sil: nF=%d nKeep=%d P=%d T=%d WS=%d sil=%d every=%d thaw=%d\n",b->nF,k->nKeep,k->P,s->T,k->WS,s->sil,s->every,s->thaw);
 int m2=0,mneg=0; for(int i=0;i<k->P;i++){ if(k->mk[i]==2)m2++; if(k->mk[i]<0)mneg++; } printf("mk==2 (thawed links) = %d ; mk<0 = %d\n",m2,mneg);
 int nzfast=0; for(int i=k->oFmu;i<k->P;i++) if(k->th[i]!=0) nzfast++; printf("nonzero fast=%d\n",nzfast);
 // blocks, in floats
 printf("th/am/av/mk/g each P=%d floats\n",k->P);
 printf("hdr %d in %d out %d on %d pact %d ua %d h %d sdv %d win %d omg %d exS %d recW %d recS %d recT %d recG %d recB %d recM %d silS %d silB %d sgain %d fgS %d\n",
  B4_HDR,B4I_FLOATS(24,3),B4O_FLOATS(3),3,24+64+3+32,64,64,24,s->T*k->WS,4*24*3,4*B4_EXS,4*B4_REC_W,4*B4_RCS,16,4*25,24,5*2*24,s->sil+3,s->sil*(s->T*k->WS+1),24,4*B4_FGS);
 struct mallinfo2 m0=mallinfo2(); size_t u0=m0.uordblks;
 B4PSet ps=b4p_set_for(24,3); b4p_set_parse(&ps,"rh=1,K=8,depth=2,tK=4,tW=1");
 B4MSet ms=b4m_set_default(); b4m_set_parse(&ms,"force=1");
 B4M*m=b4m_adopt(b,ps,ms,1); size_t u1=mallinfo2().uordblks; printf("b4m_adopt heap delta (planner+arbiter) = %zu bytes\n",u1-u0);
 b4m_ways(m,NULL,"frz=1,lr=0.000265,fast=38.55,every=4"); 
 return 0;}
