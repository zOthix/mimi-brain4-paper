#include <stdio.h>
#include "brain4.h"
int main(int c,char**v){ B4*b=b4_load_path(v[1]); if(!b){puts("fail");return 1;}
 const B4Set*s=&b->set; B4K*k=&b->k;
 printf("ni=%d no=%d H=%d H0=%d T=%d every=%d Z=%d plan=%d depth=%d ep=%d seg=%d ex=%d exShare=%d rec=%d sit=%d sil=%d tr=%d nx=%d prune=%d ngen=%d qT=%d\n",s->ni,s->no,s->H,s->H0,s->T,s->every,s->Z,s->plan,s->depth,s->ep,s->seg,s->ex,s->exShare,s->rec,s->sit,s->sil,s->tr,s->nx,s->prune,s->ngen,s->qT);
 printf("P=%d nF=%d nKeep=%d WS=%d E=%d nCont=%d nDisc=%d\n",k->P,b->nF,k->nKeep,k->WS,k->E,b->nCont,b->nDisc);
 printf("oWx=%d oUh=%d oB=%d oBnh=%d oWmu=%d oSmu=%d oBmu=%d oWv=%d oSv=%d oBv=%d oWp=%d oBp=%d oWr=%d oBr=%d oWz=%d oBz=%d oWpz=%d oWrz=%d oWu=%d oBu=%d oFmu=%d\n",k->oWx,k->oUh,k->oB,k->oBnh,k->oWmu,k->oSmu,k->oBmu,k->oWv,k->oSv,k->oBv,k->oWp,k->oBp,k->oWr,k->oBr,k->oWz,k->oBz,k->oWpz,k->oWrz,k->oWu,k->oBu,k->oFmu);
 int nz=0,mk1=0; for(int i=0;i<k->P;i++){ if(k->th[i]!=0)nz++; if(k->mk[i]!=0)mk1++;} printf("th nonzero=%d mk nonzero=%d\n",nz,mk1);
 int al=0; for(int i=0;i<s->H;i++) if(k->ua[i]!=0)al++; printf("alive units=%d\n",al);
 printf("EXN=%g\n",k->hdr[B4H_EXN]);
 printf("settings: ar=%g gclip=%g cMu=%g prune=%d seg=%d rp=%g\n",s->ar,s->gclip,s->cMu,s->prune,s->seg,s->rp);
 return 0;}
