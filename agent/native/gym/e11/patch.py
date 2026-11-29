import sys,re
d=sys.argv[1]
p=d+'/src/brain4_kern.h'; s=open(p).read()
def rep(old,new,cnt=1):
    global s
    assert s.count(old)>=1,(old[:60])
    s=s.replace(old,new,cnt)
rep('#define B4_FN static inline __attribute__((unused))\n','#define B4_FN static inline __attribute__((unused))\n#endif\n#ifndef __CUDACC__\nstatic double B4CNT[40];\n#endif\n#if 0\n') if False else None
# add counters decl after include stdint
rep('#include <stdint.h>\n','#include <stdint.h>\nstatic double B4CNT[40];\n')
rep('  b4k_nz(k, e + B4W_X, e + B4W_AP); b4k_gru(k, e + B4W_HIN, T); b4k_heads(k, T);','  b4k_nz(k, e + B4W_X, e + B4W_AP); B4CNT[0]+=1; B4CNT[1]+=k->nzN[0]; B4CNT[2]+=k->nzN[1]; B4CNT[8]+=k->hdr[B4H_EXN]; B4CNT[9]+=(k->s.every==4); b4k_gru(k, e + B4W_HIN, T); b4k_heads(k, T);')
rep('  if (n < 2) return;\n','  if (n < 2) return;\n  if (rp==0) { B4CNT[3]+=1; B4CNT[4]+=n; } else if (rp==2) { B4CNT[5]+=1; B4CNT[6]+=n; }\n')
rep('  const int nS = (int)k->pl[B4_NI];\n  B4_PAR(e, n * B4_NO)','  const int nS = (int)k->pl[B4_NI]; B4CNT[7]+=nS;\n  B4_PAR(e, n * B4_NO)')
rep('if (g[i] == 0 && k->am[i] == 0) continue;','if (g[i] == 0 && k->am[i] == 0) continue; B4CNT[10]+=1;')
rep('/* a missing link: its moments','/* a missing link: its moments',1)
rep('const float st = (m * c1) / (sqrtf(v * c2) + 1e-8f);','const float st = (m * c1) / (sqrtf(v * c2) + 1e-8f); B4CNT[11]+=1;')
rep('  B4_SYNC;\n  // forward through the window','  B4_SYNC;\n  { int nzu=0; for (int e2=0;e2<(n+1)*B4_DI;e2++) if (U[e2]!=0) nzu++; B4CNT[12]+=nzu; B4CNT[13]+=(n+1)*B4_DI; }\n  // forward through the window')
rep('for (int q = 0; q < E; q++) if (S[q * B4_EXS] != 0 && q != cur && B4_INSIT(k, q)) { float eqs = 0;','for (int q = 0; q < E; q++) if (S[q * B4_EXS] != 0 && q != cur && B4_INSIT(k, q)) { B4CNT[15]+=1; float eqs = 0;')
rep('  if (hd[B4H_EXN] == 0) return; // (b4k_experts','  B4CNT[16]+=1; if (hd[B4H_EXN] == 0) return; // (b4k_experts')
open(p,'w').write(s)
p=d+'/src/brain4.c'; s=open(p).read()
s+='\n__attribute__((destructor)) static void b4dump(void){ if (B4CNT[0]<1) return; fprintf(stderr,"B4CNT"); for(int i=0;i<20;i++) fprintf(stderr," %d:%.0f",i,B4CNT[i]); fprintf(stderr,"\\n"); }\n'
open(p,'w').write(s)
