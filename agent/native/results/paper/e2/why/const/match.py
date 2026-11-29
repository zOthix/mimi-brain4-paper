import json,glob,collections,sys
CF=sys.argv[1]
C={}
for ln in open(CF):
  p=ln.split(); C.setdefault((p[1],p[3]),{})[p[2]]=tuple(round(float(x),4) for x in p[4:])
fams=['bandit3','cuemap5','relevantfeature','delaymatch','hiddengoal','cuecorner','sequence4','linearrule']
for alg in ['ppo','rl2na','rppo']:
  tot=collections.Counter(); n=collections.Counter(); sc=collections.defaultdict(float); scnc=collections.defaultdict(float); nnc=collections.Counter()
  for f in sorted(glob.glob(alg+'/final/*.json')):
    d=json.load(open(f))
    for b,v in d['blocks'].items():
      for fam in fams:
        L=v['lives'][fam]; l=tuple(round(x,4) for x in L); n[fam]+=1; m=None
        if sum(L)>0:
          for pn,cl in C[(fam,b)].items():
            if cl==l: m=pn;break
        if m: tot[fam]+=1
        else: scnc[fam]+=sum(L)/len(L); nnc[fam]+=1
        sc[fam]+=sum(L)/len(L)
  print(alg+':'); [print(f"  {fam:16s} same lives as a constant act: {tot[fam]:2d}/{n[fam]}  mean {sc[fam]/n[fam]:.3f}  mean of the others {(scnc[fam]/nnc[fam] if nnc[fam] else float('nan')):.3f}") for fam in fams]
