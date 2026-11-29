H=64;H3=192;NI=24;NO=3;DI=27;Z=32;HA=67;E=4;P=23882
def learn(n, nzUrow_all, nzS_row, nS, adam_m, adam_step, label):
    # nzUrow_all: avg nonzero entries among the DI inputs per row (senses+last acts); nzS_row: nonzero senses per row
    m={}  # MACs
    r=n+1
    m['wGX  (inputs part of gates, n+1 rows)']=r*nzUrow_all*H3
    m['wSm  slow+fast direct links, E>1 path']=r*NO*nzS_row*2
    m['wSv  value direct']=r*nzS_row
    m['fwd recurrence  gh=Uh.h (n+1 steps)']=r*H3*H
    m['fwd heads smu,sV from state']=r*(NO+1)*H
    m['zzA imagination layer fwd']=n*Z*(H+NO)
    m['geR outcome head']=n*(H+NO+Z)
    m['perrA sense-prediction heads']=n*nS*(H+NO+Z)
    m['gU doubt']=n*Z
    m['dzaA = perr.Wpz']=n*Z*nS
    m['d0 += SE.Wmu (active expert only)']=n*H*NO
    m['d0 += perr.Wp']=n*H*nS
    m['d0 += dza.Wz']=n*H*Z
    m['bwd recurrence dh=dgh.Uh (n steps)']=n*H3*H
    nzn=nzUrow_all*n
    nzs=nzS_row*n
    m['grad Wx']=nzn*H3
    m['grad B']=n*H3
    m['grad Uh']=H3*H*n
    m['grad Bnh']=H*n
    m['grad Wmu']=n*NO*H
    m['grad Smu+Fmu (E experts x2)']=2*E*nzs*NO
    m['grad Bmu']=n*E*NO
    m['grad Wv,Sv,Bv']=n*H+nzs+n
    m['grad Wp,Wp_a,Bp,Wpz']=n*nS*(H+NO+1+Z)
    m['grad Wr,Wr_a,Br,Wrz']=n*(H+NO+1+Z)
    m['grad Wz,Wz_a,Bz']=n*Z*(H+NO+1)
    m['grad Wu,Bu']=n*(Z+1)
    m['grad norm sum g^2 (P)']=P
    mac=sum(m.values())
    el={}
    el['recurrence gates (8/unit/step)']=r*H*8
    el['heads adds']=r*(NO+1)*2
    el['sLp']=n*25; el['advantage loop']=n*32; el['sdmu']=n*NO*11
    el['zzA bias add']=n*Z; el['geR/gU/pe/perr elementwise']=n*(8+10+nS)+n*nS*10
    el['dzaA upd + d0 init']=n*Z*4+n*H*3
    el['bwd gate elementwise (17/unit/step)']=n*H*17
    el['adam moments 8/param']=adam_m*8
    el['adam step ~9/stepped weight']=adam_step*9
    el['consolidation/fade loop']=E*NI*NO*3
    elf=sum(el.values())
    tr={'sigmoid':r*2*H,'tanh gates':r*H,'tanh zz':n*Z,'tanh sdmu':n*NO,'exp':2*n+1,'sqrt':1+adam_step+adam_m*0}
    # sqrt: Adam sqrt counted within the 9; keep list separate
    flops=2*mac+elf
    print('==',label,'n=',n)
    for k,v in m.items(): print('  %-46s %10.0f MAC'%(k,v))
    print('  total MAC %.0f -> %.0f FLOPs (2/MAC); elementwise+Adam %.0f; LEARN TOTAL %.0f FLOPs'%(mac,2*mac,elf,flops))
    for k,v in el.items(): print('   el %-40s %9.0f'%(k,v))
    print('  transcendentals: ',{k:int(v) for k,v in tr.items()}, 'sum(sig+tanh+exp)=',int(sum(v for k,v in tr.items() if k!='sqrt')))
    return flops, mac, elf
def fwd(n_in,nx):
    mac=n_in*H3+H3*H + NO*(2*nx+H)+(nx+H)
    el=8*H + 8 + 9 + 120+30+40  # gates, head adds, act select, sdv, bookkeeping, experts()
    return 2*mac+el, mac, el
def recog(others, nx):
    # per b4k_rec_err (eta=0): 4 flops/nonzero sense, 4/act, 5/(sense x act) nonzero, ~6 fixed
    err=4*nx+4*NO+5*nx*NO+6
    upd=2*nx+2*NO+3*nx*NO+6
    per_other=err+ 2*NO*(2*H+1+3*nx+3)+NO*3 + 30   # mu for q and for cur (recMerge), tanh, u, dd,dc
    cur=err
    return cur+others*per_other+err+upd+60, per_other
print('--- DENSE (every input nonzero, EXN=4) ---')
f,_,_=fwd(27,24); print('forward/thought',f)
rc,po=recog(3,24); print('recog',rc,'per other',po)
Ld,_,_=learn(48,27,24,24,23882,1248,'DENSE learn n=48')
print('--- MEASURED gym sparsity ---')
f2,_,_=fwd(5.97,2.97); print('forward/thought',f2)
rc2,po2=recog(1.42,2.97); print('recog',rc2,'per other',po2)
nzU=23392330/80792; print('nzU per learn (n+1 rows)',nzU, 'per row',nzU/49)
Lm,_,_=learn(48,nzU/49,2.97,5.75,22115,151,'MEASURED learn n=48')
Lr,_,_=learn(47,nzU/49,2.97,5.75,22115,151,'MEASURED replay n=47')
arb=1500
rate_learn=75304/240000; rate_sil=5488/240000
print('learn rate/thought',rate_learn,'sil',rate_sil)
for lab,fw,rcg,L,Lrep in (('dense',f,rc,Ld,Ld*47/48),('measured',f2,rc2,Lm,Lr)):
    a=fw; b=rcg; c=L*rate_learn; d=Lrep*rate_sil; e=arb
    print(lab,'fwd %.0f recog %.0f arbiter %.0f learn/thought %.0f sil/thought %.0f  TOTAL %.0f'%(a,b,e,c,d,a+b+c+d+e))
