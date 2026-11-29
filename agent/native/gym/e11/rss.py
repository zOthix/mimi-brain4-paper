import subprocess,resource,os,sys
GDB="frz=1,lr=0.000104,fast=32.11,ent=0.01268,ext=9.02,cPred=0.8655,cVal=3.296,noise=1.456,ar=1.671,gamma=0.98837,lam=0.92093,every=3,clip=1,fastF=2.235,slowK=0.9914,cons=2.71,kap=0.0006928,exWhole=1"
S=GDB+",sil=4,silP=0.025,silW=0.05,silV=0.01,thaw=8,thawK=300"
EVO="frz=1,lr=0.000265,fast=38.55,ent=0.008498,ext=3.575,cPred=0.7729,cVal=1.303,noise=4.594,ar=1.633,gamma=0.97931,lam=0.87150,every=4,clip=0.7084,fastF=1.718,slowK=0.361,cons=1.873,kap=0.001024,exWhole=1"
fm,n=sys.argv[1],sys.argv[2]
env=dict(os.environ,B4_FMEM=fm,B4M_WAY2=EVO)
subprocess.run(["/tmp/e11f/native/build/b4_gym_lib","--arm","modes","--mset","force=1","--pset","rh=1,K=8,depth=2,tK=4,tW=1","--load","/tmp/e11f/native/minds/v4_meta3.b4","--set",S,"--fams","harlow","--n",n,"--life","1500","--seed0","800000","--threads","1","--quiet"],env=env,cwd="/tmp/e11f",stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
print("fm=%r lives=%s maxrss_KB=%d"%(fm,n,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss))
