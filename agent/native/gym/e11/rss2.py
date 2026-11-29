import subprocess,resource,os,sys
exec(open('/tmp/rss.py').read().split("fm,n=")[0])
fm=sys.argv[1]
env=dict(os.environ,B4_FMEM=fm,B4M_WAY2=EVO,B4_FMEM_LOG="1")
r=subprocess.run(["/tmp/e11f/native/build/b4_gym_lib","--arm","modes","--mset","force=1","--pset","rh=1,K=8,depth=2,tK=4,tW=1","--load","/tmp/e11f/native/minds/v4_meta3.b4","--set",S,"--fams","harlow","--n","1","--life","1500","--seed0","800000","--threads","1","--quiet"],env=env,cwd="/tmp/e11f",capture_output=True,text=True)
print([l for l in r.stderr.splitlines() if 'FMEM' in l], resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
