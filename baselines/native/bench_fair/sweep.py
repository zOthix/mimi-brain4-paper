"""Run a shard of a tuning grid with a process pool. usage: sweep.py BENCH ALGS(ppo,rppo) NCFG SEEDS(1,2,3) STEPS SHARD NSHARDS NPROC [extra args to the run script]
BENCH: ho | ma:breakout. Job j (ordered cid, seed, alg) goes to shard j % NSHARDS. Finished jobs (output file exists) are skipped, so a shard can be rerun."""
import sys, os, subprocess, itertools, concurrent.futures as cf
bench, algs, ncfg, seeds, steps, shard, nsh, nproc = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), [int(x) for x in sys.argv[4].split(",")], sys.argv[5], int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8]); extra = sys.argv[9:]
here = os.path.dirname(os.path.abspath(__file__)); py = sys.executable
jobs = [(c, s, al) for c in range(ncfg) for s in seeds for al in algs][shard::nsh]
TODO = os.environ.get("TODO")   # file of lines "bench alg cid seed": run exactly these (bench = ho | ma:breakout), ignoring the grid and shard arguments
if TODO: jobs = [(l.split()[0], int(l.split()[2]), int(l.split()[3]), l.split()[1]) for l in open(TODO) if l.strip()]
def path(c, s, al, b=None):
    b = b or bench
    return f"native/results/bench_fair/ho/tune/{al}_c{c}_s{s}.json" if b == "ho" else f"native/results/bench_fair/ma/{b.split(':')[1]}/tune/{al}_c{c}_s{s}.json"
def run(j):
    b = bench
    if TODO: b, c, s, al = j
    else: c, s, al = j
    if os.path.exists(path(c, s, al, b)): return 0
    st = steps if not TODO else ("5000000" if b == "ho" else "200000")   # TODO mode: fixed protocol budgets, never the job.sh default
    cmd = [py, f"{here}/ho_run.py", al, str(c), str(s), "tune", st] if b == "ho" else [py, f"{here}/ma_run.py", al, str(c), str(s), b.split(":")[1], st, "--mode", "tune"]
    return subprocess.run(cmd + extra, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")).returncode
print(f"shard {shard}/{nsh}: {len(jobs)} jobs, {nproc} procs", flush=True)
with cf.ThreadPoolExecutor(nproc) as ex: list(ex.map(run, jobs))
print("shard done", flush=True)
