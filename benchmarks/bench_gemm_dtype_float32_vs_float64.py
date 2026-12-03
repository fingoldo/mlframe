import time, numpy as np, cupy as cp
n=10000; k=50; rows=32
rng=np.random.default_rng(0)
def sync(): cp.cuda.Device().synchronize()
def T(f,reps=30):
    f(); sync(); t=time.perf_counter()
    for _ in range(reps): f()
    sync(); return (time.perf_counter()-t)/reps*1000
for dt in (cp.float64, cp.float32):
    s = cp.asarray(rng.choice([-1.0, 1.0], size=(k, n))).astype(dt)
    st = cp.asarray(rng.standard_normal((n, rows))).astype(dt)
    print(dt.__name__, f"GEMM (k,n)@(n,rows): {T(lambda: s @ st):.3f} ms")
