import subprocess, re
import numpy as np
import pandas as pd

RUNS = 5                      
BLOCK = 64

# 1. Generate 100 unique N values (from ~400 B up to ~120 MB) 
anchors = [500, 1000, 10000, 100000, 1000000, 10000000]
generated = np.geomspace(50, 10_000_000, num=105, dtype=int)
SIZES = sorted(set(anchors).union(generated))  # ~106 unique datasets, min=50, max=10,000,000

print(f"Benchmarking {len(SIZES)} dataset sizes: min N={SIZES[0]}, max N={SIZES[-1]}")

# 2. Warm-up run (initializes CUDA context, result ignored)
subprocess.run(["./sor_cuda", "500", str(BLOCK)], capture_output=True, text=True)

rows = []
for idx, n in enumerate(SIZES, 1):
    s_times, t_times = [], []
    for _ in range(RUNS):
        out = subprocess.run(["./sor_cuda", str(n), str(BLOCK)], capture_output=True, text=True).stdout
        it = int(re.search(r"Iterations:\s*(\d+)", out).group(1))
        s_times.append(float(re.search(r"solver loop only\):\s*([\d.]+)", out).group(1)))
        t_times.append(float(re.search(r"transfers\):\s*([\d.]+)", out).group(1)))

    s, t = sum(s_times) / RUNS, sum(t_times) / RUNS
    rows.append({
        "N": int(n),
        "Approx_Bytes": int(n) * 8,  # 8 bytes per double
        "Iteration": it,
        "CUDA solver (ms)": round(s, 4),
    })

    if idx % 20 == 0:
        print(f"Completed {idx}/{len(SIZES)} sizes...")

df = pd.DataFrame(rows)
df.to_csv("cuda_block64_100datasets.csv", index=False)
display(df.head(10).style.hide(axis="index"))