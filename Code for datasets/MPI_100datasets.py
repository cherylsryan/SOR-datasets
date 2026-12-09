
import subprocess
import numpy as np
import pandas as pd
import os
import shutil

RUNS = 5
PROCESSES = 8

anchors = [500, 1000, 10000, 100000, 1000000, 10000000]
generated = np.geomspace(50, 10_000_000, num=105, dtype=int)
SIZES = sorted(set(anchors).union(generated))

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(BASE_DIR, "SOR_MPI.exe")
OUTPUT = os.path.join(BASE_DIR, "mpi_100datasets.csv")
MPIEXEC = shutil.which("mpiexec")

if not os.path.isfile(EXE):
    raise FileNotFoundError(f"SOR_MPI.exe not found: {EXE}")

if MPIEXEC is None:
    raise FileNotFoundError(
        "mpiexec not found. Please check your Microsoft MPI installation and PATH."
    )

print(f"Total dataset sizes: {len(SIZES)}")
print(f"Minimum N: {SIZES[0]}")
print(f"Maximum N: {SIZES[-1]}")
print(f"MPI Processes: {PROCESSES}")
print(f"Runs per N: {RUNS}")
print(f"Total executions: {len(SIZES) * RUNS}")

print("\nPerforming warm-up run...")
subprocess.run(
    [MPIEXEC, "-n", str(PROCESSES), EXE, "500"],
    capture_output=True,
    text=True,
    check=True
)
print("Warm-up completed.")

rows = []

for index, n in enumerate(SIZES, 1):
    times = []
    iterations = []
    residuals = []

    print(f"\nDataset {index}/{len(SIZES)} | N = {n:,}")

    for run in range(1, RUNS + 1):
        result = subprocess.run(
            [MPIEXEC, "-n", str(PROCESSES), EXE, str(n)],
            capture_output=True,
            text=True,
            check=True
        )

        output_lines = result.stdout.strip().splitlines()
        values = None

        for line in reversed(output_lines):
            parts = [item.strip() for item in line.split(",")]

            if len(parts) == 5:
                try:
                    int(parts[0])
                    int(parts[1])
                    int(parts[2])
                    float(parts[3])
                    float(parts[4])
                    values = parts
                    break
                except ValueError:
                    continue

        if values is None:
            raise ValueError(
                f"Cannot find valid MPI result in output:\n{result.stdout}"
            )

        result_n = int(values[0])
        result_processes = int(values[1])
        iteration = int(values[2])
        execution_time = float(values[3])
        residual = float(values[4])

        if result_n != n:
            raise ValueError(f"Expected N={n}, received N={result_n}")

        if result_processes != PROCESSES:
            raise ValueError(
                f"Expected {PROCESSES} processes, "
                f"received {result_processes}"
            )

        times.append(execution_time)
        iterations.append(iteration)
        residuals.append(residual)

        print(
            f"Run {run}/{RUNS} | "
            f"Iterations: {iteration} | "
            f"Time: {execution_time:.4f} ms | "
            f"Residual: {residual:.8f}"
        )

    median_time = float(np.median(times))
    average_time = float(np.mean(times))
    median_iterations = int(np.median(iterations))
    median_residual = float(np.median(residuals))

    rows.append({
        "N": n,
        "Approx_Bytes": n * 8,
        "Workers": PROCESSES,
        "Iterations": median_iterations,
        "Median_Execution_Time_ms": round(median_time, 4),
        "Average_Execution_Time_ms": round(average_time, 4),
        "Residual": median_residual
    })

    print(f"Median Time: {median_time:.4f} ms")
    print(f"Average Time: {average_time:.4f} ms")

df = pd.DataFrame(rows)

df.to_csv(OUTPUT, index=False, float_format="%.8f")

print("\nMPI benchmarking completed.")
print(f"CSV saved to: {OUTPUT}")
print(f"Total rows saved: {len(df)}")
