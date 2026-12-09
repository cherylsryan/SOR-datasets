# SOR-datasets

External `.csv` datasets used for benchmarking the **Sequential**, **OpenMP**, **MPI**, and **CUDA** implementations of the Red-Black Successive Over-Relaxation (SOR) linear solver ($Ax = b$).

## 1. Repository Overview
- **Repository:** `https://github.com/cherylsryan/SOR-datasets`
- **Total Datasets:** ~110 `.csv` files covering problem sizes from $N = 50$ (~400 B) up to $N = 10,000,000$ (~80 MB), including 6 key anchor sizes (`500`, `1,000`, `10,000`, `100,000`, `1,000,000`, and `10,000,000`).
- **Purpose:** Provides identical external input datasets across all four solver implementations (Sequential, OpenMP, MPI, and CUDA) without bundling large data files inside the project submission archive.

## 2. Dataset Format
- Plain-text `.csv` files containing $N$ finite double-precision floating-point values (`double`, 8 bytes per element).
- Each file stores the right-hand side vector $b = [b_0, b_1, \dots, b_{N-1}]^T$ for the tridiagonal system $4x_i - x_{i-1} - x_{i+1} = b_i$.
- The solver executables dynamically determine the matrix dimension $N \times N$ from the number of numeric entries read from the `.csv` file.

## 3. Automated Download Usage
These datasets are automatically downloaded at runtime by the project's Python benchmarking scripts using raw GitHub URLs before being fed one-by-one into each executable:

## 4. Automated Result Collection (Python)
A companion Python automation script (along with scripts for Sequential, OpenMP, and MPI) automatically downloads these `.csv` datasets from this repository, feeds each file one-by-one into the compiled solver executable across multiple runs, and exports the aggregated execution timings and iteration counts into a summary `.csv` file for performance plotting.
