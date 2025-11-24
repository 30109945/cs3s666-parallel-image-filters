# cs3s666-parallel-image-filters
# Parallel Image Filters in C++ (CS3S666)


## 1. Overview
This project implements and benchmarks three common image filters:

- **Gaussian blur (5×5)**
- **Separable Gaussian blur (5×1 then 1×5)**
- **Sobel edge detection (3×3)**
  
Each filter is written in three ways:

1. **Sequential C++17 implementation** (`pif_seq`)
2. **Parallel implementation using OpenMP** (`pif_par`)
3. **Concurrent implementation using a custom thread pool (`std::thread`)** (`pif_conc`)

The programs generate a synthetic greyscale image (default 1920×1080), run the selected filters for multiple thread counts, and write timing data to CSV files. These results are then used to calculate \*\*speedup\*\*, \*\*efficiency\*\* and \*\*scalability\*\* against the sequential baseline, as required by the CS3S666 brief.

## 2. Project structure

Expected layout in the project root:

*```text*
*CMakeLists.txt*
*README.md*
*src*
  *pif_seq.cpp    # Sequential baseline (all filters)*
  *pif_par.cpp    # OpenMP parallel version*
  *pif_conc.cpp   # Concurrent version using thread pool*
  
*results         # Created automatically for raw timings*

The CMakeLists.txt builds three separate executables: pif_seq, pif_par, and pif_conc. The code uses C++17, high-resolution timers, and -O3 -march=native -ffast-math for optimised release builds.

## 3. Building (Linux VM, g++ + OpenMP)

Tested environment: Ubuntu Linux VM with CMake and g++ (with OpenMP support).

From the project root (where CMakeLists.txt lives):

*# 1. Configure the build directory*

*cmake -B build -S . -DCMAKE_BUILD_TYPE=Release*

*# 2. Compile all three executables*

*cmake --build build --config Release*

After a successful build this should be seen:

*build/pif_seq*
*build/pif_par*
*build/pif_conc*

If OpenMP is not available, It has to be installed via your package manager (e.g. sudo apt install g++ usually includes it). 

##4. Command-line options

All three executables share the same basic CLI:
*--filter=blur|sobel|both*
Which filters to run (Gaussian, Sobel, or both).
*--width=<int> and --height=<int>*
Image size in pixels (default: 1920×1080).
*--runs=<int>*
Number of repetitions per configuration (default: 5).
*--threads=1,2,4,8*
Thread counts to test (for pif\_par and pif\_conc; ignored by pif\_seq).
Examples use both so the report can compare Gaussian, separable Gaussian, and Sobel in one go.

##5. How to run each version

5.1 Sequential baseline
Runs the filters without any threading. Used as the reference for speedup and efficiency.
*./build/pif_seq --filter=both --width=1920 --height=1080 --runs=5*

Outputs:

benchmark_seq.csv – summary table (average/min/max times per filter)
results/timings_seq.csv – raw per-run timings

5.2 Parallel (OpenMP) version
Uses #pragma omp parallel for over image rows, with configurable thread counts.

*./build/pif_par --filter=both --threads=1,2,4,8 --width=1920 --height=1080 --runs=5*


Outputs:

benchmark_par.csv
results/timings_par.csv
The OpenMP version is designed to be efficient: it uses a parallel loop over rows, avoids locks in the inner loops, and relies on the compiler’s vectorisation plus the aggressive release flags in CMakeLists.txt.


5.3 Concurrent (thread-pool) version

Uses a custom thread pool built from std::thread, a task queue, std::mutex and std::condition\_variable. Rows (or blocks of rows) are pushed as jobs into a shared queue; worker threads pull jobs and run the same filter code as the sequential version.

*./build/pif_conc --filter=both --threads=1,2,4,8 --width=1920 --height=1080 --runs=5*


Outputs:

benchmark_conc.csv
results/timings_conc.csv
This version demonstrates manual concurrent design (task-based, queue-driven execution) and is used to compare OpenMP-style parallelism with a hand-written concurrent solution.


