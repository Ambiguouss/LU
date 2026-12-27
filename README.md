# Batched LU

Solves many small linear systems Ax = b at once, using LU decomposition
with partial pivoting, in C++ and OpenMP.

## Results

Systems solved per second, batch of 100,000:

| n  | 1 thread | 4 threads | 8 threads |
|----|----------|-----------|-----------|
| 4  | 11.9M    | 39.7M     | 38.6M     |
| 8  | 3.35M    | 9.67M     | 10.1M     |
| 16 | 903k     | 2.66M     | 2.82M     |
| 32 | 233k     | 672k      | 738k      |

Intel i7-8565U (4 cores, 8 threads), g++ -O3 -march=native, single
precision, fastest of at least 5 runs.

Small batches see only 1.8x improvement of 4 threads, likely because of the constant load related to starting the thread.
Bigger batches see expected 2.9x improvement over 4 threads.
### Improvements 
The first version factored the whole batch and then solved it. The current version solves each equation in a single pass.

| Case                          | Original version | Improved version | Change |
|-------------------------------|-----------|----------|--------|
| n=32, batch 100,000, 1 thread | 209k      | 233k     | +11%   |
| n=4, batch 100, 4 threads     | 19.6M     | 24.8M    | +27%   |
| n=4, batch 100, 1 thread      | 15.5M     | 13.8M    | -11%   |

Running the improved version is 11% faster for large batches for n=32, likely because keeping the matrix in the cache avoids loading it from main memory a second time..
I don't know why the last case got slower, I will see if it stays that way in the future runs.

## Run

    make test       # check correctness
    make results    # run the benchmarks

## Correctness
The correctness is tested on random matrices by calculating |Ax - b| / (|A| |x| n eps) (similarly to LAPACK). All the values are below 1, which is explainable by the rounding errors.

## Next steps
Add a CUDA version and compare it with the CPU one.
