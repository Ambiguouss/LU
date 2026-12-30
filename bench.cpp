#include <cmath>
#include <random>
#include <vector> 
#include <cstdio>
#include <chrono>
#include <algorithm>

#ifdef __CUDACC__
#include "LU.cu"
#define SOLVE solve_batch_cuda
#else
#include "LU.cpp"
#define SOLVE solve_batch
#endif


void bench(int n, int batch, unsigned seed){
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> A((size_t)batch*n*n), b((size_t)batch*n);
    std::vector<int> piv((size_t)batch*n), info(batch);
    for(auto& v : A) v = dist(gen);
    for(auto& v : b) v = dist(gen);
    double best = 1e30;
    double total=0.0;
    std::vector<float> A_cpy;
    std::vector<float> b_cpy;
    for(int r=0;r<5 || total < 0.5;r++){
        A_cpy = A;
        b_cpy = b;
        auto t0 = std::chrono::steady_clock::now();
        SOLVE(A_cpy.data(), piv.data(), info.data(), b_cpy.data(), n, batch);
        auto t1 = std::chrono::steady_clock::now();
        double time =std::chrono::duration<double>(t1-t0).count();
        best = std::min(best, time);
        total+=time;
    }
    fprintf(stderr, "check: %f\n", b_cpy[0]);
    printf("%d,%d,%.0f\n", n, batch, batch/best);
}

int main(){
    printf("n,batch,systems_per_sec\n");
    for(int n : {4, 8, 16, 32})
        for(int batch : {100, 1000, 10000, 100000})
            bench(n, batch, 42);
}