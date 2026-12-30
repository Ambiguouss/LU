#include <cmath>
#include <cfloat>
#include <random>
#include <vector> 
#include <cstdio>

#ifdef __CUDACC__
#include "LU.cu"
#define SOLVE solve_batch_cuda
#else
#include "LU.cpp"
#define SOLVE solve_batch
#endif

double residual(const float* A, const float* x, const float* b, int n){
    double max_r = 0, norm_A = 0, norm_x = 0;
    for(int i=0;i<n;i++){
        double r = -(double)b[i], row = 0;
        for(int j=0;j<n;j++){
            r   += (double)A[i*n+j] * x[j];
            row += std::fabs((double)A[i*n+j]);
        }
        if(!(std::fabs(r) <= max_r)) max_r = std::fabs(r);
        norm_A = std::fmax(norm_A, row);
        norm_x = std::fmax(norm_x, std::fabs((double)x[i]));
    }
    return max_r / (norm_A * norm_x * n * FLT_EPSILON);
}

double random_test(int n, int batch, unsigned seed){
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> A((size_t)batch*n*n), b((size_t)batch*n);
    std::vector<int> piv((size_t)batch*n), info(batch);
    for(auto& v : A) v = dist(gen);
    for(auto& v : b) v = dist(gen);
    std::vector<float> org_A = A;
    std::vector<float> org_b = b;

    SOLVE(A.data(),piv.data(),info.data(),b.data(),n,batch);
    
    double worst=0.0;
    for(int i=0;i<batch;i++){
        if(info[i]!=0) return -1;
        double res = residual(org_A.data() + (size_t)n*n*i,
                            b.data() + (size_t)n*i,
                            org_b.data() + (size_t)n*i, n);
        if(std::isnan(res))return res;
        if(res>worst)worst=res;
    }
    return worst;
}

int main(){
    bool ok = true;
    for(int n : {1, 2, 3, 4, 8, 16, 32}){
        double worst = random_test(n, 1000, 42);
        bool pass = worst >= 0 && worst < 1;
        printf("n=%2d  worst=%.3f  %s\n", n, worst, pass ? "OK" : "FAIL");
        ok = ok && pass;
    }
    return ok ? 0 : 1;
}