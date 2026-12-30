#include "LU.cpp"
#include <cstdio>

__global__ void solve_kernel(float* A, int* piv, int* info, float* b, int n, int batch){
    int i= blockIdx.x * blockDim.x + threadIdx.x;
    if(i>=batch) return;
    lu_factor(A+(size_t)n*n*i,piv+(size_t)n*i,info+i,n);
    if(!info[i])solve_LU(A+(size_t)n*n*i,piv+(size_t)n*i,b+(size_t)n*i,n);
}

void solve_batch_cuda(float* A, int* piv, int* info, float* b, int n, int batch){
    size_t bytes_A = (size_t)batch*n*n*sizeof(float);
    size_t bytes_piv = (size_t)batch*n*sizeof(int);
    size_t bytes_info = (size_t)batch*sizeof(int);
    size_t bytes_b = (size_t)batch*n*sizeof(float);

    float *d_A,*d_b;
    int *d_piv,*d_info;
    cudaMalloc(&d_A, bytes_A);
    cudaMalloc(&d_piv, bytes_piv);
    cudaMalloc(&d_info, bytes_info);
    cudaMalloc(&d_b, bytes_b);
    
    cudaMemcpy(d_A, A, bytes_A, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, bytes_b, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (batch+threads-1)/threads;

    solve_kernel<<<blocks,threads>>>(d_A,d_piv,d_info,d_b,n,batch);
    cudaError_t err = cudaDeviceSynchronize();
    if(err != cudaSuccess) fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    
    cudaMemcpy(info, d_info, bytes_info, cudaMemcpyDeviceToHost);
    cudaMemcpy(b, d_b, bytes_b, cudaMemcpyDeviceToHost);

    cudaFree(d_A);
    cudaFree(d_b);
    cudaFree(d_info);
    cudaFree(d_piv);
}