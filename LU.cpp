#pragma once
#include<cmath>
void sub_rows(float* r1,const float* r2,float w, int k){
    for(int i=0;i<k;i++){
        r1[i]-=r2[i]*w;
    }
}

void reduce_rows(float* r1,const float* r2, int k){
    float w =(*r1)/(*r2);
    *r1=w; 
    sub_rows(r1+1,r2+1,w,k-1);
}

int find_pivot(const float* M, int k, int n){
    float max_abs=0.0f;
    int max_idx=-1;
    for(int i=k;i<n;i++){
        float M_abs = std::abs(M[i*n+k]);
        if(M_abs>max_abs){
            max_abs=M_abs;
            max_idx=i;
        }
    }
    return max_idx;
}

void swap_rows(float* r1, float* r2, int k){
    for(int i=0;i<k;i++){
        float tmp=r1[i];
        r1[i]=r2[i];
        r2[i]=tmp;
    }
}

void lu_factor(float* M, int* piv, int* info, int n){
    *info=0;
    for(int i=0;i<n;i++){
        int pivot = find_pivot(M,i,n);
        if(pivot<0){
           *info=i+1;
           return;
        }
        piv[i]=pivot;
        if(pivot!=i)swap_rows(&M[n*pivot],&M[n*i],n);
        for(int j=i+1;j<n;j++){
            reduce_rows(&M[n*j+i],&M[n*i+i],n-i);
        }
    }
}

void lu_factor_batch(float* A, int* piv, int* info, int n, int batch){
    #pragma omp parallel for
    for(int i=0;i<batch;i++){
        lu_factor(A+(size_t)n*n*i,piv+(size_t)n*i,info+i,n);
    }
}

void pivot_b(const int* piv, float* b, int n){
    for(int i=0;i<n;i++){
        float tmp = b[i];
        b[i]=b[piv[i]];
        b[piv[i]]=tmp;
    }
}

void solve_L(const float* LU,float* b, int n){
    for(int i=0;i<n;i++){
        for(int j=i+1;j<n;j++){
            b[j]-=LU[j*n+i]*b[i];
        }
    }
}

void solve_U(const float* LU,float* b, int n){
    for(int i=n-1;i>=0;i--){
        b[i]/=LU[i*n+i];
        for(int j=i-1;j>=0;j--){
            b[j]-=LU[j*n+i]*b[i];
        }
    }
}

void solve_LU(const float* LU, const int* piv, float* b, int n){
    pivot_b(piv,b,n);
    solve_L(LU,b,n);
    solve_U(LU,b,n);
}

void solve_batch_LU(const float* LU, const int* piv, int* info, float* b, int n,int batch){
    #pragma omp parallel for
    for(int i=0;i<batch;i++){
        if(!info[i])solve_LU(LU+(size_t)n*n*i,piv+(size_t)n*i,b+(size_t)n*i,n);
    }
}

void solve_batch(float* A, int* piv, int* info, float* b, int n, int batch){
    #pragma omp parallel for
    for(int i=0;i<batch;i++){
        lu_factor(A+(size_t)n*n*i,piv+(size_t)n*i,info+i,n);
        if(!info[i])solve_LU(A+(size_t)n*n*i,piv+(size_t)n*i,b+(size_t)n*i,n);
    
    }
}
