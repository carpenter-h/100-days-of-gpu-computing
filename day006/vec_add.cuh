#pragma once

__global__ void add_kernel(const float* A, const float* B, float* C, int n) {


    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {

        C[i] = A[i] + B[i];

    }


}


void vecAddCPU(const float* A, const float* B, float* C, int n) {
    for (int i = 0; i < n; i++) {
        C[i] = A[i] + B[i];
    }
}
