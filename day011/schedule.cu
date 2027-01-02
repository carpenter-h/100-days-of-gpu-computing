#include <vector>
#include <cstdio>
#include "../day006/vec_add.cuh"

__global__ void extractEndpoints(const float* C, float* endpoints, int n) {

    int b = blockIdx.x;
    int threads = blockDim.x;

    if (threadIdx.x == 0) {
        int idx = min(n, (b + 1) * threads) - 1;
        endpoints[b] = C[idx];
    }

}


#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if (err != cudaSuccess) {                             \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                         __FILE__, __LINE__,                   \
                         cudaGetErrorString(err));             \
            goto cleanup;                                     \
        }                                                     \
    } while (0)

int main() {
    int status = 1;

    // problem size

    const int n = 1003;
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;


    // allocate and initialize host arrays
    std::vector<float> endpoints_expected = {256, 512, 768, 1003};
    std::vector<float> A(n), B(n, 1), C(n), C_expected(n), endpoints(blocks);
    for (int i = 0; i < n; i++) {
        A[i] = i;
    }

    // allocate device memory
    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;
    float* d_endpoints = nullptr;

    size_t bytes = n * sizeof(float);
    size_t endpoint_bytes = blocks * sizeof(float);

    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMalloc(&d_endpoints, endpoint_bytes));

    // copy inputs
    CUDA_CHECK(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice));

    // launch kernels
    add_kernel<<<blocks, threads>>>(d_A, d_B, d_C, n);
    CUDA_CHECK(cudaGetLastError());
    extractEndpoints<<<blocks, threads>>>(d_C, d_endpoints, n);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaDeviceSynchronize());


    // copy back
    CUDA_CHECK(cudaMemcpy(endpoints.data(), d_endpoints, endpoint_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(C.data(), d_C, bytes, cudaMemcpyDeviceToHost));


    // verify results
    
    
    vecAddCPU(A.data(), B.data(), C_expected.data(), n);

    for (int i = 0; i < n; i++) {
        if (C_expected[i] != C[i]) {
            goto cleanup;
        }
    }
    for (int b = 0; b < blocks; b++) {
        if (endpoints_expected[b] != endpoints[b]) {
            goto cleanup;
        }
    }

    status = 0;

cleanup:
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C); cudaFree(d_endpoints);

    return status;
}