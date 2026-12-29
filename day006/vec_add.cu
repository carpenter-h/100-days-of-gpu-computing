#include <cstdio>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include "add_kernel.cuh"


void vecAddCPU(const float* A, const float* B, float* C, int n) {
    for (int i = 0; i < n; i++) {
        C[i] = A[i] + B[i];
    }
}

int check(const float* expected, const float* actual, int n) {

    int mismatches = 0;
    for (int i = 0; i < n; i++) {

        if (expected[i] != actual[i]) {
            printf("Mismatched at index %d, expected %f, actual %f\n", i, expected[i], actual[i]);
            mismatches += 1;
        }
    }

    return mismatches;

}
int main() {

    int n = 1003;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    size_t bytes = n * sizeof(float);

    std::vector<float> A(n), B(n), expected(n, 0.0f), actual(n, 999.0f);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int i = 0; i < n; i++) {
        A[i] = dist(gen);
        B[i] = dist(gen);
    }

    vecAddCPU(A.data(), B.data(), expected.data(), n);

    printf("Blocks: %d \n", blocks);
    printf("Threads: %d \n", threads);
    printf("Total threads: %d \n", blocks * threads);
    printf("Unused threads: %d \n", blocks * threads - n);
    printf("Bytes per array: %zu \n", bytes);

    // Adding vectors on a GPU

    float* dA = nullptr;
    float* dB = nullptr;
    float* dC = nullptr;

    cudaError_t err = cudaMalloc(&dA, bytes);
    if (err != cudaSuccess) {
        printf("Error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    err = cudaMalloc(&dB, bytes);
    if (err != cudaSuccess) {
        printf("Error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    err = cudaMalloc(&dC, bytes);
    if (err != cudaSuccess) {
        printf("Error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    err = cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        printf("Error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    err = cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        printf("Error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    
    // Launch kernel
    add_kernel<<<blocks, threads>>>(dA, dB, dC, n);

    err = cudaGetLastError();

    if (err != cudaSuccess) {
        printf("Launch failed: %s\n", cudaGetErrorString(err));
        return 1;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("Device sync failed: %s\n", cudaGetErrorString(err));
        return 1;
    }

    // Copy the results back to the CPU
    err = cudaMemcpy(actual.data(), dC, bytes, cudaMemcpyDeviceToHost);

    if (err != cudaSuccess) {
        printf("Copy back failed: %s\n", cudaGetErrorString(err));
        return 1;
    }

    err = cudaFree(dA);
    if (err != cudaSuccess) {
        printf("Error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    err = cudaFree(dB);
    if (err != cudaSuccess) {
        printf("Error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    err = cudaFree(dC);
    if (err != cudaSuccess) {
        printf("Error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    // Check
    int mismatches = check(expected.data(), actual.data(), n);

    printf("Mismatches: %d \n", mismatches);
    return mismatches == 0 ? 0 : 1;

}