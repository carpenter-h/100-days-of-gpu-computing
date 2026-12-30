#include <cstdio>
#include <random>
#include <vector>
#include "../day006/vec_add.cuh"

bool runCase(int n, int threads) {

    if (n == 0) {
        printf("n=%d threads=%d blocks=0, unused=0 PASS (empty) \n", n, threads);
        return true;
    }
    
    int blocks = (n + threads - 1) / threads;
    int totalThreads = blocks * threads;
    int unusedThreads = totalThreads - n;
    size_t bytes = n * sizeof(float);

    // Create vectors, random num generator, etc.
    std::vector<float> A(n), B(n), expected(n), actual(n);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (int i = 0; i < n; i++) {
        A[i] = dist(gen);
        B[i] = dist(gen);
    }
    vecAddCPU(A.data(), B.data(), expected.data(), n);

    // Allocate GPU memory
    float* dA = nullptr;
    float* dB = nullptr;
    float* dC = nullptr;

    cudaError_t err = cudaMalloc(&dA, bytes);
    if (err != cudaSuccess) {
        printf("CUDA error: %s (code %d)\n", cudaGetErrorString(err), err);
        return false;
    }

    err = cudaMalloc(&dB, bytes);
    if (err != cudaSuccess) {
        printf("CUDA error: %s (code %d)\n", cudaGetErrorString(err), err);
        cudaFree(dA);
        return false;
    }

    err = cudaMalloc(&dC, bytes);
    if (err != cudaSuccess) {
        printf("CUDA error: %s (code %d)\n", cudaGetErrorString(err), err);
        cudaFree(dA); cudaFree(dB);
        return false;
    }


    auto cleanup = [&]() {
        cudaFree(dA);
        cudaFree(dB);
        cudaFree(dC);
    };


    // Copy A and B
    err = cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        printf("CUDA error: %s (code %d)\n", cudaGetErrorString(err), err);
        cleanup();
        return false;
    }

    err = cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        printf("CUDA error: %s (code %d)\n", cudaGetErrorString(err), err);
        cleanup();
        return false;
    }

    err = cudaMemset(dC, 0, bytes);
    if (err != cudaSuccess) {
        printf("CUDA error: %s (code %d)\n", cudaGetErrorString(err), err);
        cleanup();
        return false;
    }

    // Launch kernel
    add_kernel<<<blocks, threads>>>(dA, dB, dC, n);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s (code %d)\n", cudaGetErrorString(err), err);
        cleanup();
        return false;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("CUDA error: %s (code %d)\n", cudaGetErrorString(err), err);
        cleanup();
        return false;
    }

    // Copy result back to host
    err = cudaMemcpy(actual.data(), dC, bytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        printf("CUDA error: %s (code %d)\n", cudaGetErrorString(err), err);
        cleanup();
        return false;
    }

    cleanup();

    // Check
    for (int i  = 0; i < n; i++) {

        if (actual[i] != expected[i]) {
            printf("Mismatch at index %d. Expected %.3f got %.3f. Block count: %d thread count: %d. FAIL. \n", i, expected[i],
            actual[i], blocks, threads);
            return false;
        }
    }

    printf("PASS: n=%d, blocks=%d, threads=%d (unused=%d) \n", n, blocks, threads, unusedThreads);

    return true;

}

int main() {
    std::vector<int> blockSizes = {128, 256};
    std::vector<int> lengths = {0, 1, 255, 256, 257, 1000003};

    int passed = 0;
    int total = 0;

    for (int threads: blockSizes) {
        for (int n: lengths) {
            total += 1;
            if (runCase(n, threads)) {
                passed += 1;
            }
        }
    }

    if (passed == total) {
        printf("SUCCESS! All %d test cases passed. \n", total);
        return 0;
    } else {
        printf("FAILED! %d out of %d test cases passed. \n", passed, total);
        return 1;
    }
}