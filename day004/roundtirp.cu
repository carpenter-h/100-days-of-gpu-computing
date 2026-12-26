#include <cstdio>
#include <cuda_runtime.h>
#include <vector>
#include <random>


bool check(const float* expected, const float* actual, int n) {

    for (int i = 0; i < n; i++) {

        if (expected[i] != actual[i]) {

            std::printf(
                "Mismatch at index %d: expected %f, actual %f\n",
                i, expected[i], actual[i]);

            return false;
        }
    }

    return true;
}


int main() {


    // Exercise 1
    int n = 1003;

    std::vector<float> input(n);

    std::vector<float> returned(n, 999.0f);

    size_t bytes = input.size() * sizeof(float);

    float* d = nullptr;

    // Exercise 2
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (int i = 0; i < n; i++) {

        input[i] = dist(gen);
    }

    for (int i = 0; i < 5; i++) {

        printf("input[%d] = %f, returned[%d] = %f\n",
            i, input[i], i, returned[i]);
    }

    // Exercise 3

    cudaError_t err = cudaMalloc(&d, bytes);

    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate d on the GPU: %s\n",
            cudaGetErrorString(err));
        return 1;
    }

    printf("GPU memory address: %p\n", (void*)d);

    // Exercise 4

    err = cudaMemcpy(d, input.data(), bytes, cudaMemcpyHostToDevice);

    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to copy: %s\n", cudaGetErrorString(err));
        err = cudaFree(d);
        if (err != cudaSuccess) {
            fprintf(stderr, "Failed to free d: %s\n", cudaGetErrorString(err));
        }
        return 1;
    }

    printf("Copied to device.\n");

    // Exercise 5

    err = cudaMemcpy(returned.data(), d, bytes, cudaMemcpyDeviceToHost);

    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to copy back: %s\n", cudaGetErrorString(err));
        err = cudaFree(d);
        if (err != cudaSuccess) {
            fprintf(stderr, "Failed to free d: %s\n", cudaGetErrorString(err));
        }
        return 1;
    }

    
    printf("Copied to host.\n");

    err = cudaFree(d);

    if (err != cudaSuccess) {

        fprintf(stderr, "Failed to free d: %s\n", cudaGetErrorString(err));

        return 1;
    }

    d = nullptr;

    printf("Freed d.\n");
    for (int i = 0; i < 5; i++) {

        printf("input[%d] = %f, returned[%d] = %f\n",
            i, input[i], i, returned[i]);
    }

    // Exercise 6

    bool res = check(input.data(), returned.data(), n);

    if (!res) {
        return 1;
    }


    printf("Verification passed!\n");
    printf("Elements matched: %d\n", n);
    printf("Bytes per copy: %zu\n", bytes);
    printf("Total bytes transferred: %zu\n", 2 * bytes);
    
    return 0;
}