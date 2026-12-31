#include <cstdio>
#include <vector>
#include <cuda_runtime.h>


int check(const unsigned char* expected,
          const unsigned char* actual, int n) {

    int mismatches = 0;
    for (int i = 0; i < n; i++) {

        if (expected[i] != actual[i]) {

            printf("Mismatched at index %d, expected %d, actual %d\n",
                i, expected[i], actual[i]);

            mismatches += 1;
        }
    }

    return mismatches;

}

void grayscaleCPU(const unsigned char* rgb,
                  unsigned char* gray,
                  int width,
                  int height) {


    for (int row = 0; row < height; row++) {
        for (int col = 0; col < width; col++) {

            int i = row * width + col;

            gray[i] = (rgb[3 * i] * 30 +
                    rgb[3 * i + 1] * 59 + 
                    rgb[3 * i + 2] * 11) / 100;
        }
    }

}

__global__ void grayscaleGPU(const unsigned char* rgb,
                             unsigned char* gray,
                             int width,
                             int height) {

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int i = row * width + col;

    if (row >= height || col >= width) return;

    gray[i] = (rgb[3 * i] * 30 + 
        rgb[3 * i + 1] * 59 + 
        rgb[3 * i + 2] * 11) / 100;


}

int main() {

    const int width = 37;
    const int height = 19;

    const int n = width * height;

    std::vector<unsigned char> rgb(3 * n);
    std::vector<unsigned char> expected(n);
    std::vector<unsigned char> actual(n);

    for (int row = 0; row < height; row++) {
        for (int col = 0; col < width; col++) {

            int i = row * width + col;
            rgb[3 * i] = col;
            rgb[3 * i + 1] = row;
            rgb[3 * i + 2] = 100;
        }
    }

    // Overwrite corners

    int top_left = 0;
    int top_right = width - 1;
    int bottom_left = (height - 1) * width;
    int bottom_right = n - 1;

    rgb[3 * top_left] = 255;
    rgb[3 * top_left + 1] = 0;
    rgb[3 * top_left + 2] = 0;

    rgb[3 * top_right] = 0;
    rgb[3 * top_right + 1] = 255;
    rgb[3 * top_right + 2] = 0;

    rgb[3 * bottom_left] = 0;
    rgb[3 * bottom_left + 1] = 0;
    rgb[3 * bottom_left + 2] = 255;

    rgb[3 * bottom_right] = 255;
    rgb[3 * bottom_right + 1] = 255;
    rgb[3 * bottom_right + 2] = 255;

    // 1. Compute CPU reference results

    grayscaleCPU(rgb.data(), expected.data(), width, height);

    // 2. Declare device pointers

    unsigned char* d_rgb = nullptr;
    unsigned char* d_gray = nullptr;

    // 3. Allocate GPU memory

    size_t bytes_rgb = 3 * n * sizeof(unsigned char);
    size_t bytes_gray = n * sizeof(unsigned char);

    cudaError_t err = cudaMalloc(&d_rgb, bytes_rgb);
    
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate device memory for RGB input.\n");
        return 1;
    }

    err = cudaMalloc(&d_gray, bytes_gray);
    
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate device memory for gray output.\n");
        cudaFree(d_rgb);
        d_rgb = nullptr;
        return 1;
    }

    // 4. Copy RGB input to GPU

    err = cudaMemcpy(d_rgb, rgb.data(), bytes_rgb, cudaMemcpyHostToDevice);

    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to copy RGB input to device. \n");
        cudaFree(d_gray);
        d_gray = nullptr;
        cudaFree(d_rgb);
        d_rgb = nullptr;
        return 1;
    }

    // 5. Define block and grid dimensions

    dim3 block(16, 16);
    dim3 grid( (width - 1) / block.x + 1, (height - 1) / block.y + 1);

    // 6. Launch kernel

    grayscaleGPU<<<grid, block>>>(d_rgb, d_gray, width, height);

    // 7. Check launch and execution errors

    err = cudaGetLastError();

    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to launch kernel.");
        cudaFree(d_gray);
        d_gray = nullptr;
        cudaFree(d_rgb);
        d_rgb = nullptr;
        return 1;
    }

    err = cudaDeviceSynchronize();

    if (err != cudaSuccess) {
        fprintf(stderr, "Kernel execution failed: %s\n",
                cudaGetErrorString(err));
        cudaFree(d_gray);
        cudaFree(d_rgb);
        return 1;
    }

    // 8. Copy grayscale output back to CPU

    err = cudaMemcpy(actual.data(), d_gray, bytes_gray, cudaMemcpyDeviceToHost);

    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to copy grayscale output to host.\n");
        cudaFree(d_gray);
        d_gray = nullptr;
        cudaFree(d_rgb);
        d_rgb = nullptr;
        return 1;
    }

    // 9. Free GPU memory

    cudaFree(d_gray);
    d_gray = nullptr;
    cudaFree(d_rgb);
    d_rgb = nullptr;
    
    // 10. Compare expected and actual results

    int mismatches = check(expected.data(), actual.data(), n);

    // 11. Print mismatches and four corner values

    if (mismatches == 0) {
        printf("PASS: Results match.\n");
    } else {
        printf("FAIL: Found %d mismatches.\n", mismatches);
    }

    printf("Top left: %d \n", actual[top_left]);
    printf("Top right: %d \n", actual[top_right]);
    printf("Bottom left: %d \n", actual[bottom_left]);
    printf("Bottom right: %d \n", actual[bottom_right]);

    return mismatches;
    

}