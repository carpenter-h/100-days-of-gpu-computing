#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

void blurCPU(const unsigned char* input, unsigned char* output, int width, int height) {


    for (int row = 0; row < height; row++) {
        for (int col = 0; col < width; col++) {
            
            int sum = 0;
            int count = 0;

            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    int neighbor_row = row + dy;
                    int neighbor_col = col + dx;

                    if (neighbor_row >= 0 && neighbor_row < height &&
                        neighbor_col >= 0 && neighbor_col < width) {
                            
                        sum += input[neighbor_row * width + neighbor_col];
                        count += 1;
                            
                    }
                }
            }

            output[row * width + col] = sum / count;

        }
    }
}

__global__ void blurGPU(const unsigned char* input, unsigned char* output, int width, int height) {


    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    int sum = 0;
    int count = 0;


    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int neighbor_row = row + dy;
            int neighbor_col = col + dx;

            if (neighbor_row >= 0 && neighbor_row < height &&
                neighbor_col >= 0 && neighbor_col < width) {
                            
                sum += input[neighbor_row * width + neighbor_col];
                count += 1;
                            
            }
        }
    }

    output[row * width + col] = sum / count;
}

bool runCase(const std::vector<unsigned char>& input, int width, int height, const std::vector<unsigned char>& known) {

    int n = width * height;
    size_t bytes = n * sizeof(unsigned char);

    std::vector<unsigned char> expected(n);
    std::vector<unsigned char> actual(n);

    blurCPU(input.data(), expected.data(), width, height);

    if (!known.empty() && expected != known) {
        std::printf("CPU reference is incorrect\n");
        return false;
    }

    unsigned char* d_input;
    unsigned char* d_output;

    cudaError_t err = cudaMalloc(&d_input, bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate device memory for input: %s\n",
                    cudaGetErrorString(err));
        return false;
    }

    err = cudaMalloc(&d_output, bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate device memory for output: %s\n",
                    cudaGetErrorString(err));
        cudaFree(d_input);
        d_input = nullptr;
        return false;
    }
    
    err = cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to copy input data to device: %s\n",
                    cudaGetErrorString(err));
        cudaFree(d_input);
        cudaFree(d_output);
        d_input = nullptr;
        d_output = nullptr;
        return false;
    }

    dim3 block(16, 16);
    dim3 grid( (width - 1) / block.x + 1, (height - 1) / block.y + 1);

    blurGPU<<<grid, block>>>(d_input, d_output, width, height);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to launch blur kernel: %s\n", cudaGetErrorString(err));
        cudaFree(d_input);
        cudaFree(d_output);
        d_input = nullptr;
        d_output = nullptr;
        return false;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to synchronize device: %s\n", cudaGetErrorString(err));
        cudaFree(d_input);
        cudaFree(d_output);
        d_input = nullptr;
        d_output = nullptr;
        return false;
    }

    err = cudaMemcpy(actual.data(), d_output, bytes, cudaMemcpyDeviceToHost);

    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to copy output data from device: %s\n", cudaGetErrorString(err));
        cudaFree(d_input);
        cudaFree(d_output);
        d_input = nullptr;
        d_output = nullptr;
        return false;
    }


    cudaFree(d_input);
    cudaFree(d_output);
    d_input = nullptr;
    d_output = nullptr;


    for (int i = 0; i < n; i++) {

        if (actual[i] != expected[i]) {
            return false;
        }
    }

    return true;

    
}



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



bool runPipeline(const std::vector<unsigned char>& rgb,
                 int width, int height) {

    int n = width * height;

    size_t bytes_rgb = 3 * n * sizeof(unsigned char);
    size_t bytes_gray = n * sizeof(unsigned char);

    std::vector<unsigned char> gray(n);
    std::vector<unsigned char> expected(n);
    std::vector<unsigned char> actual(n);

    grayscaleCPU(rgb.data(), gray.data(), width, height);

    blurCPU(gray.data(), expected.data(), width, height);

    // GPU implementation

    unsigned char* d_rgb = nullptr;
    unsigned char* d_gray = nullptr;

    cudaError_t err = cudaMalloc(&d_rgb, bytes_rgb);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate device memory for rgb: %s\n",
                    cudaGetErrorString(err));
        return false;
    }

    err = cudaMalloc(&d_gray, bytes_gray);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate device memory for gray: %s\n",
                    cudaGetErrorString(err));
        cudaFree(d_rgb);
        d_rgb = nullptr;
        return false;
    }

    err = cudaMemcpy(d_rgb, rgb.data(), bytes_rgb, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to copy rgb data to device: %s\n", cudaGetErrorString(err));
        cudaFree(d_rgb);
        cudaFree(d_gray);
        d_rgb = nullptr;
        d_gray = nullptr;
        return false;
    }


    dim3 block(16, 16);
    dim3 grid( (width - 1) / block.x + 1, (height - 1) / block.y + 1);


    grayscaleGPU<<<grid, block>>>(d_rgb, d_gray, width, height);

    err = cudaGetLastError();

    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to launch kernel.");
        cudaFree(d_gray);
        d_gray = nullptr;
        cudaFree(d_rgb);
        d_rgb = nullptr;
        return false;
    }

    blurGPU<<<grid, block>>>(d_gray, d_rgb, width, height);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to launch blur kernel: %s\n",
                cudaGetErrorString(err));
        cudaFree(d_gray);
        cudaFree(d_rgb);
        return false;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to synchronize device: %s\n",
                cudaGetErrorString(err));
        cudaFree(d_gray);
        cudaFree(d_rgb);
        return false;
    }

    err = cudaMemcpy(actual.data(), d_rgb, bytes_gray,
                cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to copy blur results from device: %s\n",
                cudaGetErrorString(err));
        cudaFree(d_gray);
        cudaFree(d_rgb);
        return false;
    }

    cudaFree(d_gray);
    cudaFree(d_rgb);
    d_gray = nullptr;
    d_rgb = nullptr;

    return actual == expected;


}




int main() {

    // Test 1: 3 x 3 image
    std::vector<unsigned char> input1 = {
        180, 0, 0,
          0, 0, 0,
          0, 0, 0
    };

    bool passed = true;

    // Add in known results
    std::vector<unsigned char> known1 = {
        45, 30, 0,
        30, 20, 0,
        0,  0, 0
    };

    std::vector<unsigned char> known2(37 * 19, 100);

    // Run test 1 and print PASS or FAIL
    if (runCase(input1, 3, 3, known1)) {
        printf("Test 1 PASSED\n");
    } else {
        passed = false;
        printf("Test 1 FAILED\n");
    }

    // Test 2: 37 x 19 image filled with 100
    std::vector<unsigned char> input2(37 * 19, 100);

    // Run test 2 and print PASS or FAIL
    if (runCase(input2, 37, 19, known2)) {
        printf("Test 2 PASSED\n");
    } else {
        passed = false;
        printf("Test 2 FAILED\n");
    }

    // Test 3: RGB -> Grayscale -> Blur

    const int width = 37;
    const int height = 19;
    const int n = width * height;

    std::vector<unsigned char> rgb(3 * n);

    // Initialize RGB values using Day 9's nested loops
    for (int row = 0; row < height; row++) {
        for (int col = 0; col < width; col++) {

            int i = row * width + col;
            rgb[3 * i] = col;
            rgb[3 * i + 1] = row;
            rgb[3 * i + 2] = 100;
        }
    }

    // Overwrite the four corners using Day 9's values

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

    // Call runPipeline()
    bool res = runPipeline(rgb, width, height);

    // Print whether Test 3 passed or failed

    if (res) {
        printf("Test 3 PASSED\n");
    } else {
        passed = false;
        printf("Test 3 FAILED\n");
    }

    return passed ? 0 : 1;
}


