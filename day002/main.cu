#include <cuda_runtime.h>
#include <iostream>

int main() {

    int count = 0;
    
    cudaError_t result = cudaGetDeviceCount(&count);

    if (result != cudaSuccess) {

        printf("Not successful: %s\n", cudaGetErrorString(result));

        return 1;
    
    } else if (count == 0) {

        printf("Successful, but there is no GPU: %d\n", count);

        return 1;
    } else {

        printf("Successful: %d\n", count);
    }

    
    return 0;
}