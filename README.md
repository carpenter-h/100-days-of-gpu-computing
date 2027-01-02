# 100 days of GPU computing

This 100-day course in GPU kernel engineering starts with data parallelism and ends with a benchmark of three stable softmax kernels. Each lab asks for a prediction, a correctness check and evidence for the result.

**[Open the fieldbook](docs/PMPP-100-Day-Fieldbook.md)** · [Printable PDF with interactive checkboxes](docs/PMPP-100-Day-Fieldbook.pdf)

The daily readings pair *Programming Massively Parallel Processors* (4th edition) with the [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html), [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) and NVIDIA profiling guides. Each lesson names the relevant sections, examples or tutorials.

## Curriculum

| Days | Project |
| --- | --- |
| 1–18 | Write and verify vector and image kernels. Map threads to warps and estimate occupancy. |
| 19–36 | Test L2 reuse, bank conflicts and memory bandwidth. Profile kernels and build a roofline model. |
| 37–48 | Optimize matrix multiplication and compare with cuBLAS. |
| 49–66 | Build reductions, scans, histograms, filters, stencils, a radix sort and sparse kernels. |
| 67–82 | Test streams and multi-GPU transfers. Inspect PTX and SASS and try Tensor Core operations. |
| 83–90 | Explore Triton, CUTLASS, CuTe, LayerNorm and attention. |
| 91–100 | Benchmark thread, block and vectorized softmax designs against a double-precision reference. |

I use ChatGPT as a study guide to help me break down tricky concepts and work through each day’s exercises.

## Daily exercises

**11 of 100 days complete.** On [Day 12](docs/PMPP-100-Day-Fieldbook.md#days-1118--gpu-architecture), query device properties with `cudaGetDeviceProperties` and validate candidate block shapes against launch limits.

| Day | Topic | Exercise | Source |
| --- | --- | --- | --- |
| 001 | Data parallelism | Compare independent RGB-to-grayscale conversions with a running sum that depends on the previous result. | [C++](day001/main.cpp) |
| 002 | Device discovery | Count visible GPUs with `cudaGetDeviceCount` and handle errors and zero devices. | [CUDA](day002/main.cu) |
| 003 | CPU reference | Add two vectors and test the result checker by introducing errors at indices 2 and 17. | [C++](day003/main.cpp) |
| 004 | Host–device transfers | Copy 1,003 floats to the GPU and back with `cudaMemcpy`. Verify every value and account for 4,012 bytes each way. | [CUDA](day004/roundtirp.cu) |
| 005 | Thread indexing | Simulate three blocks of four threads for 10 outputs. Use the same bounds check in a CUDA vector addition kernel. | [C++](day005/day005.cpp) · [CUDA](day005/add_kernel.cuh) |
| 006 | Vector addition | Launch `add_kernel` for 1,003 floats across 4 blocks of 256 threads (21 unused), check launch and sync errors, and verify every result against the CPU reference. | [CUDA](day006/vec_add.cu) · [Header](day006/vec_add.cuh) |
| 007 | Block boundaries | Test vector addition across 12 combinations of block sizes (128, 256) and lengths (0, 1, 255, 256, 257, 1,000,003), including empty and boundary edge cases. | [CUDA](day007/boundaries.cu) |
| 008 | 2D thread indexing | Simulate a 3 × 2 grid of 16 × 16 blocks over a 37 × 19 image (1,536 threads: 703 valid writes, 833 skipped) and verify every pixel is written once. | [C++](day008/day008.cpp) |
| 009 | Grayscale conversion | Convert a 37 × 19 RGB image to grayscale on the GPU with a 3 × 2 grid of 16 × 16 blocks, verify every pixel against the CPU reference and check all four corners. | [CUDA](day009/grayscale.cu) |
| 010 | Box blur | Blur grayscale images with a 3 × 3 box filter on the GPU and verify three test cases (3 × 3 corner case, constant 37 × 19 image, and a chained RGB-to-grayscale-to-blur pipeline) against the CPU reference. | [CUDA](day010/blur.cu) |
| 011 | Block scheduling | Chain `add_kernel` and `extractEndpoints` across 4 blocks of 256 threads in the same stream so each block reads its last valid output without cross-block synchronization, and verify all 1,003 sums and 4 endpoints. | [CUDA](day011/schedule.cu) |

## Run the examples

Run these commands from the repository root. The CPU examples for Days 1, 3, 5 and 8 only need a C++ compiler.

```sh
mkdir -p build
c++ -std=c++17 day001/main.cpp -o build/day001 && ./build/day001
c++ -std=c++17 day003/main.cpp -o build/day003 && ./build/day003
c++ -std=c++17 day005/day005.cpp -o build/day005 && ./build/day005
c++ -std=c++17 day008/day008.cpp -o build/day008 && ./build/day008
```

Day 3 deliberately changes the values at indices 2 and 17 in separate tests. The two mismatch messages are expected. The last check should pass after the program restores the value at index 17.

The Day 5 simulation should report one write per index from 0 through 9 and `skipped = 2`. The bounds check prevents threads 10 and 11 from writing past the end of the array.

The Day 8 simulation should report 1,536 total threads, 703 valid threads, 833 skipped threads and 0 incorrectly written pixels.

For Days 2, 4, 6, 7, 9, 10 and 11, use a machine with the CUDA Toolkit and an NVIDIA GPU.

```sh
mkdir -p build
nvcc day002/main.cu -o build/day002 && ./build/day002
nvcc day004/roundtirp.cu -o build/day004 && ./build/day004
nvcc day006/vec_add.cu -o build/day006 && ./build/day006
nvcc day007/boundaries.cu -o build/day007 && ./build/day007
nvcc day009/grayscale.cu -o build/day009 && ./build/day009
nvcc day010/blur.cu -o build/day010 && ./build/day010
nvcc day011/schedule.cu -o build/day011 && ./build/day011
```
