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

**6 of 100 days complete.** On [Day 7](docs/PMPP-100-Day-Fieldbook.md#days-510--first-kernels), test vector addition just below and above a block boundary across 12 size and block-size cases.

| Day | Topic | Exercise | Source |
| --- | --- | --- | --- |
| 001 | Data parallelism | Compare independent RGB-to-grayscale conversions with a running sum that depends on the previous result. | [C++](day001/main.cpp) |
| 002 | Device discovery | Count visible GPUs with `cudaGetDeviceCount` and handle errors and zero devices. | [CUDA](day002/main.cu) |
| 003 | CPU reference | Add two vectors and test the result checker by introducing errors at indices 2 and 17. | [C++](day003/main.cpp) |
| 004 | Host–device transfers | Copy 1,003 floats to the GPU and back with `cudaMemcpy`. Verify every value and account for 4,012 bytes each way. | [CUDA](day004/roundtirp.cu) |
| 005 | Thread indexing | Simulate three blocks of four threads for 10 outputs. Use the same bounds check in a CUDA vector addition kernel. | [C++](day005/day005.cpp) · [CUDA](day005/add_kernel.cuh) |
| 006 | Vector addition | Launch `add_kernel` for 1,003 floats across 4 blocks of 256 threads (21 unused), check launch and sync errors, and verify every result against the CPU reference. | [CUDA](day006/vec_add.cu) · [Kernel](day006/add_kernel.cuh) |

## Run the examples

Run these commands from the repository root. The CPU examples for Days 1, 3 and 5 only need a C++ compiler.

```sh
mkdir -p build
c++ -std=c++17 day001/main.cpp -o build/day001 && ./build/day001
c++ -std=c++17 day003/main.cpp -o build/day003 && ./build/day003
c++ -std=c++17 day005/day005.cpp -o build/day005 && ./build/day005
```

Day 3 deliberately changes the values at indices 2 and 17 in separate tests. The two mismatch messages are expected. The last check should pass after the program restores the value at index 17.

The Day 5 simulation should report one write per index from 0 through 9 and `skipped = 2`. The bounds check prevents threads 10 and 11 from writing past the end of the array.

For Days 2, 4 and 6, use a machine with the CUDA Toolkit and an NVIDIA GPU.

```sh
mkdir -p build
nvcc day002/main.cu -o build/day002 && ./build/day002
nvcc day004/roundtirp.cu -o build/day004 && ./build/day004
nvcc day006/vec_add.cu -o build/day006 && ./build/day006
```
