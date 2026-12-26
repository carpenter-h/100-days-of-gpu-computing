# 100 days of GPU computing

I’m learning CUDA with *Programming Massively Parallel Processors: A Hands-on Approach* (4th edition). My [100-day fieldbook](docs/PMPP-100-Day-Fieldbook.md) starts with data parallelism and ends with a benchmark of two numerically stable softmax kernels. The [PDF version](docs/PMPP-100-Day-Fieldbook.pdf) has a checkbox for each day.

I use ChatGPT as a study guide to help me break down tricky concepts and work through each day’s exercises.

## Daily exercises

| Day | Exercise | Source |
| --- | --- | --- |
| 001 | Compare independent RGB-to-grayscale conversions with a running sum that depends on the previous result. | [C++](day001/main.cpp) |
| 002 | Ask the CUDA runtime how many GPUs it can see and handle the case where none are available. | [CUDA](day002/main.cu) |
| 003 | Add two vectors on the CPU and test the result checker by introducing deliberate errors. | [C++](day003/main.cpp) |

## Run the examples

Run these commands from the repository root. Days 1 and 3 only need a C++ compiler.

```sh
mkdir -p build
c++ -std=c++17 day001/main.cpp -o build/day001 && ./build/day001
c++ -std=c++17 day003/main.cpp -o build/day003 && ./build/day003
```

Day 3 deliberately changes the values at indices 2 and 17 in separate tests. The two mismatch messages are expected. The last check should pass after the program restores the value at index 17.

For Day 2, use a machine with the CUDA Toolkit and an NVIDIA GPU.

```sh
mkdir -p build
nvcc day002/main.cu -o build/day002 && ./build/day002
```
