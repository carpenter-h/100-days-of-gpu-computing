# 100 days of GPU computing

Build a correct CUDA kernel, predict where time goes and test that prediction on hardware. Return to the same matrix product and row reductions as you learn new techniques. Finish with a reproducible comparison of three stable softmax designs.

## How to use this plan

**Study rhythm.** Budget 90 minutes per day. Spend 20 reading the assigned sections, 50 coding or tracing, 15 checking results and 5 recording what surprised you. Allow up to two hours for harder labs. Try each tenth-day checkpoint from memory.

**Reading key.** PMPP means Programming Massively Parallel Processors, fourth edition. Use the printed pages and section numbers. PMPP links identify the edition on the publisher’s site. In Days 1–10, PDF counts from the book cover and Ex 2 / 4, 9 means Chapter 2, exercises 4 and 9. Online readings link to the named topic. Use documentation matching the installed toolkit for API signatures.

**Equipment.** Use C++17, nvcc and one NVIDIA GPU. Compile a single-file lab with `nvcc -std=c++17 -O3 -lineinfo lab.cu -o bench`, substituting the actual file and target names. A second GPU is optional. For Days 83–99, use an environment with the libraries needed for that day or take the indicated trace option. With no GPU, write the CPU reference and index trace first. Label the GPU run pending.

**Evidence.** Keep the CPU answer, source, test inputs and one short result per case. Separate measured results from estimates. If hardware counters are unavailable, record event timings and the predicted counter change. Leave the cause open until tested.

## Roadmap

| Days | Module | Focus |
|---|---|---|
| 1–4 | CUDA foundations | CPU checks and device transfers |
| 5–10 | First kernels | Indexing, vector addition and images |
| 11–18 | GPU architecture | Warps, scheduling and registers |
| 19–28 | Memory architecture | Cache, coalescing and bank conflicts |
| 29–36 | Performance engineering | Profiling, bandwidth and rooflines |
| 37–48 | Matrix multiplication | GEMM V1–V8 and cuBLAS |
| 49–58 | Parallel primitives | Reductions, scans and atomics |
| 59–66 | Algorithm patterns | Filters, stencils, radix sort and sparse rows |
| 67–74 | Advanced CUDA | Transfers, streams, graphs and multiple GPUs |
| 75–82 | Instructions and precision | PTX, SASS, mixed precision and GEMM V9 |
| 83–90 | AI kernels | Triton, CUTLASS, CuTe, LayerNorm and attention |
| 91–100 | Stable softmax | Build, profile and defend three designs |

## Source guide

- [PMPP, fourth edition](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · Hwu, Kirk and El Hajj. Use the named sections to derive each algorithm.
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html) · Find kernel rules, memory spaces, streams and device APIs.
- [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) · Plan fair timings, estimate bandwidth and diagnose memory access.
- [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) · Read the CPU and GPU timeline and check overlap.
- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) · Interpret memory traffic, stalls, occupancy and roofline plots.
- [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) · Select a launch and collect a specific section.
- [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) · Investigate memory errors, shared hazards and barrier misuse.
- [Simon Boehm’s CUDA matmul worklog](https://siboehm.com/articles/22/CUDA-MMM) · Compare tile and register choices. This fieldbook numbers its own variants.
- [cuBLAS reference](https://docs.nvidia.com/cuda/cublas/index.html) · Check layout, dimensions and precision for a library baseline.
- [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) · Read the intermediate operations emitted by nvcc.
- [CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html) · Disassemble the executable for a particular architecture.
- [CUTLASS Quickstart](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/quickstart.html) · Follow a library GEMM launch and its input requirements.
- [CuTe layouts](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html) · Connect logical coordinates to storage offsets.
- [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html) · Start with vector addition, then follow the daily links to row operations.
- [FlashAttention paper](https://arxiv.org/abs/2205.14135) · Trace Algorithm 1 and its running normalization statistics.

## Days 1–4 · CUDA foundations

- [x] **Day 1 · Turn three colors into gray and compare with a running sum**<br>
  §2.1 · Book 23–27 · PDF 46–50  
  - **Read** §2.1, pp. 23–27 (PDF 46–50). Start at the first page of Chapter 2. In Fig. 2.2, pick one output pixel and identify all the inputs you need to calculate it. Data parallelism means applying the same operation to different pieces of data independently. Today you’ll decide which part of a C++ program can be split up that way.
  - **Exercise 1 · Calculate one pixel.** An RGB pixel contains three intensities, red, green and blue. Use three pixels in this order, `(255,0,0)`, `(0,255,0)` and `(0,0,255)`. For this exercise use the simplified integer rule `gray = (30*r + 59*g + 11*b) / 100`. Keep only the whole-number part. For red, `7650 / 100` gives 76. Work out green and blue.
  - **Exercise 2 · Compare two jobs.** Make three rows with columns for pixel number, gray value and running sum. The first running sum equals the first gray value. Each later sum adds the new gray value to the previous sum. Cover the first two rows. Which of the two entries in row 3 can you compute from just the blue pixel using these rules?
  - **Code 1 · Write `day01.cpp`.** Create `int gray(int r, int g, int b)` using the rule above. Store the nine inputs in a flat array in red, green, blue order. For pixel `i`, pass entries `3*i`, `3*i+1` and `3*i+2` to the function. Save each answer in `grayValues[i]`. Use integers for the arithmetic.
  - **Code 2 · Write the second loop.** Start `int total = 0`. Visit the three gray values in order. Add each to `total` and save the new total in `running[i]`. Print a row for each pixel showing its index, gray value and running sum. Run `c++ -std=c++17 day01.cpp -o day01 && ./day01`.
  - **Check your work.** Expect gray values `[76, 150, 28]` and running sums `[76, 226, 254]`. Explain why three workers can compute the gray values simultaneously, while the last iteration of your running-sum loop needs the previous total. Save the `gray` function for Day 9.

- [x] **Day 2 · Confirm that a CUDA program can see a GPU**<br>
  §2.2 · Book 27–28 · PDF 50–51  
  - **Read** §2.2, pp. 27–28 (PDF 50–51). Look at Fig. 2.3. The host is the CPU side of the program. The device is the GPU. A kernel is a function that many GPU threads execute. In your own words, explain what it means for the host to launch a kernel.
  - **Paper exercise · Plan the grayscale program.** Imagine moving yesterday’s pixel conversion to the GPU. Write down these steps in execution order and label each step CPU, GPU or data transfer. Prepare the input pixels, copy them to the GPU, run the grayscale kernel, copy the result back and print the gray values. Mark the step where different pixels can be processed independently.
  - **Exercise 1 · Find the machine that will run your code.** Use a terminal on a computer with an NVIDIA GPU. If you are working from a Mac without one, use a remote GPU machine for this session. Run `nvidia-smi` there and copy the GPU model and driver version into your notes. The driver lets software communicate with the GPU.
  - **Exercise 2 · Find the compiler.** Run `nvcc --version` in the same terminal. Record the release number it prints. The compiler translates your CUDA source file into a program. Explain which command you would use to answer “Which GPU is here?” and which answers “Can I compile CUDA code here?”
  - **Code 1 · Create `device_count.cu`.** Include `cuda_runtime.h` and `iostream`. Inside `main`, initialize `int count = 0`. Call `cudaError_t result = cudaGetDeviceCount(&count)`. The function writes the number of visible GPUs into `count` and returns a separate status in `result`.
  - **Code 2 · Handle both outcomes.** If `result != cudaSuccess`, print `cudaGetErrorString(result)` and return 1. Otherwise print `count`. If the count is zero, print a message explaining that this process cannot see a GPU.
  - **Run and check.** Compile with `nvcc device_count.cu -o device_count`, then run `./device_count`. Save the three outputs from the terminal. You’re ready for Day 4 when the program reports at least one GPU. If a command fails, record which one and the exact error. Day 3 runs on the CPU while you resolve it.

- [x] **Day 3 · Build a CPU answer key for vector addition**<br>
  §2.3 · Book 28–31 · PDF 51–54  
  - **Read** §2.3, pp. 28–31 (PDF 51–54). Find the loop that adds two vectors. A vector here is an ordered array of numbers. Each output slot contains the sum of the two inputs at that same position.
  - **Exercise · Trace the reads and writes.** Take `A = [2, 5, -1, 4]` and `B = [3, -2, 7, 0]`. Make four rows labeled `i = 0, 1, 2, 3`. For each, write the two values read and the value stored in `C[i]`. For example, at `i = 0` you read 2 and 3, then write 5. Circle the two input slots used at `i = 2`.
  - **Code 1 · Implement `vecAddCPU` in `day03.cpp`.** Give the function two input arrays, one output array and a length `n`. Loop over indices 0 through `n-1`, writing `C[i] = A[i] + B[i]`. Test the four inputs first. Compare the printed output with your paper table.
  - **Code 2 · Write a checker.** Give `check` an expected array, an actual array and their length. Compare matching entries in order. On the first difference, print the index, expected value and actual value, then return false. Return true only after all comparisons succeed.
  - **Code 3 · Make a repeatable larger test.** Include `random` and `vector`. Use `std::mt19937 rng(42)` and `std::uniform_int_distribution<int> pick(-10, 10)`. Fill two `std::vector<float>` inputs of length 1,003 by calling `pick(rng)` for each entry. Use `vecAddCPU` to fill `expected`. Keep this input generator for later days.
  - **Check your checker.** Copy `expected` to `actual` and increase only `actual[17]` by 1. Run the checker, restore that slot and run it again. Compile with `c++ -std=c++17 day03.cpp -o day03 && ./day03`. You should see `[5, 3, 6, 4]` for the small example, a mismatch at 17, then a pass. These small integer sums are exact as floats.

- [x] **Day 4 · Send 1,003 numbers to the GPU and bring them back**<br>
  §2.4 · Book 31–35 · PDF 54–58 · Ex 2 / 5–8  
  - **Read** §2.4, pp. 31–35 (PDF 54–58). For each call to `cudaMalloc`, `cudaMemcpy` and `cudaFree`, identify what changes in memory. Today you only move data. You will add the numbers on Day 6.
  - **Book exercises** · Chapter 2, questions 5–8, p. 45 (PDF 68). For each, choose an answer and justify it in one sentence. In order, identify the allocation size in bytes, how the function gives you back an address, which argument is the destination of a copy, and the type of a CUDA status code.
  - **Paper exercise · Account for the bytes.** Draw three boxes labeled CPU input, GPU buffer and CPU output. Draw two copy arrows in that order. If each float occupies 4 bytes, work out the size of one box and the total number of bytes transferred across both arrows.
  - **Code 1 · Prepare `roundtrip.cu`.** Reuse the Day 3 generator for 1,003 floats in `input`. Make a second CPU vector named `returned` with 1,003 entries initially set to 999, a value the generator cannot produce. Set `size_t bytes = input.size() * sizeof(float)` and `float* d = nullptr`. The pointer `d` will hold the GPU buffer’s address.
  - **Code 2 · Allocate and copy.** Allocate the buffer with `cudaMalloc(&d, bytes)`. Copy into it with `cudaMemcpy(d, input.data(), bytes, cudaMemcpyHostToDevice)`. The first argument is where the values go. For the return trip, write the call yourself using `returned.data()` as destination, `d` as source and `cudaMemcpyDeviceToHost` as direction. Release `d` with `cudaFree(d)`.
  - **Code 3 · Catch errors.** Use Day 2’s status check after every CUDA call. Print the failed operation and error message if anything goes wrong. Stop before using an invalid buffer. Compile and run with `nvcc roundtrip.cu -o roundtrip && ./roundtrip`.
  - **Check your work.** Compare `input` and `returned` with Day 3’s checker. Expect 1,003 matches, 4,012 bytes per copy and 8,024 bytes transferred in total. If some values are still 999, check the copy size and the destination first.

## Days 5–10 · First kernels

- [ ] **Day 5 · Find the array index assigned to each GPU thread**
  - **Sources** PMPP §2.5 · Book 35–40 · PDF 58–63 · Ex 2 / 1–3 · [CUDA Guide · Thread indices](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html#thread-and-grid-index-intrinsics)
  - **Read** §2.5, pp. 35–40 (PDF 58–63). A thread executes one instance of a kernel. A block groups threads. A grid is all the blocks in one launch. A thread’s local number starts again at zero in each block, so you also need its block number to locate its output.
  - **Book exercises** · Chapter 2, questions 1–3, pp. 44–45 (PDF 67–68). Use four threads per block. For each question, list the positions assigned to the first two threads of block 1 before choosing a formula. Compare one output per thread, two adjacent outputs, and two outputs separated by the block width.
  - **Paper exercise · Fill 12 rows.** Suppose you need 10 outputs, indexed 0 through 9. Launch three blocks of four threads. Write columns for block number `b`, local thread number `t`, global index `i` and whether the thread should write. Use `i = 4*b + t`. For example, block 1, thread 2 gets index 6. Complete all combinations of `b = 0, 1, 2` and `t = 0, 1, 2, 3`.
  - **Code 1 · Simulate the launch on the CPU.** In `day05.cpp`, create `int writes[10] = {}` and `int skipped = 0`. Use an outer loop over the three blocks and an inner loop over their four threads. Compute `i` from the two loop counters. If `i < 10`, increment `writes[i]`. Otherwise increment only `skipped`. Print both counters and compare with your table.
  - **Code 2 · Translate the loop body into a kernel.** Create `add_kernel.cuh` with the function signature `__global__ void add(const float* A, const float* B, float* C, int n)`. Inside the function, use `blockIdx.x` for `b`, `blockDim.x` for the number of threads per block, and `threadIdx.x` for `t`. Compute one global index. Only if `i < n`, write the sum at index `i`. CUDA supplies the block and thread numbers when you launch the kernel tomorrow.
  - **Check your work.** Run `c++ -std=c++17 day05.cpp -o day05 && ./day05`. You should see ten ones in `writes` and `skipped = 2`. Identify which threads would access positions 10 and 11 without the guard. Save the kernel header for Day 6.
  - **Read the CUDA example.** Match each thread index in the guide to a column in the paper trace. Write down why the guard is necessary before the first launch.

- [ ] **Day 6 · Run vector addition on the GPU and verify every answer**
  - **Sources** PMPP §2.6–2.7 · Book 40–43 · PDF 63–66 · Ex 2 / 4, 9 · [CUDA Guide · Launch errors](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html#error-checking-in-cuda)
  - **Read** §§2.6–2.7, pp. 40–43 (PDF 63–66). Find the two numbers that control a kernel launch. The first gives the number of blocks and the second gives the number of threads in each block.
  - **Book exercises** · Chapter 2, questions 4 and 9, pp. 45–46 (PDF 68–69). For each launch, distinguish the number of threads that start the kernel from the number that reach the guarded assignment. Write down the multiplication that gives total threads.
  - **Paper exercise · Plan the launch.** For `n = 1003` and `threads = 256`, calculate how many elements three complete blocks can handle. How many remain? Add one more block if any remain. In C++, integer division drops the remainder, so use `blocks = (n + threads - 1) / threads` to round up.
  - **Code 1 · Assemble `vec_add.cu`.** Include `cuda_runtime.h` and your `add_kernel.cuh`. Bring over Day 3’s generator, `vecAddCPU` and checker, leaving out the old `main`. In the new `main`, generate A and B, compute `expected` on the CPU and initialize an output vector `actual` to 999.
  - **Code 2 · Prepare GPU memory.** Use Day 4’s allocation pattern three times for `dA`, `dB` and `dC`. Each buffer needs `n * sizeof(float)` bytes. Copy A to `dA` and B to `dB`. Explain why you can leave `dC` empty before the launch.
  - **Code 3 · Launch and retrieve.** Call `add<<<blocks, threads>>>(dA, dB, dC, n)`. Check `cudaGetLastError()` for a launch failure, then check `cudaDeviceSynchronize()` to wait for execution and catch runtime errors. Copy `dC` to `actual.data()`. Release all three device buffers. Check every CUDA return value.
  - **Check your work.** Run `nvcc vec_add.cu -o vec_add && ./vec_add`. Print the block count, total launched threads, unused threads and mismatches. Expect 4 blocks, 1,024 threads, 21 unused threads and zero mismatches. Explain why the final block still has 256 threads even though only 235 write.
  - **Save a baseline.** Keep a verified large input and its CPU answer for the timing labs. A kernel launch returns before its work necessarily finishes.

- [ ] **Day 7 · Test what happens just below and above a block boundary**
  - **Sources** PMPP §2.8 · Book 43–46 · PDF 66–69 · Ex 2 / 10 · [Compute Sanitizer · Memcheck](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#using-memcheck)
  - **Read** §2.8, pp. 43–46 (PDF 66–69). Review the difference between a host function, a function called on the GPU and a kernel that the CPU launches.
  - **Book exercise** · Chapter 2, question 10, p. 46 (PDF 69). Suppose both the CPU reference and the GPU kernel need an identical one-line arithmetic function. Write its declaration using the two qualifiers that allow it to be called from either side. Explain why it can return a number directly to its caller.
  - **Paper exercise · Predict the extra block.** Draw a table with columns for length, threads per block, blocks required, launched threads and skipped threads. Fill it for lengths 255, 256 and 257 using blocks of 256. When you add the 257th element, explain how many extra threads launch and how many of those actually write.
  - **Code 1 · Make the test reusable.** Copy Day 6’s program to `boundaries.cu`. Put one complete test in `runCase(int n, int threads)`. If `n == 0`, report an empty result and return before allocating or launching. For positive lengths, generate fresh inputs, compute the CPU result, run the GPU version, compare and free memory.
  - **Code 2 · Run 12 cases.** Loop over block sizes 128 and 256. For each size, loop over lengths `0, 1, 255, 256, 257, 1000003`. Print one line per pair with the predicted block count, unused threads and pass or fail. Include the first mismatch if a case fails. Run `nvcc boundaries.cu -o boundaries && ./boundaries`.
  - **Check your work.** Expect 12 passes, including two empty cases. With 256 threads per block, lengths 255, 256 and 257 need 1, 1 and 2 blocks, leaving 1, 0 and 255 threads unused. If only the 257 case fails, inspect how you round the block count and whether the last output stayed at its initial value.
  - **Tool check.** Build with -lineinfo and run compute-sanitizer --tool memcheck ./boundaries if available. Save the error count with the twelve test results.

- [ ] **Day 8 · Assign one thread to each pixel of a rectangular image**
  - **Sources** PMPP §3.1 · Book 47–51 · PDF 70–74 · Ex 3 / 3 · [CUDA Guide · Grids](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html#thread-blocks-and-grids)
  - **Read** §3.1, pp. 47–51 (PDF 70–74). A 2D launch gives each block and thread an x coordinate and a y coordinate. In this exercise x counts columns from the left and y counts rows from the top. Both start at zero.
  - **Book exercise** · Chapter 3, question 3, pp. 67–68 (PDF 90–91). Write out the block width and height, then the grid width and height. Multiply the dimensions in pairs to answer parts a–c. For part d, count only threads whose row and column both pass the condition.
  - **Paper exercise · Draw six rectangles.** The image has 37 columns and 19 rows. Each block covers 16 columns and 16 rows. Divide 37 and 19 separately by 16 and round each result up. Draw the resulting grid of blocks. Across the top, label the columns each block covers, starting with 0–15. Mark the last valid column and row. How many valid pixels are in the bottom-right block?
  - **Code 1 · Simulate a 2D launch in `day08.cpp`.** Create 703 zeroed counters, one per pixel, and a separate `skipped` counter. Write four nested loops over block row `by`, block column `bx`, local row `ty` and local column `tx`. The local coordinates each run from 0 through 15. Compute `row = 16*by + ty` and `col = 16*bx + tx`.
  - **Code 2 · Count writers.** If `row >= 19` or `col >= 37`, increment `skipped` and continue. Otherwise use `i = row*37 + col` and increment `writes[i]`. This stores the image one complete row after another. Scan the counters and print any position whose count differs from one.
  - **Check your work.** Run `c++ -std=c++17 day08.cpp -o day08 && ./day08`. The grid has 3 blocks across and 2 down. Of 1,536 threads, 703 write and 833 skip. The bottom-right block has 5 valid columns and 3 valid rows, so 15 pixels. Keep the two coordinate calculations for tomorrow.

- [ ] **Day 9 · Convert a 37 × 19 color image to grayscale on the GPU**
  - **Sources** PMPP §3.2 · Book 51–58 · PDF 74–81 · Ex 3 / 4–5 · [CUDA Guide · Kernel basics](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html#kernels)
  - **Read** §3.2, pp. 51–58 (PDF 74–81). Look for the difference between a pixel’s position and the position of its red channel. Each input pixel occupies three consecutive bytes. Each output pixel occupies one byte.
  - **Book exercises** · Chapter 3, questions 4–5, p. 68 (PDF 91). For question 4, calculate how many full rows or columns come before the requested entry, then add the offset inside the last row or column. For question 5, first count complete 2D slices, then complete rows, then the remaining columns.
  - **Paper exercise · Locate the corners.** Make four rows for `(row, col)` equal to `(0,0)`, `(0,36)`, `(18,0)` and `(18,36)`. Calculate the pixel index `i = row*37 + col` and the red-channel position `3*i` for each. Green and blue follow at `3*i+1` and `3*i+2`.
  - **Code 1 · Make a test image in `grayscale.cu`.** Create an `unsigned char` input array of 2,109 entries. For each pixel, set red to its column, green to its row and blue to 100. Then overwrite the four corners in the order above with pure red, pure green, pure blue and white, using 255 for a fully lit channel. Use Day 1’s CPU function to calculate 703 expected gray values.
  - **Code 2 · Write the kernel.** Translate yesterday’s coordinates to `blockIdx.x * blockDim.x + threadIdx.x` for the column and the corresponding `.y` expression for the row. Return immediately for an invalid row or column. Read the three color channels, use the same integer formula as Day 1 and store the result at `out[i]`. Keep intermediate arithmetic in `int` so it can hold values larger than 255.
  - **Code 3 · Run the comparison.** Allocate 2,109 input bytes and 703 output bytes on the GPU. Copy the image to the GPU. Use `dim3 block(16,16)` and `dim3 grid(3,2)`. Launch your kernel, check errors as on Day 6, copy the output back, free both buffers and compare every pixel with the CPU. Run `nvcc grayscale.cu -o grayscale && ./grayscale`.
  - **Check your work.** Expect zero mismatches. Pixel positions `0, 36, 666, 702` should contain `76, 150, 28, 255` respectively. If only one color looks right, check the three channel offsets. If errors begin at the second row, check the width used in `row*width + col`.

- [ ] **Day 10 · Blur a grayscale image and verify the corner pixels**
  - **Sources** PMPP §3.3 · Book 58–62 · PDF 81–85 · [Best Practices · Verification](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#verification)
  - **Read** §3.3, pp. 58–62 (PDF 81–85). In Fig. 3.7, identify the nine input pixels used to produce one interior output. In Fig. 3.8, find where the kernel checks whether an output exists and where it checks whether each neighbor exists. Explain why those are two different questions.
  - **Paper exercise · Work out three pixels.** Draw a 3 × 3 image. Set the top-left pixel to 180 and all eight others to 0. To blur a pixel, center a 3 × 3 box on it. Add only the values inside the image, including the center, then divide by the number you included. For the top-left corner you have four values, so the answer is `(180 + 0 + 0 + 0) / 4 = 45`. Calculate the top-middle and center outputs yourself.
  - **Code 1 · Build a CPU reference in `blur.cu`.** Use separate input and output arrays. Visit each output row and column. Set `sum` and `count` to zero for that pixel. Loop over row and column shifts from −1 through 1. For each neighboring position inside the image, add the input value to `sum` and increment `count`. Store `sum / count` using integer division. Use signed integers for the coordinates so negative neighbors are easy to reject.
  - **Code 2 · Port the inner calculation to the GPU.** Reuse the 2D thread coordinates from Day 9. Each thread computes one output, so remove the CPU loops over all output rows and columns. Keep the two loops over neighboring positions. Return if your output falls outside the image. Skip individual neighbors that fall outside. Explain why writing the result directly into the input could change a neighboring thread’s answer.
  - **Code 3 · Run three tests.** Allocate separate GPU input and output buffers with one byte per pixel. Use 16 × 16 blocks and round up the block count separately for width and height. Test the 3 × 3 paper example, a 37 × 19 image filled with 100, and the grayscale output from Day 9. Check the launch and synchronization, copy back to the CPU, compare every output and free both buffers. Run `nvcc blur.cu -o blur && ./blur`.
  - **Check your work.** For the 3 × 3 input, the output rows should be `[45, 30, 0]`, `[30, 20, 0]` and `[0, 0, 0]`. Every pixel of the constant image should remain 100, even at the edges. All three GPU outputs should match the CPU exactly. If the corners look too dark, check whether you divided by 9 after counting fewer than 9 values.

**Day 10 checkpoint.** Write vector addition from memory. Explain the 21 skipped threads for 1,003 elements and why neighboring blur threads may share input pixels.

## Days 11–18 · GPU architecture

- [ ] **Day 11 · Draw the hardware behind a launch**
  - **Read** [PMPP §4.1–4.3, pp. 69–74](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [CUDA Guide · GPU hardware model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html#gpu-hardware-model)
  - **Before coding.** Draw the CPU, device memory and two streaming multiprocessors (SMs). Which units share data? Which ones schedule blocks?
  - **Lab.** Give four blocks independent outputs. Draw two possible schedules on the SMs and mark where a block could wait for a block that has yet to start. Replace that dependency with a second launch in the same stream.
  - **Evidence.** Save both schedules. Explain why changing the number of SMs must leave a correct vector sum unchanged.

- [ ] **Day 12 · Query launch limits**
  - **Read** [PMPP §4.8–4.9, pp. 87–90](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Runtime API · Device properties](https://docs.nvidia.com/cuda/cuda-runtime-api/structcudaDeviceProp.html)
  - **Before coding.** Predict whether blocks of 8 × 8, 16 × 16 and 32 × 32 threads are legal. Distinguish per-axis limits from the total thread limit.
  - **Lab.** Extend the Day 2 program with a device loop. Query each ordinal with `cudaGetDeviceProperties`. Print model, compute capability, SM count, warp size, thread limits, shared memory per block and registers per SM.
  - **Evidence.** Write a launch validator. Feed it 33 × 33 and each predicted shape. Mark any kernel-specific resource limit you still need to check.

- [ ] **Day 13 · Map lanes to pixels**
  - **Read** [PMPP §4.4–4.5, pp. 74–83](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [CUDA Guide · SIMT execution](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html#simt-execution-model)
  - **Before coding.** A warp contains 32 lanes. Predict how many image rows warp 0 covers in blocks of 8 × 8, 16 × 16 and 32 × 8.
  - **Lab.** Flatten local coordinates with x varying fastest. For the Day 9 image, write the global pixel index, warp and lane to a debug array indexed by launched thread. Give invalid pixels a sentinel.
  - **Evidence.** Compare warps at the origin and right edge against a hand trace. Identify lanes that cross a row boundary and lanes that skip the store.

- [ ] **Day 14 · Separate divergence from a partial warp**
  - **Read** [PMPP §4.4–4.5, pp. 74–83](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Best Practices · Branching and divergence](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#branching-and-divergence)
  - **Before coding.** Mark the active lanes for two branches, one based on index parity and one based on warp parity. Predict how many complete warps have mixed decisions.
  - **Lab.** Run both predicates on 1,003 indices. Write a branch label per valid index. Group the labels into warps on the CPU, then count mixed warps and absent lanes separately.
  - **Evidence.** Check the last warp by hand. Save the counts. Explain why labels alone cannot tell you whether the compiler emitted a branch or predicated instructions.

- [ ] **Day 15 · Model occupancy**
  - **Read** [PMPP §4.6–4.7, pp. 83–87](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Best Practices · Calculating occupancy](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#calculating-occupancy)
  - **Before coding.** Occupancy compares resident warps with the SM limit. For 128 and 256 threads per block, compute warps per block and the thread-limited block count.
  - **Lab.** Add the SM block limit, then a hypothetical 16 KiB of shared memory per block. Take the smallest whole-block bound and convert it to warps. Query `cudaOccupancyMaxActiveBlocksPerMultiprocessor` for the real add kernel with zero dynamic bytes.
  - **Evidence.** Compare the API with the zero-byte estimate. Explain why allocation granularity and registers can lower the estimate. Save bounds separately from measured performance.

- [ ] **Day 16 · Find register pressure and spills**
  - **Read** [PMPP §5.6–5.7, pp. 115–118](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Best Practices · Register pressure](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#register-pressure) · [NVCC · ptxas options](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#ptxas-options-options-xptxas)
  - **Before coding.** Predict how many intermediate values must stay live when each thread updates one accumulator versus four independent accumulators.
  - **Lab.** Compile two small kernels for the same GPU using `nvcc -O3 -Xptxas=-v`. Read four input streams per thread, combine their results and store one checked output. Keep total arithmetic equal. Inspect the assembler report for registers, spill loads and spill stores.
  - **Evidence.** Record both reports and the CPU comparison. Zero spills is useful evidence. Explain why local storage alone does not prove spilling.

- [ ] **Day 17 · Test latency hiding**
  - **Read** [PMPP §6.2, pp. 133–138](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Best Practices · Occupancy](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) · [Best Practices · CUDA events](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#using-cuda-gpu-timers)
  - **Before coding.** Predict how launch size affects the number of ready warps while a load waits. Which of 64, 128 and 256 threads per block should win?
  - **Lab.** Run vector addition on 1,000,003 and 8,388,608 floats. Use CUDA events as described in the lab guide. For each configuration calculate the occupancy bound with Day 15’s API.
  - **Evidence.** Plot or tabulate time and predicted occupancy together. Recheck every output and identify any plateau. Revisit the most surprising pair on Day 32.

- [ ] **Day 18 · Measure instruction dependencies**
  - **Read** [Best Practices · Register dependencies](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#hiding-register-dependencies) · [Best Practices · Arithmetic instructions](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#arithmetic-instructions)
  - **Before coding.** Draw eight dependent multiply-adds and four independent chains of two. Which operations can begin before the previous result is ready?
  - **Lab.** Write a recurrence using `fmaf`, runtime inputs and small bounded coefficients. Compare one long chain with four shorter chains at equal total step count. Save every final state. Use the matching CPU recurrence for each version.
  - **Evidence.** Report time, source operation count and registers. Account for different stores and loop overhead before attributing a change to dependencies.

## Days 19–28 · Memory architecture

- [ ] **Day 19 · Choose a memory space**
  - **Read** [PMPP §5.1–5.2, pp. 93–103](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [CUDA Guide · Memory spaces](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#gpu-device-memory-spaces)
  - **Before coding.** Classify an input image, filter coefficients, one pixel sum and a block tile by lifetime, visibility and reuse. Which need cooperation?
  - **Lab.** Use a fixed 3 × 3 integer filter on the Day 10 image. Give each thread a private sum and store the weights in device global memory. Make a CPU reference with zero padding and signed output.
  - **Evidence.** Annotate every array with its readers and writers. Verify corners and the center of a single-bright-pixel test. Keep the baseline for Day 28.

- [ ] **Day 20 · Count global memory transactions**
  - **Read** [PMPP §6.1, pp. 123–129](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Best Practices · Coalescing](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)
  - **Before coding.** Assume 32-byte sectors and an aligned float array. List the 32 byte addresses touched by one warp at element strides 1, 2 and 8.
  - **Lab.** Write a CPU sector counter using integer division by 32 and a set of unique sector indices. Repeat with the base shifted by one float. For each row calculate useful bytes divided by sector bytes.
  - **Evidence.** Expect four sectors for aligned stride 1 and five for its shifted version. Separate requested sectors from actual traffic to device memory after caching.

**Day 20 checkpoint.** Map a 32 × 8 block to warps, bound occupancy and draw the sectors for an aligned row and a strided column. Name the limit each calculation ignores.

- [ ] **Day 21 · Measure strided reads**
  - **Read** [PMPP §6.1, pp. 129–133](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Best Practices · Strided copy](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#a-kernel-to-illustrate-non-unit-stride-data-copy)
  - **Before coding.** Use Day 20 to predict the ordering of three copy kernels. Keep the number of output elements fixed.
  - **Lab.** Allocate enough input for the largest stride and offset. Each thread copies `input[offset + stride*i]` to output[i]. Test strides 1, 2 and 8 with offsets 0 and 1. Use at least one million outputs if memory allows.
  - **Evidence.** Compare each output with the CPU gather. Record time, sectors predicted per warp and total input footprint. Explain why caching could soften a penalty.

- [ ] **Day 22 · Trace data through L1 and L2**
  - **Read** [CUDA Guide · Device caches](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#caches) · [CUDA Guide · L2 properties](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html#query-l2-cache-properties)
  - **Before coding.** Draw the path from one SM to device memory. Mark where a second block on another SM might reuse the same data.
  - **Lab.** Extend Day 12 with `l2CacheSize`, `persistingL2CacheMaxSize` and `accessPolicyMaxWindowSize`. Convert bytes to MiB. Calculate how many floats occupy one quarter, one and four times the reported L2 capacity.
  - **Evidence.** Save a capacity table. Explain why the maximum policy window differs from the amount reserved. If a property is zero, label the unsupported experiment.

- [ ] **Day 23 · Find a cache transition**
  - **Read** [PMPP §7.5–7.6, pp. 168–170](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Nsight Compute · L2 table](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#memory-tables-l2) · [Nsight Compute · Replay cache control](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#cache-control)
  - **Before coding.** Predict what happens as a repeatedly read buffer grows beyond L2. Use the Day 22 sizes, capped to fit available memory.
  - **Lab.** Launch a fixed number of threads. Each sums 32 reads at indices `(i + pass*threadCount) % length` and stores one checksum. Choose the thread count so 32 reads per thread cover the largest buffer at least twice. Vary only length. Warm up each size. Use the profiler recipes from Days 32 and 33 if available.
  - **Evidence.** Check sample sums on the CPU. Report logical read GB/s and, when available, L2 hit rate and DRAM bytes. Record cache settings. Timing alone cannot identify a cache hit.

- [ ] **Day 24 · Test a persisting L2 window**
  - **Read** [CUDA Guide · Persistence example](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html#l2-persistence-example) · [CUDA Guide · Reset](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html#reset-l2-access-to-normal) · [Best Practices · Hit ratio](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#tuning-the-access-window-hit-ratio)
  - **Before coding.** Sketch a small repeatedly accessed array alongside a larger streaming input. Which region should get the reuse hint?
  - **Lab.** On supported hardware, adapt the guide’s stream example. Bound the set-aside and window by Day 22’s limits. Compare default policy with a persisting window over the hot array, then clear the policy and reset persistence.
  - **Evidence.** Compare checksums and median times. If unsupported, compute window sizes and hit ratios for two hypothetical hot arrays and trace the reset steps. Distinguish a hint from a guarantee.

- [ ] **Day 25 · Transpose through shared memory**
  - **Read** [PMPP §5.4, pp. 107–112](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [CUDA Guide · Tiled transpose](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#matrix-transpose-example-using-shared-memory)
  - **Before coding.** Map a 4 × 4 transpose on paper. Identify which thread loads each element and which one writes it after the block barrier.
  - **Lab.** Start with a direct transpose. Then load a 32 × 32 tile cooperatively with a 32 × 8 block, four rows per thread. Swap tile coordinates on output. Guard accesses while keeping every thread at the barrier.
  - **Evidence.** Check 32 × 32, 37 × 19 and 1 × 65 against a CPU transpose. Apply the transpose twice and recover the input. Save both versions.

- [ ] **Day 26 · Remove a shared memory bank conflict**
  - **Read** [CUDA Guide · Bank conflicts](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#shared-memory-bank-conflicts) · [Nsight Compute · Shared memory table](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#memory-tables-smem)
  - **Before coding.** For 32 banks and 32-bit words, compute `(row*pitch + col) % 32` for a warp reading a column. Try pitches 32 and 33.
  - **Lab.** Pad only the shared tile in Day 25 by one column. Keep logical bounds, global layout and launch shape fixed. Compare both tiled versions on 2048 × 2048 and the awkward rectangle.
  - **Evidence.** Verify every output. Record distinct banks, extra shared bytes per block and time. Revisit the conflict counters on Day 33. Explain how a broadcast differs from distinct words in one bank.

- [ ] **Day 27 · Vectorize a copy safely**
  - **Read** [NVIDIA · Vectorized access](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/) · [CUDA Guide · Alignment](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#vector-types-alignment-requirements-in-device-code)
  - **Before coding.** Predict the number of full `float4` groups and leftover floats in lengths 3, 4, 5 and 1,003.
  - **Lab.** Implement a scalar copy and a `float4` copy. Require 16-byte alignment at both ends. Assign the remainder to a guarded scalar path. Fall back to scalar access when either pointer starts one float past the allocation base.
  - **Evidence.** Test all lengths with aligned and offset pointers. Check sentinels beyond the output. Save a large case for Day 76 to inspect the actual load width.

- [ ] **Day 28 · Reuse constant filter weights**
  - **Read** [PMPP §7.3, pp. 159–163](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Best Practices · Constant memory](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#constant-memory)
  - **Before coding.** For one loop iteration in the Day 19 filter, list the coefficient indices requested by a warp. How many distinct addresses are there?
  - **Lab.** Place the nine weights in constant memory and fill them with `cudaMemcpyToSymbol`. Keep the indexing and border rule identical. Time both kernels on a small and a large image with setup excluded.
  - **Evidence.** Check a constant image and an impulse against the CPU. Record time and distinct coefficient addresses. Predict what would change if each lane selected a different filter.

## Days 29–36 · Performance engineering

- [ ] **Day 29 · Build a reproducible timing harness**
  - **Read** [CUDA Guide · Event timing](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html#timing-operations-in-cuda-streams) · [Best Practices · CUDA events](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#using-cuda-gpu-timers)
  - **Before coding.** Mark allocation, copies, launches and synchronization on a timeline. Choose boundaries for kernel-only and end-to-end measurements.
  - **Lab.** Wrap Day 6 in a reusable benchmark. Use five warmups and 20 trials. For very short kernels, time a batch of identical launches and divide by the count. Include a separate host-clock run that waits for completion.
  - **Evidence.** Save individual samples, median and quartiles. Repeat once. Explain whether a claimed improvement is larger than run-to-run variation.

- [ ] **Day 30 · Calculate effective bandwidth**
  - **Read** [Best Practices · Bandwidth](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#bandwidth) · [Best Practices · Effective bandwidth](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#effective-bandwidth-calculation)
  - **Before coding.** Count reads and writes for float copy and vector addition. For N outputs the useful traffic is 8N and 12N bytes respectively.
  - **Lab.** Sweep sizes from 1,024 to 16 million elements as memory permits. Convert CUDA event milliseconds to seconds and divide useful bytes by seconds and 10^9. Compare with a large copy and the model’s published peak if available.
  - **Evidence.** Save GB/s by working-set size. Label effective throughput separately from measured DRAM bandwidth. Explain why a cache-resident result might exceed the DRAM peak.

**Day 30 checkpoint.** Compute useful GB/s from a raw timing. Explain how to distinguish a cache hit, an efficient access pattern and a reduction in host transfer overhead.

- [ ] **Day 31 · Read a GPU timeline**
  - **Read** [Nsight Systems · Systems CLI](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#profiling-from-the-cli) · [Nsight Systems · CUDA trace](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#basic-cuda-trace)
  - **Before coding.** Sketch Day 29’s host calls and GPU work on separate lines. Where should the CPU wait and where might the GPU sit idle?
  - **Lab.** Build with -lineinfo. Run `nsys profile --trace=cuda -o timeline ./bench` on a short case. Locate one allocation, transfer, kernel and synchronization in the timeline. Compare with `nsys stats timeline.nsys-rep`.
  - **Evidence.** Draw a simplified timeline with durations and one idle gap. If tracing is blocked, log host-call boundaries and state which GPU intervals remain unknown.

- [ ] **Day 32 · Profile one kernel with Nsight Compute**
  - **Read** [Nsight Compute CLI · Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#quickstart) · [Nsight Compute · Sections and rules](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#sections-and-rules)
  - **Before coding.** Choose two Day 17 launches. Write down which one you expect to have more resident warps and whether it should be faster.
  - **Lab.** Make a one-kernel mode for ./bench. Run `ncu --set basic --launch-count 1 ./bench` and inspect launch statistics and throughput. Use `ncu --list-sections` to find Occupancy and collect it with `--section Occupancy`.
  - **Evidence.** Compare achieved occupancy with Day 15’s theoretical bound. Use ordinary event times for speed comparisons. If counters are restricted, keep the bound and log the unavailable measurement.

- [ ] **Day 33 · Follow bytes through the profiler**
  - **Read** [Nsight Compute · Memory tables](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#memory-tables) · [Nsight Compute · Cache control](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#cache-control)
  - **Before coding.** Choose the padded transpose and the L2 sweep. Predict which metric should change for each. Decide whether replay could disturb the data you want to observe.
  - **Lab.** Profile one case per run with `ncu --section MemoryWorkloadAnalysis ./bench` when listed. Compare shared bank conflicts for both pitches, then L2 hit rate and DRAM traffic across buffer sizes. Note cache flush policy.
  - **Evidence.** Tabulate one prediction and one observation per pair. With no counters, use modeled bank indices and sector counts and mark cache behavior unresolved.

- [ ] **Day 34 · Build a roofline model**
  - **Read** [PMPP §6.4–6.5, pp. 141–146](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Nsight Compute · Roofline model](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-overview)
  - **Before coding.** Arithmetic intensity is operations per byte. Count a multiply-add as two operations. For a hypothetical 10 TFLOP/s GPU with 500 GB/s, find the intensity at which the two limits meet.
  - **Lab.** Plot min(peak FLOP/s, bytes/s × intensity). Place vector addition at 1/12 FLOP per useful byte. For a square FP32 product, model 2N³ operations and a minimum 12N² bytes. Vary N.
  - **Evidence.** Label both axes and the crossover. Distinguish the ideal traffic model from measured DRAM traffic. Explain why imperfect reuse moves the matrix point.

- [ ] **Day 35 · Measure arithmetic throughput**
  - **Read** [Best Practices · Instruction optimization](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#instruction-optimization) · [Nsight Compute · Roofline analysis](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-analysis)
  - **Before coding.** Count floating-point operations per thread in Day 18’s dependency test. Exclude addressing and integer loop operations from the floating-point count.
  - **Lab.** Sweep the recurrence length while holding the number of threads and output stores constant within each version. Divide operations by seconds and 10^9 for GFLOP/s. Compare each version to Day 34’s model using the matching precision.
  - **Evidence.** Record the operation-count convention, observed plateau and one possible alternative explanation. Check for nonfinite results and inspect an output so the compiler must retain the work.

- [ ] **Day 36 · Diagnose one slow kernel**
  - **Read** [PMPP §6.4–6.5, pp. 141–146](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Nsight Compute · Warp stalls](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#warp-stall-reasons) · [Best Practices · Optimization cycle](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#assess-parallelize-optimize-deploy)
  - **Before coding.** Choose strided copy or the recurrence. Write two competing explanations for its timing and a measurement that could distinguish them.
  - **Lab.** Change one quantity, such as stride or number of independent chains. Use the timer, one relevant profiler counter if available and the same correctness check. Repeat in reverse test order.
  - **Evidence.** Write a short report with the baseline, intervention, spread and what would disprove your explanation. Keep an inconclusive result if the ranges overlap.

## Days 37–48 · Matrix multiplication

- [ ] **Day 37 · GEMM V1 · Define the product**
  - **Read** [PMPP §3.4–3.5, pp. 62–67](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Boehm · Worklog kernel 1](https://siboehm.com/articles/22/CUDA-MMM#kernel-1-naive-implementation)
  - **Before coding.** For A[M,K] and B[K,N], draw the row and column that produce C[1,2]. Work the example by hand for M=2, K=3 and N=4.
  - **Lab.** Write a row-major CPU reference with double accumulation and a naive FP32 GPU kernel. Assign thread x to rows and y to columns for this first version. Guard both coordinates. GEMM means general matrix multiplication. Set alpha to 1 and beta to 0 throughout.
  - **Evidence.** Check a small known product, an identity matrix and M=17, K=31, N=9. Save the first mismatch and maximum absolute error for future versions.

- [ ] **Day 38 · GEMM V2 · Coalesce warp accesses**
  - **Read** [PMPP §6.1, pp. 123–129](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Boehm · Worklog kernel 2](https://siboehm.com/articles/22/CUDA-MMM#kernel-2-global-memory-coalescing)
  - **Before coding.** List A, B and C addresses for warp 0 of a 32 × 8 block at a fixed inner-loop index. Which accesses repeat and which stride by a row?
  - **Lab.** Switch x to columns and y to rows. Update grid dimensions together with the coordinate mapping. Compare V1 and V2 on square, tall and wide products with the same block shape.
  - **Evidence.** Check all Day 37 fixtures. Report median time and GFLOP/s using 2MNK / (seconds × 10^9). Relate one change to the predicted memory sectors.

- [ ] **Day 39 · GEMM V3 · Reuse two tiles**
  - **Read** [PMPP §5.4, pp. 107–112](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Boehm · Worklog kernel 3](https://siboehm.com/articles/22/CUDA-MMM#kernel-3-shared-memory-cache-blocking)
  - **Before coding.** Trace a 4 × 4 product with 2 × 2 tiles. Count how many outputs reuse one loaded A value before the next phase.
  - **Lab.** Use 16 × 16 blocks and two shared tiles. Cooperatively load both, synchronize, accumulate a dot-product segment and synchronize before reusing storage. Start with dimensions divisible by 16.
  - **Evidence.** Verify 16, 32 and 256 square cases. Compare with V2 using the same block shape. Draw the race that the second barrier prevents.

- [ ] **Day 40 · Make tiled products safe at the edges**
  - **Read** [PMPP §5.5, pp. 112–115](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Compute Sanitizer · Synccheck](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#using-synccheck) · [Compute Sanitizer · Memcheck](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#using-memcheck)
  - **Before coding.** For M=17, K=31 and N=9, label invalid entries in the last A and B tiles. Which threads must still reach both barriers?
  - **Lab.** Zero-fill missing operands and guard only the final store after the tiled loop. Run `compute-sanitizer --tool memcheck ./gemm`, then repeat with synccheck where supported.
  - **Evidence.** Test the awkward shape, K=1 and an output smaller than one tile. Check every element and record sanitizer findings separately from numerical error.

**Day 40 checkpoint.** Draw the two tile barriers and zero-filled tail for a rectangular GEMM. Identify one profiler measurement that could explain a slowdown.

- [ ] **Day 41 · GEMM V4 · Test shared tile padding**
  - **Read** [Best Practices · Shared banks](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks) · [CUDA Guide · Bank conflicts](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#shared-memory-bank-conflicts)
  - **Before coding.** Predict bank indices for a warp writing a transposed B tile at pitches 32 and 33. Distinguish a broadcast of one value from competing requests for different values.
  - **Lab.** Adapt Day 25’s 32 × 8 block to compute four rows per thread. Compare transposed B storage with and without one column of padding. Adjust the consumer indices.
  - **Evidence.** Check against V3. Record extra bytes, median time and conflicts if available. Keep the original layout if the transpose adds cost.

- [ ] **Day 42 · GEMM V5 · Accumulate two columns**
  - **Read** [PMPP §6.3, pp. 138–141](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Boehm · Worklog kernel 4](https://siboehm.com/articles/22/CUDA-MMM#kernel-4-1d-blocktiling-for-calculating-multiple-results-per-thread)
  - **Before coding.** Draw a 16 × 32 output tile computed by a 16 × 16 block. Assign each thread two columns 16 positions apart.
  - **Lab.** Start from V3. Load a 16 × 16 A tile and a 16 × 32 B tile. Reuse one A value across two accumulators. Update grid width and guard both output stores independently.
  - **Evidence.** Test N=15, 16, 17, 32 and 33. Compare registers, shared bytes, occupancy limit and time with the single-output kernel.

- [ ] **Day 43 · Expand to a register tile**
  - **Read** [Boehm · Worklog kernel 5](https://siboehm.com/articles/22/CUDA-MMM#kernel-5-increasing-arithmetic-intensity-via-2d-blocktiling) · [CUTLASS · Thread GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#thread-level-gemm)
  - **Before coding.** Draw the outer product of two A values and two B values. How many multiplications can four loaded operands support?
  - **Lab.** Extend V5 to a 2 × 2 register tile using 16 × 16 threads for a 32 × 32 output tile. Load shared panels in two passes each. Start with full tiles and route remaining shapes to V3.
  - **Evidence.** Verify an asymmetric full-tile case and a fallback case. Report register count, spills and GFLOP/s. Identify the cost that could offset the reuse.

- [ ] **Day 44 · GEMM V6 · Widen aligned loads**
  - **Read** [NVIDIA · Vectorized access](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/) · [Boehm · Worklog kernel 6](https://siboehm.com/articles/22/CUDA-MMM#kernel-6-vectorize-smem-and-gmem-accesses)
  - **Before coding.** Find the alignment required for each row start and each tile offset. Why can an aligned allocation still have a misaligned second row?
  - **Lab.** Vectorize one operand’s cooperative loads on full tiles with a compatible stride. Assign a unique loader to each group of four floats, then scatter to the shared layout. Dispatch incompatible shapes to the scalar path.
  - **Evidence.** Verify K=32 and K=33 as well as an offset view. Record which path ran. Compare throughput and inspect the generated load instructions on Day 76.

- [ ] **Day 45 · GEMM V7 · Alternate shared buffers**
  - **Read** [CUTLASS · pipelining](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#pipelining) · [Best Practices · Async copy](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-copy-from-global-memory-to-shared-memory)
  - **Before coding.** Draw the prologue, steady state and final iteration for three K tiles. Mark when each shared buffer becomes safe to overwrite.
  - **Lab.** Use two buffer pairs in V3. Preload the first tile. Stage the next tile in registers, compute with the current one, publish the staged values to the other buffer and synchronize before switching. Skip the final prefetch.
  - **Evidence.** Check one, two and three tiles. Compare shared bytes and occupancy with V3. Alternating buffers alone does not establish that loads overlapped computation.

- [ ] **Day 46 · GEMM V8 · Stage a tile asynchronously**
  - **Read** [CUDA Guide · CUDA pipelines](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/pipelines.html#pipelines) · [Best Practices · Copy example](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-copy-from-global-memory-to-shared-memory)
  - **Before coding.** Mark producer and consumer for each buffer in V7. Identify the two hazards, reading before copy completion and overwriting before all readers finish.
  - **Lab.** Adapt the guide’s two-stage copy to one aligned tile stream on compatible hardware. Keep the wait and block synchronization before consumption. Otherwise trace acquire, commit, wait and release for three tiles and run V7.
  - **Evidence.** Verify the copied tile contents before integrating arithmetic. Record the supported path and compare timings only for equivalent workloads.

- [ ] **Day 47 · Build a cuBLAS reference**
  - **Read** [cuBLAS · setup](https://docs.nvidia.com/cuda/cublas/index.html#using-the-cublas-api) · [cuBLAS · SGEMM](https://docs.nvidia.com/cuda/cublas/index.html#cublas-t-gemm)
  - **Before coding.** cuBLAS uses column-major storage by default. Write the identity for the transpose of AB. Which input pointer should come first for row-major arrays?
  - **Lab.** Create a handle outside the timer. Use `cublasSgemm` with operands B then A, dimensions N, M, K and row-major strides N, K, N. Link with `-lcublas` and check every status. Record math mode.
  - **Evidence.** Check a rectangular product against the CPU before timing. Match input type, accumulation policy and stream. Label any reduced-precision comparison separately.

- [ ] **Day 48 · Publish a matrix benchmark table**
  - **Read** [PMPP §6.6, pp. 145–147](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [cuBLAS · SGEMM](https://docs.nvidia.com/cuda/cublas/index.html#cublas-t-gemm) · [CUTLASS · GEMM hierarchy](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#hierarchical-structure)
  - **Before coding.** Predict winners for square, tall and wide shapes. Which versions impose alignment or tile constraints? Decide which comparisons are fair.
  - **Lab.** Run V1 through V7 and, if complete, V8 alongside cuBLAS on M=K=N=512 plus two rectangular shapes. Add a tail case. Automate warmup, correctness and timing. Record actual dispatch and mark unsupported paths explicitly.
  - **Evidence.** Save median GFLOP/s, spread, error and percent of library throughput at matched precision. Identify one regression and a measurement that explains or challenges it.

## Days 49–58 · Parallel primitives

- [ ] **Day 49 · Build a reduction tree**
  - **Read** [PMPP §10.1–10.2, pp. 211–217](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [CUDA Guide · Atomic add](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#atomicadd)
  - **Before coding.** Sum eight integers by hand. Count rounds, additions and active lanes for interleaved and contiguous worker assignments.
  - **Lab.** Implement a one-block shared-memory sum for 256 threads. Compare a single `atomicAdd` per input into a zeroed scalar with a tree that stores one result. Keep all threads at every block barrier.
  - **Evidence.** Test ones and mixed signs within integer range. Save an active-lane diagram and the two results. Separate output initialization time from reduction time.

- [ ] **Day 50 · Reduce arbitrary lengths**
  - **Read** [PMPP §10.7, pp. 226–228](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [PMPP §10.8–10.9, pp. 228–232](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0)
  - **Before coding.** For 1,003 values and 256 threads per block, compute how many partial sums each pass produces. Repeat for two values per thread.
  - **Lab.** Have each block store one partial. Pad missing reads with zero. Launch again on the partials, alternating buffers until one element remains. Handle an empty input on the host.
  - **Evidence.** Check lengths 0, 1, 255, 257 and 1,000,003. Verify counts with a wide CPU accumulator. Log intermediate lengths for two coarsening factors.

**Day 50 checkpoint.** Rebuild a two-pass sum for 1,003 values. Compare its synchronization with a tiled GEMM and explain why block order cannot affect the result.

- [ ] **Day 51 · Reduce within a warp**
  - **Read** [CUDA Guide · Shuffle functions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-shuffle-functions) · [NVIDIA · Warp primitives](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/)
  - **Before coding.** Draw which lane supplies a value to lane 0 at offsets 16, 8, 4, 2 and 1. Which lanes hold a complete sum?
  - **Lab.** Use a full 32-thread warp and `__shfl_down_sync`. Give out-of-range lanes zero and keep all lanes participating. Store only lane 0. Compare with a shared tree of the same width.
  - **Evidence.** Try 1, 17, 31 and 32 valid values. Explain why returning early from the shuffle sequence would break the full-mask assumption.

- [ ] **Day 52 · Combine warp results safely**
  - **Read** [CUDA Guide · Mask rules](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-sync-intrinsic-constraints) · [Compute Sanitizer · Racecheck](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#using-racecheck)
  - **Before coding.** For a 256-thread block, count partials and identify which warp consumes them. Does exchanging registers inside a warp synchronize the other warps?
  - **Lab.** Reduce each warp, write one shared partial per warp and synchronize the block. Have the entire first warp reduce the eight values with neutral padding. Reuse Day 50’s outer loop.
  - **Evidence.** Check lengths 33, 257 and 1,003 with mixed signs. Run racecheck if available. Compare shared storage and barriers with Day 49.

- [ ] **Day 53 · Express the same sum with groups**
  - **Read** [CUDA Guide · Group partitioning](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cooperative-groups.html#cooperative-groups-partitioning-operations) · [CUDA Guide · Group reductions](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cooperative-groups.html#cooperative-groups-reduction-operators)
  - **Before coding.** Sketch how a block divides into 32-thread tiles. Identify which calls need every block member and which need only a tile.
  - **Lab.** Use cooperative_groups::`tiled_partition<32>` collectively on the block. Replace the first warp-level reduction with a tile reduction for integers. Keep one partial per tile and retain the block synchronization.
  - **Evidence.** Run the Day 52 inputs. Compare results, registers and median time. Annotate each collective with the threads that must enter it.

- [ ] **Day 54 · Measure floating-point reduction error**
  - **Read** [PMPP §A.1–A.4, pp. 519–528](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [PMPP §A.5–A.7, pp. 528–535](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Best Practices · Nonassociativity](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#floating-point-math-is-not-associative)
  - **Before coding.** Evaluate (100000000 + 1) − 100000000 and (100000000 − 100000000) + 1 using rounded FP32 intermediates. Predict what changes in FP64.
  - **Lab.** Port the two reduction trees to floats. Use repeated triples and a seeded mixed-sign input. Compare with a double CPU sum. Keep compiler math flags fixed and vary only the addition order.
  - **Evidence.** Report absolute error and relative error when the reference is far from zero. Explain why a tiny denominator makes a relative error misleading.

- [ ] **Day 55 · Turn a sum into a maximum**
  - **Read** [PMPP §10.8, pp. 228–233](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [CUDA Guide · Warp reduction](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-examples-reduction)
  - **Before coding.** Which padding value leaves every finite negative maximum unchanged? Trace a warp whose final valid lane contains its only positive value.
  - **Lab.** Parameterize the Day 52 block reduction by combination rule and identity. Add a maximum for finite FP32 inputs. Define how the caller handles an empty row.
  - **Evidence.** Verify all-negative data, duplicates and a maximum in the last position at lengths 1, 31, 33 and 4,097. Save both block operations for softmax.

- [ ] **Day 56 · Compute every prefix**
  - **Read** [PMPP §11.1–11.2, pp. 235–244](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [PMPP §11.2–11.3, pp. 238–246](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0)
  - **Before coding.** Trace inclusive sums of [3, 1, 0, 2, 5, 1, 1, 4] at offsets 1, 2 and 4. Name the data each round must preserve.
  - **Lab.** Implement one-block Kogge–Stone scan using two shared buffers. Read the previous round, write the next, then synchronize before swapping. Pad to 256 entries without skipping barriers.
  - **Evidence.** Compare every position with a CPU running sum for lengths 1, 8 and 255. Explain how the final entry relates to a reduction.

- [ ] **Day 57 · Carry a scan across blocks**
  - **Read** [PMPP §11.5–11.6, pp. 251–256](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [PMPP §11.2, pp. 238–244](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0)
  - **Before coding.** Draw three blocks of four values. Which sum must be added to the first result of block 2, counting from zero?
  - **Lab.** Save block totals, scan those totals with one block and add preceding totals back to each local prefix. Limit the exercise to 256 blocks of 256 threads. Convert inclusive sums of flags to exclusive output offsets.
  - **Evidence.** Use the offsets to keep positive values in order. Test none kept, all kept and a mixed case crossing a block boundary. Compare with CPU filtering.

- [ ] **Day 58 · Measure atomic contention**
  - **Read** [PMPP §9.1–9.2, pp. 191–198](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [PMPP §9.3–9.4, pp. 198–203](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [CUDA Guide · Atomic add](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#atomicadd)
  - **Before coding.** Predict how many threads target the same output for constant versus uniform random bytes. Which distribution should benefit from private counters?
  - **Lab.** Count 256 bins using global atomics. Then zero a 256-bin shared histogram per block, synchronize, count with shared atomics, synchronize and merge into global bins. Clear outputs between trials.
  - **Evidence.** Check every bin and verify that the counts sum to the input length. Compare timings for identical distributions and keep the first implementation as a baseline.

## Days 59–66 · Algorithm patterns

- [ ] **Day 59 · Define a convolution at the border**
  - **Read** [PMPP §7.1, pp. 151–156](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [PMPP §7.2, pp. 156–159](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0)
  - **Before coding.** Apply [1, 2, 4] to a single impulse. Reverse the filter and repeat. Which orientation implements convolution under your indexing rule?
  - **Lab.** Extend the Day 19 CPU reference to a nonsymmetric 3 × 3 filter. Document reversal and zero padding. Implement one GPU output per thread, using constant weights from Day 28.
  - **Evidence.** Verify an impulse, a corner impulse and a 17 × 31 image. Compare every pixel. Explain why a symmetric blur alone would hide a reversed index.

- [ ] **Day 60 · Load a convolution halo**
  - **Read** [PMPP §7.4, pp. 163–168](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [PMPP §7.5–7.6, pp. 168–170](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0)
  - **Before coding.** For a radius-one 16 × 16 output tile, count input slots in the 18 × 18 footprint. Assign its extra border slots to threads.
  - **Lab.** Use a strided cooperative loop over the shared footprint. Zero-fill invalid neighbors and synchronize before computing. Compare with the Day 59 kernel on a tiny image and a large one.
  - **Evidence.** Check both sides of tile seams. Report requested input loads per output for an interior tile and compare with time. Explain how cache reuse changes your prediction.

**Day 60 checkpoint.** Trace an eight-element scan, use it to compact flags and explain the purpose of a halo. Give one input that stresses each algorithm.

- [ ] **Day 61 · Sweep a three-dimensional stencil**
  - **Read** [PMPP §8.1–8.2, pp. 173–179](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [PMPP §8.3, pp. 179–183](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0)
  - **Before coding.** Draw a cell and its six face neighbors. Write the flat index and offsets for a grid with x varying fastest. Why are the eight corner neighbors unnecessary?
  - **Lab.** Implement one seven-point averaging sweep with distinct input and output arrays. Copy boundary values unchanged. Use a 9 × 11 × 13 grid and a matching CPU loop.
  - **Evidence.** Test a constant field and one interior impulse. Inspect the seven affected cells and check that every boundary value is unchanged.

- [ ] **Day 62 · Reuse stencil planes in registers**
  - **Read** [PMPP §8.4–8.6, pp. 183–188](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Best Practices · Register pressure](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#register-pressure)
  - **Before coding.** Follow one (x,y) column across four z positions. Mark which previous, current and next values can rotate without another global read.
  - **Lab.** Initialize the output boundaries. Give each thread one interior column. Load three center values, read lateral neighbors and advance the register window one plane per step. Reuse the original boundary handling.
  - **Evidence.** Verify depths 3, 4 and 13, then time a larger case. Count center loads per column and compare registers and parallel work with Day 61.

- [ ] **Day 63 · Make a stable radix partition**
  - **Read** [PMPP §13.1–13.3, pp. 293–300](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [PMPP §11.2, pp. 238–244](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0)
  - **Before coding.** Tag [6, 3, 2, 7, 4, 1] with original positions. Group by the low bit while preserving order within each group.
  - **Lab.** Flag zero bits and compute exclusive zero counts with Day 57. Use the total zeros and preceding one count to place the remaining keys. Scatter into a separate output.
  - **Evidence.** Check destinations form a permutation. Compare against a CPU stable partition with duplicates. Save the tagged order for the next pass.

- [ ] **Day 64 · Sort small unsigned keys**
  - **Read** [PMPP §13.4–13.5, pp. 300–305](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [PMPP §13.6–13.9, pp. 305–310](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0)
  - **Before coding.** Explain why a later pass must preserve the ordering established by earlier bits. Predict what happens if the highest bit is processed first.
  - **Lab.** Repeat Day 63 from least to most significant bit on 8-bit unsigned keys. Alternate buffers and retain the original indices. Keep the scan within Day 57’s size limit.
  - **Evidence.** Compare with a stable CPU sort on repeated, sorted, reverse and random keys. Report passes and temporary bytes per element. Identify one cost of increasing radix width.

- [ ] **Day 65 · Multiply a sparse matrix by a vector**
  - **Read** [PMPP §14.1–14.2, pp. 311–317](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [PMPP §14.3, pp. 317–320](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0)
  - **Before coding.** Convert a 4 × 5 matrix with one empty row to compressed sparse row format. Draw the row offsets, column indices and stored values.
  - **Lab.** Write a dense CPU reference. On the GPU, assign one row per thread and traverse entries between adjacent offsets. Keep an explicit output for empty rows.
  - **Evidence.** Test empty, singleton and full rows. Compare with the dense answer. Count the bytes for values, indices and offsets against the dense matrix.

- [ ] **Day 66 · Balance uneven sparse rows**
  - **Read** [PMPP §14.6–14.7, pp. 325–329](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [NVIDIA · Warp primitives](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/)
  - **Before coding.** Construct two matrices with the same nonzero count, one uniform and one concentrated in a few rows. Predict idle lanes under the Day 65 mapping.
  - **Lab.** Assign one warp per row. Iterate in steps of 32 and combine lane partials using Day 51. Supply zero for lanes with no entries. Compare both mappings without changing the data layout.
  - **Evidence.** Check results against the dense reference with a tolerance for reordered sums. Report row-length statistics and a case where a whole warp costs more.

## Days 67–74 · Advanced CUDA

- [ ] **Day 67 · Benchmark host transfers**
  - **Read** [PMPP §2.4, pp. 31–35](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Best Practices · Pinned memory](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#pinned-memory) · [Best Practices · Host timing](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#using-cpu-timers)
  - **Before coding.** Revisit the 4,012-byte Day 4 copy. Predict when per-call overhead will dominate and when transfer size will dominate.
  - **Lab.** Compare pageable and `cudaMallocHost` buffers for 4 KiB, 1 MiB and 32 MiB. Time each direction separately with a host clock and completion wait, excluding allocation. Release pinned storage with `cudaFreeHost`.
  - **Evidence.** Verify the round trip byte for byte. Report useful GB/s per direction. Explain why these numbers describe the host link rather than the kernel’s DRAM traffic.

- [ ] **Day 68 · Pipeline two independent chunks**
  - **Read** [PMPP §20.5, pp. 462–466](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [CUDA Guide · CUDA streams](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html#cuda-streams) · [Best Practices · Overlap](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-and-overlapping-transfers-with-computation)
  - **Before coding.** Split an odd-length vector into two disjoint intervals. Draw input copies, addition and output copy for each. Which edges are true data dependencies?
  - **Lab.** Use two nonblocking streams with independent pinned buffers. Queue `cudaMemcpyAsync` and Day 6’s kernel in the matching stream. Wait for both before comparing or recycling memory.
  - **Evidence.** Check the split boundary and last value. Compare total wall time with one stream at equal bytes and launch count. Save your predicted timeline.

- [ ] **Day 69 · Verify overlap with events**
  - **Read** [PMPP §20.5–20.8, pp. 466–472](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [CUDA Guide · CUDA events](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html#cuda-events) · [Nsight Systems · CUDA trace](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cuda-trace)
  - **Before coding.** Add a final consumer of both chunks. Which completion events must its stream wait on before it may use either buffer?
  - **Lab.** Record an event in each producer stream after its kernel. In a third stream, wait for both before copying or reducing the combined result. Capture the run with Nsight Systems.
  - **Evidence.** Verify the consumer and annotate overlapping intervals. Record copy-engine capability if available. If tracing is inaccessible, report elapsed time and leave concurrency unconfirmed.

- [ ] **Day 70 · Compare managed and explicit memory**
  - **Read** [CUDA Guide · Unified memory](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html#um-details-intro) · [CUDA Guide · Prefetching](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html#data-prefetching)
  - **Before coding.** Trace which processor first touches each array in a CPU fill, GPU addition and CPU check. Identify potential migrations.
  - **Lab.** On supported systems replace explicit buffers with `cudaMallocManaged`. Compare first use and repeat use. Add prefetch when supported using the signature for your toolkit. Synchronize before the CPU reads the output.
  - **Evidence.** Check all three paths with identical data. Separate setup and steady-state timings. If unavailable, trace the ownership changes and benchmark the explicit version.

**Day 70 checkpoint.** Sketch a two-stream schedule and its dependencies. Explain what evidence would establish overlap and how to separate first-touch cost from steady state.

- [ ] **Day 71 · Capture and replay a CUDA Graph**
  - **Read** [CUDA Guide · Stream capture](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#stream-capture) · [CUDA Guide · Graph intro](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html#introduction-to-cuda-graphs-with-stream-capture)
  - **Before coding.** Sketch a fixed sequence of three small dependent kernels. Which work is repeated on the host each time you enqueue it?
  - **Lab.** Allocate buffers before capture. Capture three vector additions on a nondefault stream with stable pointers and no host waits inside capture. Instantiate once, replay 100 times and compare with ordinary launches.
  - **Evidence.** Use a fresh input or identical reset rule per trial. Verify results and report capture, instantiation and replay costs separately. Estimate the replay count needed to recover setup cost.

- [ ] **Day 72 · Assign work to multiple GPUs**
  - **Read** [CUDA Guide · Enumeration](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html#device-enumeration) · [CUDA Guide · Device selection](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html#device-selection)
  - **Before coding.** Split 1,003 elements between two devices. Write the start, length and device ordinal for each slice and identify who owns each allocation.
  - **Lab.** Enumerate devices. On two GPUs, select each with `cudaSetDevice` before creating its stream, buffers and launch. Wait and clean up on the correct device. On one GPU, run both slices in separate buffers on ordinal 0.
  - **Evidence.** Assemble the outputs in order and compare against the CPU. Record actual device count. The single-device run verifies the partition only.

- [ ] **Day 73 · Test peer transfers**
  - **Read** [CUDA Guide · Peer copies](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html#peer-to-peer-memory-transfers) · [CUDA Guide · Peer access](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html#peer-to-peer-memory-access)
  - **Before coding.** Draw direct and host-staged routes for a buffer. Query `cudaDeviceCanAccessPeer` in both directions before planning a direct test.
  - **Lab.** If supported, enable the required peer access and compare `cudaMemcpyPeerAsync` with an explicit pinned-host route. Synchronize producer and consumer, use a host timer for the full route and restore peer state. Otherwise run a staged round trip on one GPU.
  - **Evidence.** Validate a known sequence, then report bytes, direction and elapsed time. Label single-device bandwidth as a control. Do not infer a physical link type from throughput alone.

- [ ] **Day 74 · Order communication and computation**
  - **Read** [PMPP §20.4, pp. 455–462](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [CUDA Guide · Cross-device events](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html#multi-device-stream-event-and-memory-copy-behavior) · [CUDA Guide · Sync domains](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/memory-sync-domains.html#isolating-traffic-with-domains)
  - **Before coding.** Divide a Day 61 grid into two slabs. Label the boundary planes that must cross and the interior outputs that can run without them.
  - **Lab.** Trace a producer event, boundary copy and consumer wait. Implement the schedule with two streams on one device or reuse Day 73. Read the guide’s fence example and mark which traffic could interfere. Keep default domains for this lab.
  - **Evidence.** Compare one sweep with the original grid, especially the seam. Explain why isolating unrelated traffic cannot replace a required dependency.

## Days 75–82 · Instructions and precision

- [ ] **Day 75 · Read generated PTX**
  - **Read** [NVCC · Emit PTX](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#ptx-ptx) · [PTX ISA · PTX state spaces](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#state-spaces)
  - **Before coding.** Annotate Day 6’s kernel with expected parameter reads, index arithmetic, bounds test, global loads and store.
  - **Lab.** Compile a kernel-only translation unit with `nvcc -O3 -ptx add.cu -o add.ptx`. Locate the entry point, parameter declarations, thread indices and the instructions guarding memory accesses.
  - **Evidence.** Map one source line to its PTX operations. Explain why PTX instruction counts need not match hardware instructions. This lab can run with the compiler alone.

- [ ] **Day 76 · Compare PTX with machine instructions**
  - **Read** [Binary Utilities · cuobjdump](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#cuobjdump-usage) · [Binary Utilities · Instruction sets](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#instruction-set-reference)
  - **Before coding.** Predict how many loads a scalar copy and an aligned `float4` copy require for four consecutive floats. What could a compiler change?
  - **Lab.** Compile Day 27 for the actual GPU with `-O3 -lineinfo` and an explicit supported `-arch=sm_XY`, replacing XY with the target digits. Run `cuobjdump --dump-sass` on the executable. Locate the main copy and tail paths.
  - **Evidence.** Record the load and store widths you can identify. Match one PTX operation to the target’s machine code (SASS). Avoid inferring speed from instruction counts alone.

- [ ] **Day 77 · Tune unrolling with evidence**
  - **Read** [CUDA Guide · Loop unrolling](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#pragma-unroll) · [Binary Utilities · Resource usage](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#cuobjdump-res-usage)
  - **Before coding.** Predict how expanding a fixed inner loop affects branch count, code size and live accumulators. Pick a single full-tile GEMM shape.
  - **Lab.** Build the same V5 loop with default unrolling, an unroll factor of one and a small explicit factor. Hold architecture and flags fixed. Inspect resource usage and count loop branches in the disassembly.
  - **Evidence.** Verify every version. Report time, registers and spills. Explain one tradeoff using both the instructions and measured runtime.

- [ ] **Day 78 · Separate storage and accumulation precision**
  - **Read** [PMPP §A.1–A.4, pp. 519–528](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Best Practices · Numerical accuracy](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#numerical-accuracy-and-precision) · [cuBLAS · GemmEx](https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmex)
  - **Before coding.** Which values in a dot product can change when inputs are rounded to FP16 before accumulation? What error can FP32 accumulation still avoid?
  - **Lab.** Round a small seeded matrix pair to half and back. Compute double references from original and rounded inputs. Use `cublasGemmEx` with half inputs and FP32 compute and output where supported. Otherwise emulate input rounding on the CPU.
  - **Evidence.** Report input-rounding error separately from accumulation error. Include cancellation and a small-magnitude case. Check for overflow before applying tolerances.

- [ ] **Day 79 · Map a product to a Tensor Core tile**
  - **Read** [CUDA Guide · WMMA contract](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#wmma-description) · [CUDA Guide · Supported tiles](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#element-types-and-matrix-sizes)
  - **Before coding.** Choose a supported 16 × 16 × 16 half-input, float-accumulator tile. Identify which operations require all 32 lanes of the warp.
  - **Lab.** Draw A, B and accumulator fragments. Mark matrix layout, leading dimensions and alignment requirements. Trace `load_matrix_sync`, `fill_fragment`, `mma_sync` and `store_matrix_sync` for identity times a numbered matrix.
  - **Evidence.** Save the expected output and a launch diagram. Explain why private fragment element ordering cannot be assumed portable across architectures.

- [ ] **Day 80 · Run one warp matrix multiply**
  - **Read** [CUDA Guide · WMMA example](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#wmma-example) · [CUDA Guide · WMMA restrictions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#wmma-restrictions)
  - **Before coding.** Use Day 79’s diagram to determine the storage and legal strides for a full tile. Which edge checks would create a divergent warp?
  - **Lab.** Implement a one-warp full-tile product with `nvcuda::wmma` on a compatible target. Start with identity, then use small signed integers representable in half. If hardware is unavailable, simulate the tile with the rounded CPU reference.
  - **Evidence.** Compare every element. On a supported GPU inspect SASS for matrix instructions using the architecture reference. Record whether execution or only simulation was verified.

**Day 80 checkpoint.** Connect a source operation to PTX and SASS. Then explain why changing input precision and changing accumulation precision require separate tests.

- [ ] **Day 81 · GEMM V9 · Cover multiple output tiles**
  - **Read** [CUDA Guide · Warp matrix API](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-matrix-functions) · [CUTLASS · Warp GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#warp-level-gemm)
  - **Before coding.** Assign one warp to each 16 × 16 output tile of a 32 × 48 result. Count the multiply-accumulate steps for K=64.
  - **Lab.** Loop over K tiles with one persistent accumulator per warp. Use aligned full tiles and route tails to a compatible reference path. Scale to a larger divisible shape. Without WMMA, trace the warp map and use cuBLAS or CPU tiles.
  - **Evidence.** Validate against rounded inputs. Record eligible shapes and compare with matching Day 78 settings. Account for any input conversion outside the timer.

- [ ] **Day 82 · Audit the matrix results**
  - **Read** [cuBLAS · Compute types](https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmex) · [Nsight Compute · Roofline charts](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts)
  - **Before coding.** Which comparisons remain valid when changing precision, math mode or alignment? Separate FP32 and mixed-precision results into two tables.
  - **Lab.** Retest one square and one rectangular case from Day 48. Include the best scalar version, the best available pipelined version and the warp matrix implementation when available. Use a library baseline for each precision.
  - **Evidence.** Record time, maximum error, operation count and the selected path. Identify one bottleneck you can defend and one profiler measurement still needed.

## Days 83–90 · AI kernels

- [ ] **Day 83 · Port vector addition to Triton**
  - **Read** [Triton · vector add](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html#compute-kernel) · [Triton · benchmark](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html#benchmark)
  - **Before coding.** Map a Triton program ID and a block of offsets to Day 6’s indices. Which offsets in the last program require a mask?
  - **Lab.** Adapt the tutorial to 1,003 elements and two block sizes. Use masked loads and stores. Warm up compilation before timing. Without Triton, trace the offsets in a CPU loop and compare with CUDA indexing.
  - **Evidence.** Check 1, 257 and 1,003 elements against the reference. Compare timings only at equal sizes and timing boundaries. Save the last program’s mask.

- [ ] **Day 84 · Map a GEMM to CUTLASS**
  - **Read** [CUTLASS · launch](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/quickstart.html#launching-a-gemm-kernel-in-cuda) · [CUTLASS · GEMM structure](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#hierarchical-structure)
  - **Before coding.** Match your V5 block, warp and register tiles to the library diagram. Identify where scaling and output conversion happen.
  - **Lab.** Follow the Quickstart launch example for a supported target. Change one matrix shape and document operand layouts, leading dimensions and output type. If building is impractical, trace the provided argument structure and run Day 47.
  - **Evidence.** Check a rectangular case or show the exact pointer offsets for one output. Compare the library contract with your own GEMM interface.

- [ ] **Day 85 · Describe a tile in CuTe**
  - **Read** [CuTe · Shapes and strides](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html#shapes-and-strides) · [CuTe · Matrix layouts](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html#matrix-examples)
  - **Before coding.** Write offsets for a 3 × 4 matrix with strides (4,1), (1,3) and (5,1). Which layout leaves gaps between rows?
  - **Lab.** Construct each shape and stride pair using CuTe or a small CPU indexing function. Enumerate coordinates and offsets. Transpose by exchanging both dimensions and strides.
  - **Evidence.** Check uniqueness, storage span and round-trip coordinates. Relate the padded example to Day 26 and predict which dimension a warp should traverse.

- [ ] **Day 86 · Implement LayerNorm on the CPU**
  - **Read** [Triton · LayerNorm forward](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html) · [PMPP §A.5–A.7, pp. 528–535](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0)
  - **Before coding.** For each row, subtract the mean and divide by the square root of population variance plus epsilon. Apply a per-column scale and bias. Predict the result for a constant row.
  - **Lab.** Write a double reference with epsilon 1e-5 and a two-pass variance. Test widths 1, 33 and 257. Compare identity scale and zero bias with a nontrivial affine transform.
  - **Evidence.** Check the constant row equals its bias. Save inputs and expected outputs. Explain why adding epsilon can make the normalized variance smaller than one.

- [ ] **Day 87 · Fuse a row normalization**
  - **Read** [Triton · LayerNorm forward](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html) · [Triton · Fusion cost](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html#motivations)
  - **Before coding.** Count global reads and writes for separate mean, variance and normalization passes. Which intermediate arrays can stay inside a block?
  - **Lab.** Give one block a row. Reuse the FP32 version of Day 52’s sum for the mean and squared deviations, broadcasting each result with a barrier. Apply scale and bias in the final pass. Start with 256 threads and strided column loops.
  - **Evidence.** Compare with Day 86 on short and long rows. Track maximum error and useful traffic. Identify the extra reads when a row cannot stay in registers.

- [ ] **Day 88 · Compute attention on a tiny input**
  - **Read** [Dao et al. · FlashAttention algorithm 1](https://arxiv.org/abs/2205.14135) · [Triton · attention forward](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)
  - **Before coding.** Draw the shapes of Q, K and V for four tokens and head dimension two. Work out the score matrix QKᵀ divided by the square root of the head dimension.
  - **Lab.** Build a CPU reference. Subtract each score row’s maximum before exponentiation, normalize the weights, then multiply by V. Try equal keys and distinct values.
  - **Evidence.** Verify row sums and check that equal keys yield the mean value vector. Calculate the storage for one FP32 score matrix at sequence lengths 128 and 4,096.

- [ ] **Day 89 · Trace an online softmax update**
  - **Read** [Dao et al. · FlashAttention algorithm 1](https://arxiv.org/abs/2205.14135) · [Triton · attention forward](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)
  - **Before coding.** Split a score row into two tiles. Choose a second tile with a larger maximum. Why can the two independently normalized outputs not simply be added?
  - **Lab.** Keep a running maximum, shifted exponential sum and weighted value sum. On a maximum change rescale both previous sums by exp(oldMax − newMax). Initialize from the first nonempty tile. Normalize after the final tile.
  - **Evidence.** Compare with Day 88 in both tile orders. Record intermediate states and count temporary elements. Distinguish the CPU trace from a fused GPU implementation.

- [ ] **Day 90 · Review fusion decisions**
  - **Read** [Triton · Fused softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html#compute-kernel) · [CUTLASS · GEMM epilogue](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#epilogue)
  - **Before coding.** Pick LayerNorm or attention. Draw the original data flow, marking which intermediate arrays leave the chip in your model.
  - **Lab.** Propose one fusion. Count reads, writes and live values before and after. Compare with a specific step in the Triton kernel or CUTLASS epilogue. Trace one tail case and give a fallback when the tile is too large.
  - **Evidence.** Save a one-page design with an error test, a possible resource cost and one measurement that would make you reject the fusion.

**Day 90 checkpoint.** Sketch an online attention update and a row normalization. Identify the state each must keep and one memory transfer that fusion can remove.

## Days 91–100 · Stable softmax

- [ ] **Day 91 · Specify stable softmax**
  - **Read** [PMPP §A.5, pp. 528–530](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [PyTorch · softmax](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html)
  - **Before coding.** For each nonempty finite row x, define p[i] = exp(x[i] − m) / sum_j exp(x[j] − m), with m the row maximum. Prove that a constant shift cancels.
  - **Lab.** Write a double CPU reference and a reusable checker for finite, nonnegative entries, maximum entry error and row-sum error. Specify behavior for zero rows and reject zero width.
  - **Evidence.** Verify a singleton, equal values and [1000, 1001, 1002]. Save deterministic fixtures, tolerances and the contract for both GPU implementations.

- [ ] **Day 92 · Write a one-thread baseline**
  - **Read** [PMPP §10.7–10.8, pp. 226–231](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Triton · Softmax traffic](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html#motivations)
  - **Before coding.** Draw which elements the first 32 threads read at column zero for a width of 33. Count input passes and output stores.
  - **Lab.** Assign one thread per row. Loop over columns for maximum, shifted denominator and normalized output. Use FP32 and the same stride convention as the CPU. Guard the last row.
  - **Evidence.** Test 32 and 33 rows with widths 1, 33 and 257. Save the baseline timing and the first failing index if any. Preserve this implementation unchanged for comparison.

- [ ] **Day 93 · Stress numerical stability**
  - **Read** [PMPP §A.4–A.5, pp. 527–530](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Best Practices · Numerical accuracy](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#numerical-accuracy-and-precision)
  - **Before coding.** Predict the failure modes of unshifted exponentials for large positive and negative values. What invariant should hold if every integer input increases by 10?
  - **Lab.** Build equal, all-negative, dominant-winner, repeated-maximum and large-offset fixtures. Add a seedable random family. Demonstrate overflow with a tiny unshifted CPU example and run the stable GPU kernel.
  - **Evidence.** Report worst entry and row-sum errors separately. Deliberately corrupt one output with a nonfinite value to prove the checker rejects it, then restore it.

- [ ] **Day 94 · Reduce the row maximum**
  - **Read** [PMPP §10.5–10.6, pp. 223–226](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [CUDA Guide · Warp reduction](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-examples-reduction)
  - **Before coding.** Map a width of 257 to a block of 256 threads. Which lane sees two values and which lanes see none for a width of 31?
  - **Lab.** Assign one block to each row. Visit columns separated by block size. Start local maxima at negative infinity and reuse Day 55. Have one thread store a debug maximum per row.
  - **Evidence.** Compare every maximum at widths 1, 31, 257 and 4,097. Include a negative maximum in the last position and ensure every warp participates.

- [ ] **Day 95 · Reduce the shifted denominator**
  - **Read** [PMPP §10.8, pp. 228–231](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [CUDA Guide · Block barriers](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#thread-block-synchronization-functions)
  - **Before coding.** Mark when each thread needs the shared maximum. Where must a barrier appear before shared scratch storage can be reused?
  - **Lab.** Broadcast the maximum, sum shifted exponentials per thread and reduce the local sums. Save both statistics to a debug buffer. Keep inactive columns neutral and all threads in the collective.
  - **Evidence.** Compare denominators with the double reference. For finite inputs at least one term equals one and none exceeds one. Investigate a denominator outside [1, width] allowing for rounding.

- [ ] **Day 96 · Finish the block softmax**
  - **Read** [PMPP §5.5, pp. 112–115](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Triton · row kernel](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html#compute-kernel)
  - **Before coding.** Count temporary reads and writes you can remove once the row statistics stay within the block. Draw the last barrier before normalization.
  - **Lab.** Combine the maximum, denominator and output stages into one kernel. Broadcast the denominator before dividing. Remove debug stores from the timed path. Use strided, guarded stores for arbitrary row widths.
  - **Evidence.** Run all Day 93 cases with 64, 128 and 256 threads. Check the invariant under adding 10 to small integers. Run memcheck and synccheck when available.

- [ ] **Day 97 · Vectorize without losing tails**
  - **Read** [PMPP §6.1, pp. 124–130](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [NVIDIA · Vectorized access](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/) · [CUDA Guide · Vector alignment](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#vector-types-alignment-requirements-in-device-code)
  - **Before coding.** For widths 1,024 and 1,025, compute the starting byte alignment of rows 0 through 3. Which rows allow an aligned `float4` load and store?
  - **Lab.** Add a vectorized variant for aligned rows. Assign each group of four to one thread, process remaining columns once and keep a scalar fallback for misaligned rows. Preserve full participation in reductions.
  - **Evidence.** Check widths 3, 4, 5, 257 and 1,025 with aligned and shifted base pointers. Record dispatch counts outside timed runs and verify all sentinels.

- [ ] **Day 98 · Run a benchmark sweep**
  - **Read** [PMPP §6.3–6.5, pp. 138–146](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Best Practices · GPU timing](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#using-cuda-gpu-timers) · [Nsight Compute · Memory tables](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#memory-tables)
  - **Before coding.** Predict which widths favor a thread, a block or a vectorized block. Define useful bandwidth as one input read plus one output write per element.
  - **Lab.** Use 1,024 rows and widths 32, 257, 1,024 and 4,097. Sweep legal block sizes 64, 128 and 256. Measure all three designs with identical inputs, five warmups and 20 trials. Keep transfers separate.
  - **Evidence.** Save raw samples, medians, quartiles, effective GB/s and errors. Label fallback rows. Profile a crossover case separately to compare useful bytes with actual traffic.

- [ ] **Day 99 · Compare against a library**
  - **Read** [PMPP §19.2, pp. 436–440](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [PyTorch · softmax](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html) · [Triton · benchmark](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html#benchmark)
  - **Before coding.** Choose a shape where the gap changes. Predict whether the cause is poor coalescing, reduction overhead or limited parallelism.
  - **Lab.** On the same device benchmark `torch.nn.functional.softmax` over the last axis with matching contiguous FP32 data when available. Synchronize timings and disclose output allocation. Otherwise compare with the Day 92 baseline. Vary only width or row count.
  - **Evidence.** Verify the library result too. Include a profiler observation or controlled timing test and one limitation. Avoid cross-machine speedups and unsupported library claims.

- [ ] **Day 100 · Make the results reproducible**
  - **Read** [PMPP §19.4–19.5, pp. 444–446](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) · [Best Practices · Verification](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#verification) · [Nsight Compute · Profiling](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#profiling-applications)
  - **Before coding.** Choose which kernel to dispatch for a short, an awkward and a long row. State the evidence and a shape that could overturn each choice.
  - **Lab.** Rebuild in a clean directory using relative paths. Repeat one correctness suite and one timing sweep. Record compiler flags, hardware model, library versions, seeds and timing boundaries. Save the reference, kernels and a small results table.
  - **Evidence.** Write a one-page decision with error bounds, supported shapes, a slowdown and the next experiment. Check the public package for machine identifiers and raw reports before sharing.

**Day 100 checkpoint.** Defend a kernel choice with correctness, timings and a counterexample. Reproduce one result from the saved commands without relying on notebook state.

## Lab guide

### Test before timing

Use deterministic inputs, a tiny known case, an exact block and a tail. Check every CUDA status, cudaGetLastError() after launch and completion status before reading results. Report the first mismatch. Use signed differences or a wider accumulator where needed.

### Compare numbers

Require exact integer counts. For floats, first reject unexpected nonfinite results. Start with absolute error ≤ 1e−6 + 1e−5 × |reference|. Set tolerances before benchmarking. Revisit them for long sums and mixed precision with a double reference. Track softmax row sums separately.

### Time one stream

Allocate and initialize before timing. Warm up five times. Record start and end CUDA events in the same stream around the work, wait for the end event and read milliseconds. Collect 20 samples. Report the median and the 25th and 75th percentiles. Profile separately.

### Time the entire operation

Use a monotonic host clock. Wait for earlier work before starting and for every participating stream before stopping. Label whether allocation, preprocessing and transfers are included. Keep input data, precision, timing boundaries and math mode equal.

### Interpret the numbers

Effective GB/s = useful bytes / (seconds × 10^9). GFLOP/s = floating-point operations / (seconds × 10^9). Count a fused multiply-add as two. Speedup = baseline time / candidate time. A ratio below one is a slowdown. Report profiler traffic separately from useful bytes.

### Keep a public lab log

Record the day, kernel, GPU model, toolkit, flags, seed, shape, launch, error and timings. Add a prediction and one observation. Keep raw profiles, environment dumps and terminal screenshots private. Remove hostnames, account names, device IDs, paths and credentials from shared extracts.

## Exercise locations

| Chapter | Book | PDF |
|---|---|---|
| 2 | 44–46 | 67–69 |
| 3 | 67–68 | 90–91 |
| 4 | 90–92 | 113–115 |
| 5 | 119–121 | 142–144 |
| 6 | 146–147 | 168–169 |
| 7 | 171 | 190 |
| 8 | 188–189 | 206–207 |
| 9 | 209–210 | 226–227 |
| 10 | 232–233 | 249–250 |
| 11 | 260–261 | 276–277 |
| 12 | 289 | 304 |
| 13 | 310 | 322 |
| 14 | 329 | 341 |
| 15 | 353–354 | 364–365 |
| 16 | 388 | 399 |
| 17 | 413 | 423 |
| 18 | 431 | 441 |
| 20 | 472–473 | 479–480 |
| 21 | 493–494 | 499–500 |
| A | 535–536 | 539–540 |
