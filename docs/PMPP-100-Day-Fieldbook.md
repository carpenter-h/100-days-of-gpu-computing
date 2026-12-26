# 100 days of GPU computing

Start with data parallelism in §2.1. Build your first CUDA kernels for vector addition and image processing. Work through Chapters 2–23 and Appendix A, then benchmark two versions of softmax.

*Wen-mei W. Hwu, David B. Kirk and Izzat El Hajj, Programming Massively Parallel Processors: A Hands-on Approach, 4th edition (2023).*

## How to use this plan

You’ll need basic C++ loops, arrays and pointers, plus access to one NVIDIA GPU with the CUDA Toolkit and its compiler, nvcc. A remote machine is fine. With no GPU today, finish the CPU reference and index trace, then queue the GPU test for your next session.

Budget 90 minutes per study day. Spend 20 reading, 50 coding or tracing, 15 checking results and 5 writing down what surprised you. Allow up to two hours for harder labs. If time runs short, finish the daily task first and save the extra exercise for review.

Use the section number to start and stop reading. Book is the printed page. PDF counts from the cover in your file. Some sections share a page. Ex 2 / 4, 9 means Chapter 2, exercises 4 and 9. The final table lists exercise locations.

Check off a day after you can show the result or explain the trace. Every tenth day, try the checkpoint without looking. If you get stuck, repeat the smallest failing example before moving on.

## Roadmap

| Days | Focus | Reading |
|---|---|---|
| 1–10 | Your first CUDA kernels | Chapters 2–3 |
| 11–20 | From pixels to matrices | Chapters 3–5 |
| 21–30 | Optimizing matrix multiplication | Chapters 5–6 |
| 31–40 | Convolution, stencils and histograms | Chapters 7–9 |
| 41–50 | Reduction and numerical accuracy | Chapters 9–11 + Appendix A |
| 51–60 | Scan, merge and sorting | Chapters 11–13 |
| 61–70 | Irregular data on the GPU | Chapters 13–15 |
| 71–80 | Neural networks and case studies | Chapters 16–18 |
| 81–90 | Streams, clusters and nested launches | Chapters 19–23 |
| 91–100 | Capstone · Stable softmax | Independent project · PMPP review |

## Days 1–10 · Your first CUDA kernels

**Chapters 2–3** · How do you decide which work to give each GPU thread?

- [x] **Day 1 · Turn three colors into gray and compare with a running sum**  
  §2.1 · Book 23–27 · PDF 46–50  
  - **Read** §2.1, pp. 23–27 (PDF 46–50). Start at the first page of Chapter 2. In Fig. 2.2, pick one output pixel and identify all the inputs you need to calculate it. Data parallelism means applying the same operation to different pieces of data independently. Today you’ll decide which part of a C++ program can be split up that way.
  - **Exercise 1 · Calculate one pixel.** An RGB pixel contains three intensities, red, green and blue. Use three pixels in this order, `(255,0,0)`, `(0,255,0)` and `(0,0,255)`. For this exercise use the simplified integer rule `gray = (30*r + 59*g + 11*b) / 100`. Keep only the whole-number part. For red, `7650 / 100` gives 76. Work out green and blue.
  - **Exercise 2 · Compare two jobs.** Make three rows with columns for pixel number, gray value and running sum. The first running sum equals the first gray value. Each later sum adds the new gray value to the previous sum. Cover the first two rows. Which of the two entries in row 3 can you compute from just the blue pixel using these rules?
  - **Code 1 · Write `day01.cpp`.** Create `int gray(int r, int g, int b)` using the rule above. Store the nine inputs in a flat array in red, green, blue order. For pixel `i`, pass entries `3*i`, `3*i+1` and `3*i+2` to the function. Save each answer in `grayValues[i]`. Use integers for the arithmetic.
  - **Code 2 · Write the second loop.** Start `int total = 0`. Visit the three gray values in order. Add each to `total` and save the new total in `running[i]`. Print a row for each pixel showing its index, gray value and running sum. Run `c++ -std=c++17 day01.cpp -o day01 && ./day01`.
  - **Check your work.** Expect gray values `[76, 150, 28]` and running sums `[76, 226, 254]`. Explain why three workers can compute the gray values simultaneously, while the last iteration of your running-sum loop needs the previous total. Save the `gray` function for Day 9.

- [ ] **Day 2 · Confirm that a CUDA program can see a GPU**  
  §2.2 · Book 27–28 · PDF 50–51  
  - **Read** §2.2, pp. 27–28 (PDF 50–51). Look at Fig. 2.3. The host is the CPU side of the program. The device is the GPU. A kernel is a function that many GPU threads execute. In your own words, explain what it means for the host to launch a kernel.
  - **Paper exercise · Plan the grayscale program.** Imagine moving yesterday’s pixel conversion to the GPU. Write down these steps in execution order and label each step CPU, GPU or data transfer. Prepare the input pixels, copy them to the GPU, run the grayscale kernel, copy the result back and print the gray values. Mark the step where different pixels can be processed independently.
  - **Exercise 1 · Find the machine that will run your code.** Use a terminal on a computer with an NVIDIA GPU. If you are working from a Mac without one, use a remote GPU machine for this session. Run `nvidia-smi` there and copy the GPU model and driver version into your notes. The driver lets software communicate with the GPU.
  - **Exercise 2 · Find the compiler.** Run `nvcc --version` in the same terminal. Record the release number it prints. The compiler translates your CUDA source file into a program. Explain which command you would use to answer “Which GPU is here?” and which answers “Can I compile CUDA code here?”
  - **Code 1 · Create `device_count.cu`.** Include `cuda_runtime.h` and `iostream`. Inside `main`, initialize `int count = 0`. Call `cudaError_t result = cudaGetDeviceCount(&count)`. The function writes the number of visible GPUs into `count` and returns a separate status in `result`.
  - **Code 2 · Handle both outcomes.** If `result != cudaSuccess`, print `cudaGetErrorString(result)` and return 1. Otherwise print `count`. If the count is zero, print a message explaining that this process cannot see a GPU.
  - **Run and check.** Compile with `nvcc device_count.cu -o device_count`, then run `./device_count`. Save the three outputs from the terminal. You’re ready for Day 4 when the program reports at least one GPU. If a command fails, record which one and the exact error. Day 3 runs on the CPU while you resolve it.

- [ ] **Day 3 · Build a CPU answer key for vector addition**  
  §2.3 · Book 28–31 · PDF 51–54  
  - **Read** §2.3, pp. 28–31 (PDF 51–54). Find the loop that adds two vectors. A vector here is an ordered array of numbers. Each output slot contains the sum of the two inputs at that same position.
  - **Exercise · Trace the reads and writes.** Take `A = [2, 5, -1, 4]` and `B = [3, -2, 7, 0]`. Make four rows labeled `i = 0, 1, 2, 3`. For each, write the two values read and the value stored in `C[i]`. For example, at `i = 0` you read 2 and 3, then write 5. Circle the two input slots used at `i = 2`.
  - **Code 1 · Implement `vecAddCPU` in `day03.cpp`.** Give the function two input arrays, one output array and a length `n`. Loop over indices 0 through `n-1`, writing `C[i] = A[i] + B[i]`. Test the four inputs first. Compare the printed output with your paper table.
  - **Code 2 · Write a checker.** Give `check` an expected array, an actual array and their length. Compare matching entries in order. On the first difference, print the index, expected value and actual value, then return false. Return true only after all comparisons succeed.
  - **Code 3 · Make a repeatable larger test.** Include `random` and `vector`. Use `std::mt19937 rng(42)` and `std::uniform_int_distribution<int> pick(-10, 10)`. Fill two `std::vector<float>` inputs of length 1,003 by calling `pick(rng)` for each entry. Use `vecAddCPU` to fill `expected`. Keep this input generator for later days.
  - **Check your checker.** Copy `expected` to `actual` and increase only `actual[17]` by 1. Run the checker, restore that slot and run it again. Compile with `c++ -std=c++17 day03.cpp -o day03 && ./day03`. You should see `[5, 3, 6, 4]` for the small example, a mismatch at 17, then a pass. These small integer sums are exact as floats.

- [ ] **Day 4 · Send 1,003 numbers to the GPU and bring them back**  
  §2.4 · Book 31–35 · PDF 54–58 · Ex 2 / 5–8  
  - **Read** §2.4, pp. 31–35 (PDF 54–58). For each call to `cudaMalloc`, `cudaMemcpy` and `cudaFree`, identify what changes in memory. Today you only move data. You will add the numbers on Day 6.
  - **Book exercises** · Chapter 2, questions 5–8, p. 45 (PDF 68). For each, choose an answer and justify it in one sentence. In order, identify the allocation size in bytes, how the function gives you back an address, which argument is the destination of a copy, and the type of a CUDA status code.
  - **Paper exercise · Account for the bytes.** Draw three boxes labeled CPU input, GPU buffer and CPU output. Draw two copy arrows in that order. If each float occupies 4 bytes, work out the size of one box and the total number of bytes transferred across both arrows.
  - **Code 1 · Prepare `roundtrip.cu`.** Reuse the Day 3 generator for 1,003 floats in `input`. Make a second CPU vector named `returned` with 1,003 entries initially set to 999, a value the generator cannot produce. Set `size_t bytes = input.size() * sizeof(float)` and `float* d = nullptr`. The pointer `d` will hold the GPU buffer’s address.
  - **Code 2 · Allocate and copy.** Allocate the buffer with `cudaMalloc(&d, bytes)`. Copy into it with `cudaMemcpy(d, input.data(), bytes, cudaMemcpyHostToDevice)`. The first argument is where the values go. For the return trip, write the call yourself using `returned.data()` as destination, `d` as source and `cudaMemcpyDeviceToHost` as direction. Release `d` with `cudaFree(d)`.
  - **Code 3 · Catch errors.** Use Day 2’s status check after every CUDA call. Print the failed operation and error message if anything goes wrong. Stop before using an invalid buffer. Compile and run with `nvcc roundtrip.cu -o roundtrip && ./roundtrip`.
  - **Check your work.** Compare `input` and `returned` with Day 3’s checker. Expect 1,003 matches, 4,012 bytes per copy and 8,024 bytes transferred in total. If some values are still 999, check the copy size and the destination first.

- [ ] **Day 5 · Find the array index assigned to each GPU thread**  
  §2.5 · Book 35–40 · PDF 58–63 · Ex 2 / 1–3  
  - **Read** §2.5, pp. 35–40 (PDF 58–63). A thread executes one instance of a kernel. A block groups threads. A grid is all the blocks in one launch. A thread’s local number starts again at zero in each block, so you also need its block number to locate its output.
  - **Book exercises** · Chapter 2, questions 1–3, pp. 44–45 (PDF 67–68). Use four threads per block. For each question, list the positions assigned to the first two threads of block 1 before choosing a formula. Compare one output per thread, two adjacent outputs, and two outputs separated by the block width.
  - **Paper exercise · Fill 12 rows.** Suppose you need 10 outputs, indexed 0 through 9. Launch three blocks of four threads. Write columns for block number `b`, local thread number `t`, global index `i` and whether the thread should write. Use `i = 4*b + t`. For example, block 1, thread 2 gets index 6. Complete all combinations of `b = 0, 1, 2` and `t = 0, 1, 2, 3`.
  - **Code 1 · Simulate the launch on the CPU.** In `day05.cpp`, create `int writes[10] = {}` and `int skipped = 0`. Use an outer loop over the three blocks and an inner loop over their four threads. Compute `i` from the two loop counters. If `i < 10`, increment `writes[i]`. Otherwise increment only `skipped`. Print both counters and compare with your table.
  - **Code 2 · Translate the loop body into a kernel.** Create `add_kernel.cuh` with the function signature `__global__ void add(const float* A, const float* B, float* C, int n)`. Inside the function, use `blockIdx.x` for `b`, `blockDim.x` for the number of threads per block, and `threadIdx.x` for `t`. Compute one global index. Only if `i < n`, write the sum at index `i`. CUDA supplies the block and thread numbers when you launch the kernel tomorrow.
  - **Check your work.** Run `c++ -std=c++17 day05.cpp -o day05 && ./day05`. You should see ten ones in `writes` and `skipped = 2`. Identify which threads would access positions 10 and 11 without the guard. Save the kernel header for Day 6.

- [ ] **Day 6 · Run vector addition on the GPU and verify every answer**  
  §2.6–2.7 · Book 40–43 · PDF 63–66 · Ex 2 / 4, 9  
  - **Read** §§2.6–2.7, pp. 40–43 (PDF 63–66). Find the two numbers that control a kernel launch. The first gives the number of blocks and the second gives the number of threads in each block.
  - **Book exercises** · Chapter 2, questions 4 and 9, pp. 45–46 (PDF 68–69). For each launch, distinguish the number of threads that start the kernel from the number that reach the guarded assignment. Write down the multiplication that gives total threads.
  - **Paper exercise · Plan the launch.** For `n = 1003` and `threads = 256`, calculate how many elements three complete blocks can handle. How many remain? Add one more block if any remain. In C++, integer division drops the remainder, so use `blocks = (n + threads - 1) / threads` to round up.
  - **Code 1 · Assemble `vec_add.cu`.** Include `cuda_runtime.h` and your `add_kernel.cuh`. Bring over Day 3’s generator, `vecAddCPU` and checker, leaving out the old `main`. In the new `main`, generate A and B, compute `expected` on the CPU and initialize an output vector `actual` to 999.
  - **Code 2 · Prepare GPU memory.** Use Day 4’s allocation pattern three times for `dA`, `dB` and `dC`. Each buffer needs `n * sizeof(float)` bytes. Copy A to `dA` and B to `dB`. Explain why you can leave `dC` empty before the launch.
  - **Code 3 · Launch and retrieve.** Call `add<<<blocks, threads>>>(dA, dB, dC, n)`. Check `cudaGetLastError()` for a launch failure, then check `cudaDeviceSynchronize()` to wait for execution and catch runtime errors. Copy `dC` to `actual.data()`. Release all three device buffers. Check every CUDA return value.
  - **Check your work.** Run `nvcc vec_add.cu -o vec_add && ./vec_add`. Print the block count, total launched threads, unused threads and mismatches. Expect 4 blocks, 1,024 threads, 21 unused threads and zero mismatches. Explain why the final block still has 256 threads even though only 235 write.

- [ ] **Day 7 · Test what happens just below and above a block boundary**  
  §2.8 · Book 43–46 · PDF 66–69 · Ex 2 / 10  
  - **Read** §2.8, pp. 43–46 (PDF 66–69). Review the difference between a host function, a function called on the GPU and a kernel that the CPU launches.
  - **Book exercise** · Chapter 2, question 10, p. 46 (PDF 69). Suppose both the CPU reference and the GPU kernel need an identical one-line arithmetic function. Write its declaration using the two qualifiers that allow it to be called from either side. Explain why it can return a number directly to its caller.
  - **Paper exercise · Predict the extra block.** Draw a table with columns for length, threads per block, blocks required, launched threads and skipped threads. Fill it for lengths 255, 256 and 257 using blocks of 256. When you add the 257th element, explain how many extra threads launch and how many of those actually write.
  - **Code 1 · Make the test reusable.** Copy Day 6’s program to `boundaries.cu`. Put one complete test in `runCase(int n, int threads)`. If `n == 0`, report an empty result and return before allocating or launching. For positive lengths, generate fresh inputs, compute the CPU result, run the GPU version, compare and free memory.
  - **Code 2 · Run 12 cases.** Loop over block sizes 128 and 256. For each size, loop over lengths `0, 1, 255, 256, 257, 1000003`. Print one line per pair with the predicted block count, unused threads and pass or fail. Include the first mismatch if a case fails. Run `nvcc boundaries.cu -o boundaries && ./boundaries`.
  - **Check your work.** Expect 12 passes, including two empty cases. With 256 threads per block, lengths 255, 256 and 257 need 1, 1 and 2 blocks, leaving 1, 0 and 255 threads unused. If only the 257 case fails, inspect how you round the block count and whether the last output stayed at its initial value.

- [ ] **Day 8 · Assign one thread to each pixel of a rectangular image**  
  §3.1 · Book 47–51 · PDF 70–74 · Ex 3 / 3  
  - **Read** §3.1, pp. 47–51 (PDF 70–74). A 2D launch gives each block and thread an x coordinate and a y coordinate. In this exercise x counts columns from the left and y counts rows from the top. Both start at zero.
  - **Book exercise** · Chapter 3, question 3, pp. 67–68 (PDF 90–91). Write out the block width and height, then the grid width and height. Multiply the dimensions in pairs to answer parts a–c. For part d, count only threads whose row and column both pass the condition.
  - **Paper exercise · Draw six rectangles.** The image has 37 columns and 19 rows. Each block covers 16 columns and 16 rows. Divide 37 and 19 separately by 16 and round each result up. Draw the resulting grid of blocks. Across the top, label the columns each block covers, starting with 0–15. Mark the last valid column and row. How many valid pixels are in the bottom-right block?
  - **Code 1 · Simulate a 2D launch in `day08.cpp`.** Create 703 zeroed counters, one per pixel, and a separate `skipped` counter. Write four nested loops over block row `by`, block column `bx`, local row `ty` and local column `tx`. The local coordinates each run from 0 through 15. Compute `row = 16*by + ty` and `col = 16*bx + tx`.
  - **Code 2 · Count writers.** If `row >= 19` or `col >= 37`, increment `skipped` and continue. Otherwise use `i = row*37 + col` and increment `writes[i]`. This stores the image one complete row after another. Scan the counters and print any position whose count differs from one.
  - **Check your work.** Run `c++ -std=c++17 day08.cpp -o day08 && ./day08`. The grid has 3 blocks across and 2 down. Of 1,536 threads, 703 write and 833 skip. The bottom-right block has 5 valid columns and 3 valid rows, so 15 pixels. Keep the two coordinate calculations for tomorrow.

- [ ] **Day 9 · Convert a 37 × 19 color image to grayscale on the GPU**  
  §3.2 · Book 51–58 · PDF 74–81 · Ex 3 / 4–5  
  - **Read** §3.2, pp. 51–58 (PDF 74–81). Look for the difference between a pixel’s position and the position of its red channel. Each input pixel occupies three consecutive bytes. Each output pixel occupies one byte.
  - **Book exercises** · Chapter 3, questions 4–5, p. 68 (PDF 91). For question 4, calculate how many full rows or columns come before the requested entry, then add the offset inside the last row or column. For question 5, first count complete 2D slices, then complete rows, then the remaining columns.
  - **Paper exercise · Locate the corners.** Make four rows for `(row, col)` equal to `(0,0)`, `(0,36)`, `(18,0)` and `(18,36)`. Calculate the pixel index `i = row*37 + col` and the red-channel position `3*i` for each. Green and blue follow at `3*i+1` and `3*i+2`.
  - **Code 1 · Make a test image in `grayscale.cu`.** Create an `unsigned char` input array of 2,109 entries. For each pixel, set red to its column, green to its row and blue to 100. Then overwrite the four corners in the order above with pure red, pure green, pure blue and white, using 255 for a fully lit channel. Use Day 1’s CPU function to calculate 703 expected gray values.
  - **Code 2 · Write the kernel.** Translate yesterday’s coordinates to `blockIdx.x * blockDim.x + threadIdx.x` for the column and the corresponding `.y` expression for the row. Return immediately for an invalid row or column. Read the three color channels, use the same integer formula as Day 1 and store the result at `out[i]`. Keep intermediate arithmetic in `int` so it can hold values larger than 255.
  - **Code 3 · Run the comparison.** Allocate 2,109 input bytes and 703 output bytes on the GPU. Copy the image to the GPU. Use `dim3 block(16,16)` and `dim3 grid(3,2)`. Launch your kernel, check errors as on Day 6, copy the output back, free both buffers and compare every pixel with the CPU. Run `nvcc grayscale.cu -o grayscale && ./grayscale`.
  - **Check your work.** Expect zero mismatches. Pixel positions `0, 36, 666, 702` should contain `76, 150, 28, 255` respectively. If only one color looks right, check the three channel offsets. If errors begin at the second row, check the width used in `row*width + col`.

- [ ] **Day 10 · Blur a grayscale image and verify the corner pixels**  
  §3.3 · Book 58–62 · PDF 81–85  
  - **Read** §3.3, pp. 58–62 (PDF 81–85). In Fig. 3.7, identify the nine input pixels used to produce one interior output. In Fig. 3.8, find where the kernel checks whether an output exists and where it checks whether each neighbor exists. Explain why those are two different questions.
  - **Paper exercise · Work out three pixels.** Draw a 3 × 3 image. Set the top-left pixel to 180 and all eight others to 0. To blur a pixel, center a 3 × 3 box on it. Add only the values inside the image, including the center, then divide by the number you included. For the top-left corner you have four values, so the answer is `(180 + 0 + 0 + 0) / 4 = 45`. Calculate the top-middle and center outputs yourself.
  - **Code 1 · Build a CPU reference in `blur.cu`.** Use separate input and output arrays. Visit each output row and column. Set `sum` and `count` to zero for that pixel. Loop over row and column shifts from −1 through 1. For each neighboring position inside the image, add the input value to `sum` and increment `count`. Store `sum / count` using integer division. Use signed integers for the coordinates so negative neighbors are easy to reject.
  - **Code 2 · Port the inner calculation to the GPU.** Reuse the 2D thread coordinates from Day 9. Each thread computes one output, so remove the CPU loops over all output rows and columns. Keep the two loops over neighboring positions. Return if your output falls outside the image. Skip individual neighbors that fall outside. Explain why writing the result directly into the input could change a neighboring thread’s answer.
  - **Code 3 · Run three tests.** Allocate separate GPU input and output buffers with one byte per pixel. Use 16 × 16 blocks and round up the block count separately for width and height. Test the 3 × 3 paper example, a 37 × 19 image filled with 100, and the grayscale output from Day 9. Check the launch and synchronization, copy back to the CPU, compare every output and free both buffers. Run `nvcc blur.cu -o blur && ./blur`.
  - **Check your work.** For the 3 × 3 input, the output rows should be `[45, 30, 0]`, `[30, 20, 0]` and `[0, 0, 0]`. Every pixel of the constant image should remain 100, even at the edges. All three GPU outputs should match the CPU exactly. If the corners look too dark, check whether you divided by 9 after counting fewer than 9 values.
  - **Ten-day checkpoint.** Close Day 6’s code. Write the vector addition kernel and its block-count calculation from memory. For 1,003 elements and blocks of 256, explain which 21 threads skip the write. Then explain why neighboring blur threads may safely read the same input pixel when they write to separate output positions.

**Checkpoint**  
Write vector addition from memory. For 1,003 elements and blocks of 256, explain why 21 threads skip the write. Explain how blur threads can safely share an input pixel.

## Days 11–20 · From pixels to matrices

**Chapters 3–5** · Which data can a group of threads share safely?

- [ ] **Day 11 · Start with a matrix and a vector**  
  §3.4 · Book 62–66 · PDF 85–89 · Ex 3 / 2 adapt  
  Assign one output row to each thread. Calculate a 3 × 4 matrix times a length-4 vector by hand. Test your code on that example and on 127 × 33.

- [ ] **Day 12 · Multiply square matrices**  
  §3.4 · Book 62–66 · PDF 85–89  
  Start with two 2 × 2 inputs and compute each dot product on paper. Assign one GPU thread per output. Check a 17 × 17 matrix times the identity, then compare two dense 32 × 32 inputs with a CPU loop.

- [ ] **Day 13 · Handle rectangular matrices**  
  §3.4–3.5 · Book 62–67 · PDF 85–90  
  Extend Day 12 to M × K times K × N. Use K, N and N as row strides for A, B and C. Test (3 × 5)(5 × 2) and (63 × 17)(17 × 35). Keep this version as your baseline.

- [ ] **Day 14 · Change who owns the output**  
  §3.4 review · Book 62–68 · PDF 85–91 · Ex 3 / 1  
  Try one row and then one column per thread. Reuse yesterday’s tests. For each mapping, count the launched threads and the dot products per thread.

- [ ] **Day 15 · Schedule blocks**  
  §4.1–4.3 · Book 69–74 · PDF 92–97 · Ex 4 / 4  
  Draw two legal orders for four blocks on two streaming multiprocessors (SMs), the units that run blocks. Explain why a block cannot rely on its neighbor finishing first.

- [ ] **Day 16 · Trace a warp**  
  §4.4–4.5 · Book 74–83 · PDF 97–106 · Ex 4 / 2–3  
  A warp is a group of 32 threads. Mark the active threads for an even-index branch and a final partial block. Count how many warps take both paths in each case.

- [ ] **Day 17 · Estimate occupancy**  
  §4.6–4.7 · Book 83–87 · PDF 106–110 · Ex 4 / 6–7  
  Occupancy is the fraction of a processor’s warp capacity in use. Bound the number of resident blocks using both thread and block limits. Identify which limit binds.

- [ ] **Day 18 · Inspect your GPU**  
  §4.8–4.9 · Book 87–90 · PDF 110–113 · Ex 4 / 8–9  
  Print the SM count, warp size, maximum threads per block and shared memory per block. Check whether an 8 × 8, 16 × 16 or 32 × 32 block is legal.

- [ ] **Day 19 · Classify memory**  
  §5.1–5.2 · Book 93–103 · PDF 116–126 · Ex 5 / 1, 4  
  For a matrix product, classify the inputs, output, partial sum and a shared tile by location, lifetime and readers. Explain why sharing helps less for matrix addition.

- [ ] **Day 20 · Draw a tiled product**  
  §5.3 · Book 103–107 · PDF 126–130 · Ex 5 / 2  
  Trace one output tile for an 8 × 8 product. Count input loads for tile widths 2 and 4. Predict how many times each loaded value is reused within a block.

**Checkpoint**  
Trace a dot product, name the thread that owns its output, and show which input values its neighbors also need. Explain where a block barrier can help.

## Days 21–30 · Optimizing matrix multiplication

**Chapters 5–6** · Which change helped, by how much, and for which shapes?

- [ ] **Day 21 · Build the first tiled kernel**  
  §5.4 · Book 107–112 · PDF 130–135 · Ex 5 / 3  
  Start with square matrices divisible by 16. Load two tiles into shared memory. Keep both block barriers. Verify results for sizes 16, 32 and 256.

- [ ] **Day 22 · Handle boundary tiles**  
  §5.5 · Book 112–115 · PDF 135–138 · Ex 5 / 10  
  Zero-fill invalid inputs, keep every thread at both barriers, and guard the final store. Test M = 17, K = 31, N = 9 and a product smaller than one tile.

- [ ] **Day 23 · Account for resources**  
  §5.6–5.7 · Book 115–118 · PDF 138–141 · Ex 5 / 6–7, 12  
  For widths 8 and 16, compute bytes per block for two single-precision tiles. Estimate how many blocks fit using shared memory alone. Check other limits separately.

- [ ] **Day 24 · Build a timing harness**  
  §5.4 review · Book 107–112 · PDF 130–135 · Ex 5 / 5  
  Use CUDA events to time just the kernels. Compare untiled and tiled multiplication at sizes 128, 512 and 1,024. Measure transfers separately with a host timer.

- [ ] **Day 25 · Trace memory addresses**  
  §6.1 · Book 123–129 · PDF 145–151 · Ex 6 / 3  
  List the addresses read by neighboring threads for a row and a column. Predict which reads can combine into fewer memory transactions, a process called coalescing.

- [ ] **Day 26 · Change the access pattern**  
  §6.1 continued · Book 129–133 · PDF 151–155 · Ex 6 / 1  
  Use row-major A and column-major B as in Fig. 6.4. Load consecutive addresses into shared memory, then change how the tile is read. Compare with a direct strided version on identical data.

- [ ] **Day 27 · Investigate latency**  
  §6.2 · Book 133–138 · PDF 155–160  
  Time the same large vector addition with 64, 128 and 256 threads per block. Explain how another ready warp can run while one waits for data. Record any plateau.

- [ ] **Day 28 · Give each thread more work**  
  §6.3 · Book 138–141 · PDF 160–163  
  Modify the tiled kernel to accumulate two output columns per thread. Start with divisible sizes. Count accumulators and record how the launch dimensions change.

- [ ] **Day 29 · Diagnose one bottleneck**  
  §6.4–6.5 · Book 141–146 · PDF 163–168 · Ex 6 / 4  
  Calculate operations per byte for each book variant. Pick one change from Table 6.1 and predict its effect. Compare with a profiler counter or a controlled timing test.

- [ ] **Day 30 · Write your first benchmark note**  
  §6.6 review · Book 145–147 · PDF 167–169  
  Compare the baseline and tiled code on square, tall and wide products. Include the two-column version where valid. Report errors, median times and one unresolved question.

**Checkpoint**  
Show a timing table for at least three matrix shapes. Include a slower or inconclusive result if you found one. Separate observations from your explanation.

## Days 31–40 · Convolution, stencils and histograms

**Chapters 7–9** · When does reusing a nearby value justify an extra copy?

- [ ] **Day 31 · Trace a filter**  
  §7.1 · Book 151–156 · PDF 170–175 · Ex 7 / 1–3  
  Apply an asymmetric three-element filter by hand. State the filter orientation and padding rule. Write a CPU reference and verify your first, middle and last outputs.

- [ ] **Day 32 · Filter an image**  
  §7.2 · Book 156–159 · PDF 175–178 · Ex 7 / 5  
  Implement the book’s 2D filter with zero padding. Test a single bright pixel, a constant image and a 17 × 31 image. Compare edge and interior values separately.

- [ ] **Day 33 · Reuse filter weights**  
  §7.3 · Book 159–163 · PDF 178–182  
  Place one small filter in constant memory. Compare with the same weights in global memory. List the weight indices read by one warp at a single loop iteration.

- [ ] **Day 34 · Load a halo**  
  §7.4 · Book 163–168 · PDF 182–187 · Ex 7 / 7  
  The halo is the extra input border a tile needs. Draw a 16 × 16 output with a radius-one halo. Implement cooperative loading and verify pixels along a tile seam.

- [ ] **Day 35 · Compare halo strategies**  
  §7.5–7.6 · Book 168–170 · PDF 187–189  
  Sketch which neighboring loads the cache might serve in the second design. Time your baseline and tiled kernels for two image sizes. Explain one cost of tiling.

- [ ] **Day 36 · Sweep a 3D grid**  
  §8.1–8.2 · Book 173–179 · PDF 191–197 · Ex 8 / 1a–b  
  Write a seven-point stencil that reads the center and six face neighbors. Keep boundaries fixed and use a separate output grid. Compare one sweep on a 9 × 11 × 13 grid.

- [ ] **Day 37 · Count the useful loads**  
  §8.3 · Book 179–183 · PDF 197–201 · Ex 8 / 1c  
  Draw a 3D input tile and its output interior. Identify the corner values a seven-point stencil never needs. Calculate the storage required for an 8 × 8 × 8 tile.

- [ ] **Day 38 · Reuse a plane**  
  §8.4–8.6 · Book 183–188 · PDF 201–206 · Ex 8 / 1d, 2d–e  
  Trace three adjacent planes as a thread advances in depth. Mark values that can stay in registers. Compare the shared memory required by the two designs in the exercise.

- [ ] **Day 39 · Make increments safe**  
  §9.1–9.2 · Book 191–198 · PDF 208–215 · Ex 9 / 5  
  Trace two threads losing an update to one bin. Build a 256-bin byte histogram using atomicAdd, which makes each increment indivisible. Compare all bins with a CPU count.

- [ ] **Day 40 · Reduce contention**  
  §9.3–9.4 · Book 198–203 · PDF 215–220 · Ex 9 / 1–2  
  Give each block a private shared histogram. Synchronize after initialization and before merging. Test random bytes and a constant byte stream against the global version.

**Checkpoint**  
Show a border test for a filter, a correct 3D stencil sweep and a histogram whose counts sum to the input length. Explain why each needs a different boundary or update rule.

## Days 41–50 · Reduction and numerical accuracy

**Chapters 9–11 + Appendix A** · Why can two correct parallel sums differ?

- [ ] **Day 41 · Change the input distribution**  
  §9.5–9.7 · Book 203–209 · PDF 220–226 · Ex 9 / 6  
  Process multiple bytes per thread. Compare random, sorted and constant data. Predict where combining repeated updates helps. Check all bins after each run.

- [ ] **Day 42 · Draw a reduction tree**  
  §10.1–10.2 · Book 211–217 · PDF 228–234 · Ex 10 / 6  
  A reduction combines many inputs into one result. Draw both eight-value trees from the exercise. Count total additions and sequential rounds. Verify the same final integer.

- [ ] **Day 43 · Reduce within one block**  
  §10.3–10.4 · Book 217–223 · PDF 234–240 · Ex 10 / 1–2  
  Implement an integer sum for one block of 256 threads. Move active threads together as the tree shrinks. Record the active thread indices in the first three rounds.

- [ ] **Day 44 · Keep intermediate sums close**  
  §10.5–10.6 · Book 223–226 · PDF 240–243  
  Load consecutive pairs of segments, then reduce in shared memory. Compare global loads and stores with the first version. Verify the result on all ones and mixed signs.

- [ ] **Day 45 · Combine partial sums**  
  §10.7 · Book 226–228 · PDF 243–245  
  Write one sum per block and launch another reduction until one value remains. Use separate buffers. Test 1, 513 and 1,000,003 ones with zero padding for missing inputs.

- [ ] **Day 46 · Coarsen the sum**  
  §10.8–10.9 · Book 228–232 · PDF 245–249 · Ex 10 / 5  
  Let each thread add several values before the block reduction. Guard every read. Compare factors 1, 2 and 4 on the same odd-length input and check each result.

- [ ] **Day 47 · Generalize to a maximum**  
  §10.8 review · Book 228–233 · PDF 245–250 · Ex 10 / 4  
  Build a floating-point maximum using the same tree. For finite inputs, use negative infinity for missing values. Test all-negative data and a maximum in the final position.

- [ ] **Day 48 · Find a rounding error**  
  §A.1–A.4 · Book 519–528 · PDF 523–532 · Ex A / 1  
  Compare (100000000 + 1) − 100000000 with (100000000 − 100000000) + 1 using explicit float intermediates. Repeat with double. Explain the gap between adjacent values.

- [ ] **Day 49 · Choose an error measure**  
  §A.5–A.7 · Book 528–535 · PDF 532–539  
  Compare sequential, reversed and tree sums against a double reference. Include cancellation. Record absolute error near zero. Skim the solver example and explain pivoting.

- [ ] **Day 50 · Keep every partial sum**  
  §11.1–11.2 · Book 235–244 · PDF 251–260 · Ex 11 / 1  
  A scan returns a running total at each position. Trace the Kogge–Stone algorithm on paper. Derive the exclusive version, which omits the current input. Check both against a loop.

**Checkpoint**  
Demonstrate a sum and a maximum for a non-power-of-two length. Explain the padding value for each. Show a rounding discrepancy and trace every intermediate value in an eight-element scan.

## Days 51–60 · Scan, merge and sorting

**Chapters 11–13** · How can threads find output positions without competing for them?

- [ ] **Day 51 · Build a block scan**  
  §11.2–11.3 · Book 238–246 · PDF 254–262 · Ex 11 / 3  
  Implement inclusive Kogge–Stone scan for one block. Ensure all threads finish reading before overwrites. Check an array of ones and exercise 1’s input at every index.

- [ ] **Day 52 · Compare scan trees**  
  §11.4 · Book 246–251 · PDF 262–267 · Ex 11 / 5–6  
  Trace Brent–Kung on the same eight elements. Compare additions and rounds with Kogge–Stone. Mark the positions filled during the second phase.

- [ ] **Day 53 · Scan several blocks**  
  §11.5–11.6 · Book 251–256 · PDF 267–272 · Ex 11 / 8 start  
  Save each block total, scan the totals with one block, then add the preceding totals back. Limit the test to 17 blocks. Inspect the first and last value of every block.

- [ ] **Day 54 · Handle arbitrary lengths**  
  §11.6–11.8 · Book 253–260 · PDF 269–276 · Ex 11 / 8 finish  
  Reapply your scan recursively to block totals until they fit. Use more blocks than one block can scan. Read the single-pass method and list its ordering assumptions.

- [ ] **Day 55 · Compact an array**  
  §11.2 review · Book 238–244 · PDF 254–260 · Ex 11 / 7  
  Use exclusive sums of 0/1 flags as output offsets. Keep the positive inputs in order. Test all kept, none kept, and a mix that spans a block boundary.

- [ ] **Day 56 · Split a merge**  
  §12.1–12.3 · Book 263–268 · PDF 278–283 · Ex 12 / 1  
  Write a stable CPU merge that takes from A first on ties. At output boundary k, find how many of the first k entries came from each input. Verify their sum is k.

- [ ] **Day 57 · Find boundaries by search**  
  §12.4–12.5 · Book 268–275 · PDF 283–290 · Ex 12 / 2  
  Implement the co-rank search on the CPU. For every k from zero through the merged length, check both counts against your tagged merge. Include empty inputs and equal keys.

- [ ] **Day 58 · Merge on the GPU**  
  §12.5–12.6 · Book 273–282 · PDF 288–297 · Ex 12 / 4  
  Use two co-ranks per thread to merge a short output interval. Test unequal lengths and repeated keys. Sketch how tiling changes where boundary searches read data.

- [ ] **Day 59 · Trace a circular buffer**  
  §12.7–12.9 · Book 282–289 · PDF 297–304  
  Trace two refills with one input consumed faster. Label unused values carried forward and the next write index. Compare repeated loads with reloading a full tile.

- [ ] **Day 60 · Make one radix pass**  
  §13.1–13.3 · Book 293–300 · PDF 305–312  
  Split unsigned keys by their lowest bit. Scan flags, then place the zeros before the ones. Tag equal keys by original index and verify that their order is preserved.

**Checkpoint**  
Use a scan to place flagged items in their original order. Show why equal keys preserve their order through one radix pass, and how a merge assigns disjoint output intervals.

## Days 61–70 · Irregular data on the GPU

**Chapters 13–15** · How much work does each thread actually perform?

- [ ] **Day 61 · Finish a small radix sort**  
  §13.4–13.5 · Book 300–305 · PDF 312–317 · Ex 13 / 1 sketch  
  Repeat yesterday’s pass for all eight bits of unsigned byte keys, swapping buffers. Match a stable CPU sort. Sketch how grouping writes in a block could improve coalescing.

- [ ] **Day 62 · Choose a sorting strategy**  
  §13.6–13.9 · Book 305–310 · PDF 317–322 · Ex 13 / 4 outline  
  Draw the merge rounds for nine singleton runs, including the odd leftover. Compare rounds with byte-key radix sort. State what changes for a custom comparison function.

- [ ] **Day 63 · Multiply stored entries only**  
  §14.1–14.2 · Book 311–317 · PDF 323–329 · Ex 14 / 1 COO  
  Store nonzero entries as row, column, value triples in coordinate format (COO). Use one thread per entry and atomic addition into a zeroed output. Compare with dense multiplication.

- [ ] **Day 64 · Group values by row**  
  §14.3 · Book 317–320 · PDF 329–332 · Ex 14 / 1 CSR  
  Build compressed sparse row (CSR) arrays on the CPU. Assign one GPU thread per row. Check an empty row and a row with one nonzero. Verify the final offset equals the entry count.

- [ ] **Day 65 · Price the padding**  
  §14.4–14.5 · Book 320–325 · PDF 332–337 · Ex 14 / 1 ELL  
  Give every row the same number of slots in ELL format. Count wasted slots for uniform row lengths and one unusually long row. Recalculate if excess entries move to COO.

- [ ] **Day 66 · Measure imbalance**  
  §14.6–14.7 · Book 325–329 · PDF 337–341 · Ex 14 / 1 JDS, 2  
  Order rows by length for jagged diagonals (JDS). Record the inverse permutation. Time COO and CSR on matrices with the same nonzero count but different row-length distributions.

- [ ] **Day 67 · Turn a graph into arrays**  
  §15.1–15.2 · Book 331–338 · PDF 342–349 · Ex 15 / 1a–b  
  Store a directed graph in CSR. Run breadth-first search (BFS) on the CPU from vertex 0. Write the vertices first reached at each distance, called the frontier.

- [ ] **Day 68 · Compare graph traversals**  
  §15.3–15.4 · Book 338–345 · PDF 349–356 · Ex 15 / 1c (i–iii)  
  Trace active vertices pushing to neighbors, unvisited vertices pulling from predecessors, and one thread per edge. Count inspected edges for a chain and a star.

- [ ] **Day 69 · Build a GPU frontier**  
  §15.5 · Book 345–348 · PDF 356–359 · Ex 15 / 1c iv  
  Use one launch per level. Claim each unseen vertex with atomic compare-and-swap. Only the winner reserves a spot in the next frontier. Test a diamond graph with two paths to one vertex.

- [ ] **Day 70 · Check the graph result**  
  §15.6–15.8 · Book 348–353 · PDF 359–364  
  Compare all GPU levels with the CPU for a cycle, an isolated node and a star. Count queue insertions. Sketch what happens if a block’s private queue fills.

**Checkpoint**  
Demonstrate stable sorting, a sparse matrix product with empty rows, and correct shortest-path levels on a graph with an unreachable vertex. Name the worst source of wasted work in each.

## Days 71–80 · Neural networks and case studies

**Chapters 16–18** · How can you change a computation while keeping its meaning?

- [ ] **Day 71 · Recover the matrix shapes**  
  §16.1 · Book 355–366 · PDF 366–377  
  Skim familiar neural-network material. Write the shapes for 32 samples, 128 features and 64 outputs. Express the dense layer as a matrix product and verify one output by hand.

- [ ] **Day 72 · Trace a convolutional network**  
  §16.2 · Book 366–376 · PDF 377–387 · Ex 16 / 1  
  Sketch the output of two 3 × 3 filters on one 6 × 6 input, stride one, no padding. Implement the chapter’s pooling rule on the CPU. Verify one output window manually.

- [ ] **Day 73 · Build the direct layer**  
  §16.3 · Book 376–379 · PDF 387–390 · Ex 16 / 2  
  Use a GPU thread per output element. Sum over input channels and filter positions. Compare with a CPU loop for two images, three input channels and four filters. Keep stride one.

- [ ] **Day 74 · Turn patches into columns**  
  §16.4 · Book 379–385 · PDF 390–396  
  For a single image, write one column per output position on the CPU. Check the first and last columns. Multiply by flattened filters with your Day 13 kernel and compare with Day 73.

- [ ] **Day 75 · Measure the extra storage**  
  §16.4–16.5 · Book 382–387 · PDF 393–398 · Ex 16 / 4  
  Move patch extraction to the GPU. Measure extraction and matrix multiplication separately. Compute temporary bytes. Read how the cuDNN neural-network library describes a tensor.

- [ ] **Day 76 · Defend an implementation**  
  §16.6 review · Book 387–388 · PDF 398–399  
  Compare the complete direct and patch-based paths for 1 × 1 and 3 × 3 filters. Keep precision and layouts fixed. Verify outputs, then report when the extra copy matters.

- [ ] **Day 77 · Restructure the imaging loop**  
  §17.1–17.3 · Book 391–401 · PDF 401–411 · Ex 17 / 1–2  
  Skim the magnetic resonance imaging background. Trace two samples and three output points. Split the loop, then exchange loop order so each thread owns one output.

- [ ] **Day 78 · Follow a changing bottleneck**  
  §17.3–17.4 · Book 401–413 · PDF 411–423 · Ex 17 / 3  
  Track one output accumulator through the optimized versions. Label private and shared reads. Use the chapter’s before-and-after fractions to explain which stage deserves attention next.

- [ ] **Day 79 · Compare scatter and gather**  
  §18.1–18.4 · Book 415–425 · PDF 425–435 · Ex 18 / 3  
  Draw three charges and four grid points. Compare one thread per charge with one per grid point. Count output writers and identify which map needs protection from simultaneous updates.

- [ ] **Day 80 · Quantify an approximation**  
  §18.5–18.6 · Book 425–431 · PDF 435–441 · Ex 18 / 4  
  For a small synthetic grid with no point on a charge, compute full and distance-limited sums on the CPU. Count omitted interactions and report the largest absolute difference.

**Checkpoint**  
Compare two convolution implementations on identical inputs. Explain the cost of creating a patch matrix. In each scientific case study, point to the loop or data layout that changes.

## Days 81–90 · Streams, clusters and nested launches

**Chapters 19–23** · What can run at the same time, and what has to wait?

- [ ] **Day 81 · Choose an algorithm**  
  §19.1–19.2 · Book 433–440 · PDF 442–449  
  Revisit the Day 76 measurements. Write a rule for choosing direct or patch-based convolution under a memory limit. Give one shape on which you would retest the rule.

- [ ] **Day 82 · Choose a decomposition**  
  §19.3–19.5 · Book 440–446 · PDF 449–455  
  Redesign a histogram by assigning work to output bins instead of input bytes. Estimate extra reads and avoided atomic operations. Explain which design you would test first.

- [ ] **Day 83 · Partition a grid**  
  §20.1–20.3 · Book 449–455 · PDF 456–462 · Ex 20 / 1  
  Draw a stencil grid divided among three processes. Label the boundary data exchanged with neighbors. Explain how a rank identifies a process in the Message Passing Interface (MPI).

- [ ] **Day 84 · Match each message**  
  §20.4 · Book 455–462 · PDF 462–469 · Ex 20 / 2–3  
  Trace one exchange between two ranks on paper. Pair each send with a receive by source, destination and tag. Show how a circular wait could arise and how to avoid it.

- [ ] **Day 85 · Schedule two streams**  
  §20.5 · Book 462–466 · PDF 469–473  
  A CUDA stream is an ordered queue of operations. Divide vector addition into two independent chunks. Draw copies and kernels in two queues. Allocate separate page-locked host buffers.

- [ ] **Day 86 · Test for overlap**  
  §20.5–20.8 · Book 466–472 · PDF 473–479 · Ex 20 / 4 outline  
  Run the two chunks using asynchronous copies and separate streams. Wait for both before checking. Compare total time with one stream. Only claim overlap if a timeline confirms it.

- [ ] **Day 87 · Trace a nested launch**  
  §21.1–21.3 · Book 475–484 · PDF 481–490 · Ex 21 / 1  
  Draw the Bézier curve example’s parent and child work. Count which threads launch new grids. Sketch how you could list the same work for a later host-launched kernel.

- [ ] **Day 88 · Bound recursion**  
  §21.4–21.6 · Book 484–493 · PDF 490–499 · Ex 21 / 2–3, 5  
  Split a square into four children at each level. Trace a small quadtree to the stopping rule. Count child launches separately from leaf nodes. Discuss when overhead could dominate.

- [ ] **Day 89 · Read the hardware history**  
  §22.1–22.5 · Book 499–513 · PDF 504–518  
  Skim the chapter as a historical account. Choose one change in memory management and one in execution control. For each, write a test that could reveal its effect on your device.

- [ ] **Day 90 · Rebuild without the book**  
  §23.1–23.2 · Book 515–518 · PDF 519–522  
  Write the core of a block maximum and a block sum from memory. Test both on 257 mixed-sign values. Explain how a tree scan could replace Day 1’s running-sum loop.

**Checkpoint**  
Draw a schedule for two batches. Label every data dependency and the time you actually measured. Identify which aspect of the design would change on another GPU.

## Days 91–100 · Capstone · Stable softmax

**Independent project · PMPP review** · Can you make a neural-network operation faster while keeping its output accurate?

- [ ] **Day 91 · Define the operation**  
  §A.5 review · Book 528–530 · PDF 532–534  
  For each nonempty row x, set m = max(x) and p[i] = exp(x[i] − m) / sum_j exp(x[j] − m). Implement it in double on the CPU. Explain why the shift leaves p unchanged.

- [ ] **Day 92 · Write a simple GPU baseline**  
  §10.7–10.8 review · Book 226–231 · PDF 243–248  
  Give one GPU thread a whole row. Loop over columns for the maximum, denominator and output. Use float inputs and outputs. Compare against the CPU on 32 rows of width 33.

- [ ] **Day 93 · Test numerical stability**  
  §A.4–A.5 review · Book 527–530 · PDF 531–534  
  Try equal values, all negatives, one large winner and [1000, 1001, 1002]. Require finite, nonnegative outputs. Measure the largest entry error and deviation of each row sum from one.

- [ ] **Day 94 · Parallelize the maximum**  
  §10.5–10.6 review · Book 223–226 · PDF 240–243  
  Use one block per row. Each thread visits columns separated by the block size. Combine local maxima in shared memory. Test widths 1, 31, 257 and 4,097 before moving on.

- [ ] **Day 95 · Parallelize the denominator**  
  §10.8 review · Book 228–231 · PDF 245–248  
  Broadcast the maximum within the block. Sum shifted exponentials with the same tree. Synchronize before reusing shared storage. Check denominators against the double reference.

- [ ] **Day 96 · Complete the block kernel**  
  §5.5 review · Book 112–115 · PDF 135–138  
  Normalize each column in the same kernel. Make every thread reach every barrier even on short rows. Rerun Day 93 and compare outputs after adding 10 to each small integer input.

- [ ] **Day 97 · Predict before measuring**  
  §6.1 review · Book 124–130 · PDF 146–152  
  List the first 32 addresses accessed by both designs. Compare recomputing exponentials with storing them temporarily. Implement one alternative and count extra reads, writes or operations.

- [ ] **Day 98 · Run a benchmark sweep**  
  §6.3–6.5 review · Book 138–146 · PDF 160–168  
  Use 1,024 rows with widths 32, 257, 1,024 and 4,097. Test legal block sizes 64, 128 and 256. Report median time, spread and maximum error for each design.

- [ ] **Day 99 · Explain the result**  
  §19.2 review · Book 436–440 · PDF 445–449  
  Find a shape where the gap changes. Vary only row count or width to test your explanation. If available, add a library baseline such as PyTorch softmax on the same GPU and data type.

- [ ] **Day 100 · Make the result reproducible**  
  §19.4–19.5 review · Book 444–446 · PDF 453–455  
  Rebuild from a clean folder. Save the compile command, seeds, GPU, error bounds and raw timings. Write one page on which kernel you would use, where it fails and what to try next.

**Checkpoint**  
Deliver a runnable comparison of two GPU designs, a double-precision reference, tests and timing results. A defensible explanation of a slowdown counts as a successful result.

## Lab guide

### Build one reusable test program

Keep a small CPU version that you trust. Generate deterministic inputs, call both versions and print the first mismatch. Try one tiny case, one exact block and one awkward size. Check CUDA return codes, launch errors and the synchronization result.

### Compare numbers thoughtfully

Check integer counts exactly. For floats, start with |GPU − reference| ≤ 1e−6 + 1e−5 × |reference| and reject unexpected nonfinite values. Revisit tolerances for long sums using a double reference. For softmax, also track the largest absolute row-sum error.

### Measure the work you mean to measure

Warm up five times. Record CUDA events around the work in the same stream, wait for the ending event, then read elapsed time. For multiple streams, use a host timer that waits for all work to finish. Collect 20 trials. Report the median and middle 50% range.

### Keep comparisons fair

Use identical inputs, precision and timing boundaries. Report whole-operation time separately from kernel time, including copies and preprocessing where relevant. Speedup = baseline time / new time. A result below 1 means the new version was slower.

### Keep a short research log

Save one line per case with the day, GPU, compiler flags, input shape, kernel, launch dimensions, error and time. Add one sentence about your prediction and another about the evidence. Keep a slow baseline so you can retest it later.

### Day 1 self-check

Use the three RGB inputs (255, 0, 0), (0, 255, 0) and (0, 0, 255). The gray values are 76, 150 and 28. The running sums are 76, 226 and 254. Each gray value uses one pixel. The last iteration of the running-sum loop needs the preceding total, 226.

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
