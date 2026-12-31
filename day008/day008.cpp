#include <cstdio>
#include <vector>

int main() {

    const int width = 37;
    const int height = 19;

    const int blockWidth = 16;
    const int blockHeight = 16;

    // Calculate grid dimensions
    int gridWidth = (width - 1) / blockWidth + 1;
    int gridHeight = (height - 1) / blockHeight + 1;

    // Initialize counters
    std::vector<int> writes(width * height, 0);
    int skipped = 0;

    // Simulate CUDA threads

    for (int by = 0; by < gridHeight; by++) {
        for (int bx = 0; bx < gridWidth; bx++) {
            for (int ty = 0; ty < blockHeight; ty++) {
                for (int tx = 0; tx < blockWidth; tx++) {

                    int col = bx * blockWidth + tx;
                    int row = by * blockHeight + ty;

                    // Check boundaries
                    if ( col >= width || row >= height) {
                        skipped += 1;
                    } else {
                        int i = row * width + col;
                        writes[i] += 1;
                    }
                }
            }
        }
    }



    int totalThreads = gridWidth * gridHeight * blockWidth * blockHeight;
    int validThreads = totalThreads - skipped;
    int errors = 0;

    for (int i = 0; i < width * height; i++) {

        if ( writes[i] != 1) {
            std::printf("Index %d was written %d times\n",
                        i, writes[i]);
            errors++;
        }
    }

    std::printf("Total threads: %d\n", totalThreads);
    std::printf("Skipped threads: %d\n", skipped);
    std::printf("Valid threads: %d\n", validThreads);
    std::printf("Incorrectly written pixels: %d\n", errors);

    return 0;

}