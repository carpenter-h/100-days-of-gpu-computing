#include <cstdio>

int main() {

    int writes[10] = {};
    int skipped = 0;

    int numBlocks = 3;
    int threadsPerBlock = 4;
    int n = 10;

    // Outer loop over blocks
    for (int i = 0; i < numBlocks; i++) {
        // Inner loop over threads
        for (int j = 0; j < threadsPerBlock; j++) {

            int idx = i * threadsPerBlock + j;

            if (idx < n) {
                writes[idx] += 1;
            } else {
                skipped += 1;
            }
        }
    }

    // Print all elements of writes
    for (int i = 0; i < n; i++) {
        printf("writes[%d] = %d\n", i, writes[i]);
    }

    // Print skipped
    printf("skipped = %d\n", skipped);

    return 0;
}