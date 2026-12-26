// GPU Computing
// Day 1

#include <stdio.h>

int gray(int r, int g, int b) {

    return (30 * r + 59 * g + 11 * b) / 100 ;

}

void gray(int* rgb, int* grayValues, int n) {
    
    // n is the size of grayValues

    for (int i = 0; i < n; i++) {
        
        int idx = i * 3;
        int grayValue = gray(rgb[idx], rgb[idx + 1], rgb[idx + 2]);

        grayValues[i] = grayValue;
    }
}

void runningSum(int* grayValues, int* running, int n) {
    running[0] = grayValues[0];
    for (int i = 1; i < n; i++) {
        running[i] = grayValues[i] + running[i - 1];
    }
}

int main() {

    int rgb[9] = {255, 0, 0, 0, 255, 0, 0, 0, 255};
    int grayValues[3];
    int running[3];


    gray(rgb, grayValues, 3);

    runningSum(grayValues, running, 3);

    for (int i = 0; i < 3; i++) {
        printf("grayValues[%d] = %d\n", i, grayValues[i]);
        printf("running[%d] = %d\n", i, running[i]);
    }

    return 0;
}