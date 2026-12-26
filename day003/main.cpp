#include <cstdio>
#include <vector>
#include <random>

void vecAddCPU(const float* A, const float* B, float* C, int n) {

    for (int i = 0; i < n; i++) {

        C[i] = A[i] + B[i];
    }

}

bool check(const float* expected, const float* actual, int n) {

    for (int i = 0; i < n; i ++) {

        if  (expected[i] != actual[i])  {

            std::printf("Mismatch at index %d: expected %f, actual %f\n",
            i, expected[i], actual[i]);

            return false; 
        }
    }

    return true;
}

int main() {

    {

        int n = 4;
        std::vector<float> A{1.0, 2.0, 3.0, 4.0};
        std::vector<float> B{1.0, 2.0, 3.0, 4.0};
        std::vector<float> C(n);

        vecAddCPU(A.data(), B.data(), C.data(), n);

        for (int i = 0; i < n; i++) {

            printf("C[%d] = %f\n", i, C[i]);
        }


        std::vector<float> expected{2.0, 4.0, 6.0, 8.0};

        if (check(expected.data(), C.data(), n)) {

            std::printf("Check passed.\n");
        } else {
            std::printf("Check failed.\n");
        }

        C[2] += 1;

        if (check(expected.data(), C.data(), n)) {

            std::printf("Check passed.\n");
        } else {
            std::printf("Check failed.\n");
        }

    }

    {
        // Random numbers
        int n = 1003;


        std::mt19937 rng(42);

        std::uniform_int_distribution<int> pick(-10, 10);

        std::vector<float> A(n);
        std::vector<float> B(n);


        for (int i = 0; i < n; i ++) {

            A[i] = pick(rng);
            B[i] = pick(rng);

        }

        std::vector<float> expected(n);

        vecAddCPU(A.data(), B.data(), expected.data(), n);

        std::vector<float> actual = expected;

        // Introduce an error
        actual[17] += 1;

        // Run the checker

        if (check(expected.data(), actual.data(), n)) {
            printf("Check passed.\n");
        } else {
            printf("Check failed.\n");
        }

        // Restore and check again
        actual[17] -= 1;

        if (check(expected.data(), actual.data(), n)) {
            printf("Check passed.\n");
        } else {
            printf("Check failed.\n");
        }
    }

    return 0;
}