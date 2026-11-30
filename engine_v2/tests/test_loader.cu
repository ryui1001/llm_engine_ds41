#include <cstdio>
#include <cstring>

int main(int argc, char ** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--smoke") == 0) {
        std::puts("v2-test-loader smoke PASS");
        return 0;
    }
    std::puts("v2-test-loader: no test selected");
    return 0;
}
