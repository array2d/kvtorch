// Generate portable PTX at build time, even on hosts without an nvcc-compatible GCC.
#include <nvrtc.h>
#include <iostream>
#include <iterator>
#include <string>
int main() {
    std::string src{std::istreambuf_iterator<char>(std::cin), {}};
    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, src.c_str(), "pixel.h", 0, nullptr, nullptr)) return 1;
    size_t size;
    if (nvrtcCompileProgram(prog, 0, nullptr)) {
        nvrtcGetProgramLogSize(prog, &size);
        std::string log(size, 0);
        nvrtcGetProgramLog(prog, log.data());
        std::cerr << log;
        return 1;
    }
    if (nvrtcGetPTXSize(prog, &size)) return 1;
    std::string code(size, 0);
    if (nvrtcGetPTX(prog, code.data())) return 1;
    std::cout << "static const char ptx[] = R\"PTX(" << code.c_str() << ")PTX\";\n";
    nvrtcDestroyProgram(&prog);
}
