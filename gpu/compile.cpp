// NVRTC is a build dependency only. Embed the small sm_61 cubin in the CLI.
#include <nvrtc.h>
#include "shapes.hpp"
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>

static void check(nvrtcResult status) {
    if (status != NVRTC_SUCCESS) throw std::runtime_error(nvrtcGetErrorString(status));
}
static void compile(const std::string &code, Shape shape) {
    nvrtcProgram program;
    check(nvrtcCreateProgram(&program, code.c_str(), "kernels.cu", 0, nullptr, nullptr));
    auto hidden = "-DHIDDEN=" + std::to_string(shape.hidden);
    auto ff = "-DFF=" + std::to_string(shape.ff);
    auto heads = "-DHEADS=" + std::to_string(shape.heads);
    const char *flags[] = {"--gpu-architecture=sm_61", hidden.c_str(), ff.c_str(), heads.c_str(),
                           shape.untied ? "-DQ5=1" : "-DQ5=0"};
    auto status = nvrtcCompileProgram(program, 5, flags);
    size_t size;
    check(nvrtcGetProgramLogSize(program, &size));
    std::vector<char> log(size);
    check(nvrtcGetProgramLog(program, log.data()));
    std::cerr << log.data();
    check(status);
    check(nvrtcGetCUBINSize(program, &size));
    std::vector<char> binary(size);
    check(nvrtcGetCUBIN(program, binary.data()));
    check(nvrtcDestroyProgram(&program));
    std::ofstream out("out/k" + std::to_string(shape.hidden) + ".cubin", std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write(binary.data(), binary.size());
    out.close();
}
int main() try {
    std::ifstream file("gpu/kernels.cu");
    std::string code{std::istreambuf_iterator<char>(file), {}};
    if (code.empty()) throw std::runtime_error("Missing GPU kernels");
    std::ifstream blocks("gpu/blocks.cuh");
    if (!blocks) throw std::runtime_error("Missing 8B projections");
    code += "\n";
    code.append(std::istreambuf_iterator<char>(blocks), {});
    for (auto shape : models) compile(code, shape);
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
