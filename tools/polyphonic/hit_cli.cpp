// hit_cli in.f32: the hits findHits() hears in raw 32-bit floats, mono, 44.1 kHz: "sample strength" a line (research/evaluate_hits.py).
#include "../../Source/Audio/Polyphonic/PolyEngine.h"
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>

int main(int argc, char** argv)
{
    if (argc < 2) return 2;
    std::ifstream f(argv[1], std::ios::binary | std::ios::ate);
    std::vector<float> x(static_cast<size_t>(f.tellg()) / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(4 * x.size()));
    for (const auto& h : polyphonic::findHits(x.data(), static_cast<int>(x.size()), 44100.0))
        std::printf("%d %g\n", h.sample, static_cast<double>(h.strength));
}
