// hit_cli in.f32 [--any | --features]: the hits findHits() hears in raw 32-bit floats, mono, 44.1 kHz: "sample strength" a line (research/evaluate_hits.py).
// --any: not as drums; --features: every candidate, with what is weighed about it (research/learn_hits.py).
#include "../../Source/Audio/Polyphonic/PolyInternal.h"
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
    if (argc < 2) return 2;
    std::ifstream f(argv[1], std::ios::binary | std::ios::ate);
    std::vector<float> x(static_cast<size_t>(f.tellg()) / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(4 * x.size()));
    const std::string how = argc > 2 ? argv[2] : "";
    std::vector<polyphonic::detail::HitFeatures> features;
    const auto hits = polyphonic::detail::hitsWith(x.data(), static_cast<int>(x.size()), 44100.0, nullptr, how != "--any", how == "--features" ? &features : nullptr);
    for (size_t i = 0; i < hits.size(); ++i)
    {
        std::printf("%d %g", hits[i].sample, static_cast<double>(hits[i].strength));
        if (!features.empty())
            for (double v : features[i])
                std::printf(" %.9g", v);
        std::printf("\n");
    }
}
