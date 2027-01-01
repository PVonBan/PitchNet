#include "../Source/Utils/PitchToolOperations.h"
#include "../Source/Utils/Constants.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <numeric>

// Standalone: c++ -std=c++17 tests/PitchDriftTests.cpp Source/Utils/PitchToolOperations.cpp -o /tmp/pitch-drift-tests
int main() {
    using namespace PitchToolOperations;
    assert(scalePitchDrift({}, 0).empty());
    assert(scalePitchDrift({0.7f}, 0) == std::vector<float>{0.7f});
    // A constant offset from the note is slow drift: 0% puts it on the note.
    const std::vector<float> constant(100, 0.5f);
    for (float x : scalePitchDrift(constant, 0)) assert(std::abs(x) < 1e-5f);
    for (float x : scalePitchDrift(constant, 0.5f)) assert(std::abs(x - 0.25f) < 1e-5f);
    std::vector<float> curve(344), wobble(curve.size());
    for (size_t i = 0; i < curve.size(); ++i) {
        const double t = double(i) * HOP_SIZE / SAMPLE_RATE;
        wobble[i] = 0.2f * std::sin(2 * 3.141592653589793 * 6 * t);
        curve[i] = 0.3f + 0.4f * (t - 2) + wobble[i];
    }
    assert(scalePitchDrift(curve, 1) == curve);
    const auto flat = scalePitchDrift(curve, 0);
    const auto inverted = scalePitchDrift(curve, -1);
    const auto amplified = scalePitchDrift(curve, 2);
    // The flattened curve centers on the note (zero delta), not on its mean.
    assert(std::abs(computeMean(flat)) < 0.01f);
    double residual = 0;
    const float center = 0.0f;
    for (size_t i = 30; i < curve.size() - 30; ++i) {
        residual += std::pow(flat[i] - center - wobble[i], 2);
        assert(std::abs(inverted[i] - (2 * flat[i] - curve[i])) < 1e-6f);
        assert(std::abs(amplified[i] - (2 * curve[i] - flat[i])) < 1e-6f);
    }
    // Remove the ramp while retaining the 6 Hz vibrato (under 2 cents RMS error).
    assert(std::sqrt(residual / (curve.size() - 60)) < 0.02);
    // A note sung with a scoop up to it and a fall off it keeps both, and only
    // its middle is held: without them a voice sounds like a machine.
    std::vector<float> sungNote(60, 0.2f);
    for (int i = 0; i < 12; ++i) {
        sungNote[static_cast<size_t>(i)] -= 0.8f * (1.0f - i / 12.0f);
        sungNote[sungNote.size() - 1 - static_cast<size_t>(i)] -= 0.5f * (1.0f - i / 12.0f);
    }
    const auto held = scalePitchDrift(sungNote, 0);
    assert(held.front() < -0.65f && held.back() < -0.35f);
    for (size_t i = 24; i < 36; ++i) assert(std::abs(held[i]) < 0.04f);
    // ... in full, however long the slide is (0.1 to 0.3 s), in its own shape,
    // with the note's middle as well in tune.
    for (int length : {9, 17, 26}) {
        std::vector<float> scooped(120, 0.3f);
        for (int i = 0; i < length; ++i) {
            scooped[static_cast<size_t>(i)] -= 1.2f * (1.0f - float(i) / length);
            scooped[scooped.size() - 1 - static_cast<size_t>(i)] -= 0.9f * (1.0f - float(i) / length);
        }
        const auto kept = scalePitchDrift(scooped, 0);
        for (size_t i = 0; i < kept.size(); ++i) assert(std::abs(kept[i] - (scooped[i] - 0.3f)) < 0.05f);
    }
    const auto composed = applyAllTransformations(curve, 0, 0, 1, 0, 0, {}, 0);
    assert(composed == flat);
    const auto zeroVibrato = applyAllTransformations(curve, 0, 0, 0, 0, 0, {}, 0);
    for (float x : zeroVibrato) assert(x == 0);
    // Live macro previews cache a drift response. Verify that combining it
    // remains accurate with tilt, vibrato, and both boundary fades enabled.
    AdjacentNoteContext context{true, true, -0.2f, 0.6f};
    const auto zero = applyAllTransformations(curve, 0.3f, -0.4f, 0.8f, 20, 25, context, 0);
    const auto one = applyAllTransformations(curve, 0.3f, -0.4f, 0.8f, 20, 25, context, 1);
    for (float drift : {0.0f, 0.25f, 0.7f, 1.0f}) {
        const auto exact = applyAllTransformations(curve, 0.3f, -0.4f, 0.8f, 20, 25, context, drift);
        for (size_t i = 0; i < curve.size(); ++i)
            if (std::abs(exact[i] - (zero[i] + drift * (one[i] - zero[i]))) > 1e-5f)
                return 1;
    }
    std::cout << "Pitch drift tests passed\n";
}
