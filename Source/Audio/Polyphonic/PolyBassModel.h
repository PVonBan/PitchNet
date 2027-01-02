// Made by tools/polyphonic/research/bass_lines.py: do not edit.
#pragma once

namespace polyphonic
{
namespace bassModel
{
// What a bass player plays under a chord, log chances against any note at all: on the beat the chord starts, and on its other beats.
// Roles root, third, fifth, seventh, extension, outside.
constexpr float kFirst[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
constexpr float kLater[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
constexpr double kBeat = 1.0;   // what it counts against the take's own notes, beat by beat ...
constexpr double kWhole = 1.0;  // ... and for a whole chord,
constexpr double kMost = 2.0;   // whose other beats count as this many at most
} // namespace bassModel
} // namespace polyphonic
