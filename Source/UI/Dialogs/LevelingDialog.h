#pragma once

#include "../../JuceHeader.h"
#include <functional>

namespace LevelingDialog {

// The leveling macro: how far quiet notes come up to the notes' average level
// and loud ones down to it (0..100 %). Callbacks as QuantizeTimeDialog's.
// The same two amounts serve the match to a lead, with other names and a start.
struct Sliders {
  juce::String first, second; // empty: the leveling macro's
  float firstValue = 0.0f, secondValue = 0.0f;
};
void showPopup(juce::Component *parent, juce::Rectangle<int> anchorBounds,
               std::function<void(float quietUp, float loudDown)> onPreview,
               std::function<void(bool accepted, float quietUp, float loudDown)> onComplete,
               const Sliders &sliders = {});

void dismissPopup();

} // namespace LevelingDialog
