#pragma once

#include "../../JuceHeader.h"
#include "../../Models/Project.h"
#include "CoordinateMapper.h"
#include <set>

/**
 * Draws the left-gutter piano keys panel with scale-aware neutral shading,
 * the keys of the selected notes lit.
 * Stateless beyond the CoordinateMapper pointer; the component owns the
 * scale-mode state and resolves preview vs selected before passing it in.
 */
class PianoKeysRenderer
{
public:
  PianoKeysRenderer() = default;

  void setCoordinateMapper(CoordinateMapper *mapper) { coordMapper = mapper; }

  void draw(juce::Graphics &g,
            int componentHeight,
            int scrollBarSize,
            ScaleMode activeScaleMode,
            int activeScaleRootNote,
            float pitchAxisOffsetSemitones,
            const std::set<int> &selectedKeys = {});

private:
  CoordinateMapper *coordMapper = nullptr;

  JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(PianoKeysRenderer)
};
