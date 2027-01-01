#pragma once

#include "../JuceHeader.h"
#include "../Models/Project.h"

#include <array>
#include <functional>
#include <memory>

/** Twelve note keys, as on a keyboard from the root up: the lit ones are the scale. The root stays. Each press counts at once. */
class CustomScalePanel : public juce::Component
{
public:
    CustomScalePanel(int root, unsigned notes, unsigned used);
    ~CustomScalePanel() override;

    std::function<void(unsigned notes)> onChange;
    unsigned getNotes() const { return notes; }

    /** The notes sung or played in this project, as it is now, over the root (each at least a twentieth of the time). */
    static unsigned notesUsed(const Project& project, int root);

    void paint(juce::Graphics& g) override;
    void resized() override;

private:
    void set(unsigned next);

    unsigned notes;
    std::array<std::unique_ptr<juce::TextButton>, 12> keys;
    juce::TextButton fromNotes;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(CustomScalePanel)
};
