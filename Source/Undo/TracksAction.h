#pragma once

#include "UndoableAction.h"

#include <functional>
#include <memory>
#include <utility>
#include <vector>

/** One undo step over several tracks' clips. A clip that is gone by then is left out. */
class TracksAction final : public UndoableAction
{
public:
    struct Part
    {
        std::function<bool()> isValid;
        std::function<void(bool redo)> apply;
    };
    TracksAction(std::vector<Part> parts, juce::String name) : parts(std::move(parts)), name(std::move(name)) {}

    void undo() override { apply(false); }
    void redo() override { apply(true); }
    juce::String getName() const override { return name; }
    bool ownsProjectContext() const override { return true; }
    bool requiresAudioResynthesis() const override { return false; }

private:
    void apply(bool redo)
    {
        for (auto& part : parts)
            if (!part.isValid || part.isValid())
                part.apply(redo);
    }
    std::vector<Part> parts;
    juce::String name;
};
