#include "CustomScalePanel.h"

#include "../Utils/Localization.h"
#include "Components/AppFont.h"
#include "Components/DarkLookAndFeel.h"

#include <cmath>

namespace
{
constexpr const char* kNames[] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
constexpr int kKeyWidth = 38, kKeyHeight = 28, kGap = 4, kPad = 10, kTitle = 24;
} // namespace

CustomScalePanel::CustomScalePanel(int root, unsigned start, unsigned used) : notes(start | 1u)
{
    for (int i = 0; i < 12; ++i)
    {
        auto& key = keys[static_cast<size_t>(i)];
        key = std::make_unique<juce::TextButton>(kNames[(root + i) % 12]);
        key->setLookAndFeel(&DarkLookAndFeel::getInstance());
        key->setColour(juce::TextButton::buttonColourId, juce::Colour(0xFF30302Eu));
        key->setColour(juce::TextButton::buttonOnColourId, juce::Colour(0xFF6B57E0u));
        key->setColour(juce::TextButton::textColourOffId, juce::Colour(0xFFB8B8B8u));
        key->setColour(juce::TextButton::textColourOnId, juce::Colours::white);
        key->setToggleState(((notes >> i) & 1u) != 0, juce::dontSendNotification);
        key->setEnabled(i != 0);
        key->onClick = [this, i] { set(notes ^ (1u << i)); };
        addAndMakeVisible(*key);
    }
    fromNotes.setLookAndFeel(&DarkLookAndFeel::getInstance());
    fromNotes.setButtonText(TR("scale.custom_from_notes"));
    fromNotes.setColour(juce::TextButton::buttonColourId, juce::Colour(0xFF4A4A4Au));
    fromNotes.setEnabled((used & ~1u) != 0);
    fromNotes.onClick = [this, used] { set(used | 1u); };
    addAndMakeVisible(fromNotes);
    setSize(2 * kPad + 6 * kKeyWidth + 5 * kGap, 2 * kPad + kTitle + 3 * kKeyHeight + 2 * kGap + 4);
}

CustomScalePanel::~CustomScalePanel()
{
    for (auto& key : keys)
        key->setLookAndFeel(nullptr);
    fromNotes.setLookAndFeel(nullptr);
}

unsigned CustomScalePanel::notesUsed(const Project& project, int root)
{
    std::array<double, 12> time{};
    double total = 0.0;
    const auto add = [&](float midi, double length) {
        time[static_cast<size_t>(((static_cast<int>(std::lround(midi)) - root) % 12 + 12) % 12)] += length;
        total += length;
    };
    if (const auto take = project.getPolyphonicTake(); take != nullptr && take->analysis != nullptr)
    {
        const auto& edits = project.getPolyphonicEdits();
        const auto& all = take->analysis->notes;
        for (size_t i = 0; i < all.size(); ++i)
        {
            const auto edit = edits.find(static_cast<int>(i));
            if (all[i].active && !(edit != edits.end() && edit->second.mute))
                add(all[i].medianMidi() + (edit != edits.end() ? edit->second.semitones : 0.0f), all[i].numFrames());
        }
    }
    else
        for (const auto& note : project.getNotes())
            if (!note.isRest())
                add(note.getAdjustedMidiNote(), note.getDurationFrames());
    unsigned used = 0;
    for (size_t i = 0; i < time.size(); ++i)
        if (total > 0.0 && time[i] >= 0.05 * total)
            used |= 1u << i;
    return used;
}

void CustomScalePanel::set(unsigned next)
{
    next = (next & 0xFFFu) | 1u;
    for (int i = 0; i < 12; ++i)
        keys[static_cast<size_t>(i)]->setToggleState(((next >> i) & 1u) != 0, juce::dontSendNotification);
    if (next == notes)
        return;
    notes = next;
    if (onChange)
        onChange(notes);
}

void CustomScalePanel::paint(juce::Graphics& g)
{
    g.setColour(juce::Colour(0xFFE6E6E6u));
    g.setFont(AppFont::getFont(14.0f));
    g.drawText(TR("scale.custom_title"), getLocalBounds().reduced(kPad).removeFromTop(kTitle - 6), juce::Justification::centredLeft);
}

void CustomScalePanel::resized()
{
    for (int i = 0; i < 12; ++i)
        keys[static_cast<size_t>(i)]->setBounds(kPad + (i % 6) * (kKeyWidth + kGap), kPad + kTitle + (i / 6) * (kKeyHeight + kGap), kKeyWidth, kKeyHeight);
    fromNotes.setBounds(kPad, kPad + kTitle + 2 * (kKeyHeight + kGap) + 4, getWidth() - 2 * kPad, kKeyHeight);
}
