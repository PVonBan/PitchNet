// The track list: a click on a track asks for it, however long the button is held. A pinned track's notes stand out, and
// the pitch list shows where the selected notes are.
#include "../Source/UI/IMainView.h"
#include "../Source/UI/TrackListPanel.h"
#include "../Source/UI/PianoRollComponent.h"
#include "TestAssert.h"
#include <iostream>

static juce::MouseEvent event(juce::Component& panel, juce::Point<float> at, juce::Point<float> down, bool longPressOrDrag)
{
    const auto now = juce::Time::getCurrentTime();
    return {juce::Desktop::getInstance().getMainMouseSource(), at,
            juce::ModifierKeys(juce::ModifierKeys::leftButtonModifier), 1.0f, 0, 0, 0, 0,
            &panel, &panel, now, down, now, 1, longPressOrDrag};
}

int main()
{
    juce::ScopedJuceInitialiser_GUI gui;
    TrackListPanel panel;
    panel.setSize(160, 200);
    panel.setTracks({{"a", "Lead", juce::Colours::black, true, false}, {"b", "Double", juce::Colours::red, true, false}}, "a");
    juce::String asked;
    panel.onTrackSelected = [&](const juce::String& key) { asked = key; };
    const juce::Point<float> first{30, 20}, second{30, 70};
    const auto press = [&](juce::Point<float> down, juce::Point<float> up, bool held) {
        asked.clear();
        panel.mouseDown(event(panel, down, down, false));
        panel.mouseUp(event(panel, up, down, held));
        return asked;
    };
    CHECK(press(second, second, false) == "b");
    CHECK(press(second, second + juce::Point<float>(3, 2), true) == "b"); // held, and the mouse slipped
    CHECK(press(first, first, false).isEmpty());                          // already shown
    CHECK(press(first, second, true).isEmpty());                          // let go on another track

    // black from the host is no colour: a name has to be read on the dark list, and a pinned track's notes seen
    CHECK(resolveTrackColour({"a", "", juce::Colours::black, true, false}, true).getPerceivedBrightness() > 0.5f);
    CHECK(resolveTrackColour({"a", "", juce::Colours::red, true, false}, true) == juce::Colours::red);
    for (int place = 0; place < 4; ++place)
        CHECK(pinnedNotesColour(juce::Colour(kDefaultTrackColour), place).getSaturation() > 0.5f);
    CHECK(pinnedNotesColour(juce::Colour(0xFF400040u), 0).getBrightness() >= 0.89f);

    // On the canvas: the pinned track's notes, over the grid, in their own colour.
    Project active, other;
    for (auto* project : {&active, &other})
    {
        project->getAudioData().sampleRate = SAMPLE_RATE;
        project->getAudioData().f0.assign(200, 440.0f);
        project->getAudioData().basePitch.assign(200, 69.0f);
        project->getAudioData().deltaPitch.assign(200, 0.0f);
    }
    active.addNote(Note(3, 60, 72));
    other.addNote(Note(20, 120, 69));
    PianoRollComponent roll;
    roll.setSize(800, 400);
    roll.setProject(&active);
    roll.setTrackViewMode(true);
    roll.setScrollX(0);
    roll.setScrollY((MAX_MIDI_NOTE - 76) * roll.getPixelsPerSemitone());
    auto regions = std::make_shared<std::vector<MainViewRegionPreview>>();
    MainViewRegionPreview shown;
    shown.active = true; shown.sourceProject = &active; shown.startSeconds = 0; shown.endSeconds = 2;
    regions->push_back(shown);
    MainViewRegionPreview pinned;
    pinned.project = std::make_shared<Project>(other);
    pinned.sourceProject = &other; pinned.startSeconds = 0; pinned.endSeconds = 2; pinned.pinned = true;
    pinned.outlineColour = pinnedNotesColour(juce::Colour(kDefaultTrackColour), 0);
    regions->push_back(pinned);
    roll.setRegionPreviews(regions);
    const auto picture = roll.createComponentSnapshot(roll.getLocalBounds());
    int amber = 0;
    for (int y = 0; y < picture.getHeight(); ++y)
        for (int x = 0; x < picture.getWidth(); ++x)
        {
            const auto c = picture.getPixelAt(x, y);
            amber += c.getSaturation() > 0.5f && c.getBrightness() > 0.35f && std::abs(c.getHue() - pinned.outlineColour.getHue()) < 0.03f;
        }
    std::cout << "pinned note: " << amber << " pixels\n";
    CHECK(amber > 1500);

    // The pitch list lights the keys of the selected notes, and only those.
    const auto lit = [&] {
        const auto p = roll.createComponentSnapshot(roll.getLocalBounds());
        int n = 0;
        for (int y = 0; y < p.getHeight(); ++y)
            n += p.getPixelAt(2, y) == APP_COLOR_PRIMARY;
        return n;
    };
    CHECK(lit() == 0);
    active.getNotes()[0].setSelected(true);
    CHECK(lit() > 0.7f * roll.getPixelsPerSemitone() && lit() < 1.3f * roll.getPixelsPerSemitone());
    if (const auto to = juce::SystemStats::getEnvironmentVariable("PICTURE", ""); to.isNotEmpty())
    {
        juce::FileOutputStream stream{juce::File(to)};
        juce::PNGImageFormat().writeImageToStream(roll.createComponentSnapshot(roll.getLocalBounds(), true, 2.0f), stream);
    }
    std::cout << "track list ok\n";
    return 0;
}
