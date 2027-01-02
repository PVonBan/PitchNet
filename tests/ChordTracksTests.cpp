// Several chord tracks edited together (PianoRollPolyTracks.cpp): a chord retuned in all of them, notes picked, moved, boxed, leveled,
// timed and undone across takes, a trimmed clip's hidden notes left alone, a clip gone since. PICTURE=<png> keeps what is drawn.
#include "../Source/Models/BassLine.h"
#include "../Source/UI/PianoRollComponent.h"
#include "../Source/Undo/PitchUndoManager.h"
#include "TestAssert.h"
#include <iostream>

static juce::MouseEvent event(juce::Component& c, juce::Point<float> point, int modifiers = juce::ModifierKeys::leftButtonModifier)
{
    const auto now = juce::Time::getCurrentTime();
    return {juce::Desktop::getInstance().getMainMouseSource(), point, juce::ModifierKeys(modifiers), 1.0f, 0, 0, 0, 0,
            &c, &c, now, point, now, 1, true};
}

struct Played { int midi; double start, end; };

static void fill(Project& p, const std::vector<Played>& played, double seconds)
{
    PolyphonicRestore saved;
    saved.params = polyphonic::Params::forSampleRate(SAMPLE_RATE);
    saved.params.detectionMode = polyphonic::DetectionMode::Learned;
    const double hop = saved.params.hop / static_cast<double>(SAMPLE_RATE);
    for (const auto& x : played)
    {
        polyphonic::Note n;
        n.startFrame = juce::roundToInt(x.start / hop);
        n.endFrame = juce::roundToInt(x.end / hop) - 1;
        n.f0.assign(static_cast<size_t>(n.numFrames()), 440.0f * std::pow(2.0f, (static_cast<float>(x.midi) - 69.0f) / 12.0f));
        n.energy = n.numFrames();
        saved.notes.push_back(n);
        saved.levels.emplace_back(n.f0.size(), 0.5f);
    }
    auto& audio = p.getAudioData();
    audio.sampleRate = SAMPLE_RATE;
    audio.waveform.setSize(1, static_cast<int>(seconds * SAMPLE_RATE));
    for (int i = 0; i < audio.waveform.getNumSamples(); ++i)
        audio.waveform.setSample(0, i, 0.3f * std::sin(0.05f * static_cast<float>(i)));
    audio.originalWaveform.makeCopyOf(audio.waveform);
    p.setPolyphonicTake(makeRestoringTake(saved, audio.waveform.getNumSamples()));
}

int main()
{
    juce::ScopedJuceInitialiser_GUI gui;
    Project one, two;
    // C then F, two seconds each; the other clip comes in a second later and is cut off after its F (its last note is not in the song)
    fill(one, {{48, 0, 2}, {60, 0, 2}, {64, 0, 2}, {67, 0, 2}, {53, 2, 4}, {60, 2, 4}, {65, 2, 4}, {69, 2, 4}}, 4.5);
    fill(two, {{72, 0, 1}, {76, 0, 1}, {79, 0, 1}, {72, 1, 3}, {77, 1, 3}, {81, 1, 3}, {76, 3.5, 4.5}}, 5);
    const double later = 1.0;
    CHECK(one.isPolyphonic() && two.isPolyphonic());

    PianoRollComponent roll;
    PitchUndoManager history;
    roll.setSize(1200, 800);
    roll.setProject(&one);
    roll.setUndoManager(&history);
    roll.setTrackViewMode(true);
    roll.setScrollX(0);
    roll.setScrollY((MAX_MIDI_NOTE - 84) * roll.getPixelsPerSemitone());
    CHECK(roll.isPolyphonicActive());
    auto regions = std::make_shared<std::vector<MainViewRegionPreview>>();
    MainViewRegionPreview a;
    a.active = true; a.sourceProject = &one; a.startSeconds = 0; a.endSeconds = 4.5;
    regions->push_back(a);
    MainViewRegionPreview b;
    b.project = std::make_shared<Project>(two);
    b.sourceProject = &two; b.startSeconds = later; b.endSeconds = later + 3.0; b.projectHostOffsetSeconds = later;
    b.pinned = true; b.joined = true; b.outlineColour = juce::Colours::orange;
    regions->push_back(b);
    roll.setRegionPreviews(regions);
    bool ticked = false, alive = true;
    int renders = 0, otherRenders = 0;
    roll.onPitchEditFinished = [&] { ++renders; };
    roll.getTrackEditTargets = [&] {
        std::vector<TrackPitchMacroTarget> targets;
        TrackPitchMacroTarget t;
        t.project = &one;
        targets.push_back(t);
        if (ticked)
        {
            t.project = &two; t.joined = true; t.hostOffsetSeconds = later;
            t.isValid = [&] { return alive; };
            t.onChanged = [&](bool render) { otherRenders += render; };
            targets.push_back(t);
        }
        return targets;
    };
    const auto up = [](const Project& p, int note) {
        const auto it = p.getPolyphonicEdits().find(note);
        return it != p.getPolyphonicEdits().end() ? it->second.semitones : 0.0f;
    };
    const auto clean = [](const Project& p) {
        for (const auto& [key, e] : p.getPolyphonicEdits())
            if (e != polyphonic::NoteEdit{})
                return false;
        return true;
    };
    const float h = roll.getPixelsPerSemitone(), header = static_cast<float>(roll.getHeaderHeight());
    const auto at = [&](double seconds, float midi) {
        return juce::Point<float>(PianoRollComponent::pianoKeysWidth + static_cast<float>(seconds) * roll.getPixelsPerSecond(),
                                  header + (84 - midi + 0.5f) * h);
    };
    const auto drag = [&](juce::Point<float> from, juce::Point<float> by, int mods = juce::ModifierKeys::leftButtonModifier) {
        roll.mouseDown(event(roll, from, mods));
        roll.mouseDrag(event(roll, from + by, mods));
        roll.mouseUp(event(roll, from + by, mods));
    };
    const auto press = [&](int key) { return roll.keyPressed(juce::KeyPress(key)); };

    // not ticked: nothing reaches the other take
    roll.selectAllPolyphonicNotes();
    CHECK(press(juce::KeyPress::upKey) && up(one, 1) == 1.0f && clean(two) && otherRenders == 0 && renders == 1);
    history.undo();
    CHECK(clean(one) && !history.canUndo());

    // ticked: Select All and the arrows move both, one undo; what is cut off the clip stays
    ticked = true;
    roll.selectAllPolyphonicNotes();
    CHECK(roll.selectedKeys().count(48) == 1 && roll.selectedKeys().count(81) == 1); // lit in the list of notes
    CHECK(press(juce::KeyPress::upKey));
    CHECK(up(one, 0) == 1.0f && up(two, 0) == 1.0f && up(two, 5) == 1.0f && up(two, 6) == 0.0f && otherRenders == 1);
    history.undo();
    CHECK(clean(one) && clean(two) && !history.canUndo() && otherRenders == 2);
    history.redo();
    CHECK(up(one, 7) == 1.0f && up(two, 3) == 1.0f);
    history.undo();

    // a chord changed with its notes: C to Cm in both takes, F untouched, one undo
    const auto Cm = *polyphonic::parseChord("Cm");
    roll.retuneChordSpan(0.0, 2.0, Cm, "Cm");
    CHECK(up(one, 2) == -1.0f && up(two, 1) == -1.0f && up(one, 1) == 0.0f && up(two, 0) == 0.0f && up(two, 4) == 0.0f && up(one, 6) == 0.0f);
    history.undo();
    CHECK(clean(one) && clean(two) && !history.canUndo());

    // a note of the other take, picked and dragged where it lies: alone
    const float two_ = 2.0f * h;
    drag(at(0.2, 83), {}); // (a click beside the notes lets go of all)
    CHECK(!roll.anyPolyphonicSelection());
    drag(at(later + 0.5, 79), {0, -two_});
    CHECK(up(two, 2) == 2.0f && clean(one) && up(two, 0) == 0.0f);
    history.undo();
    CHECK(clean(two));

    // with a note of each taken (Shift), dragging either moves both
    const int shift = juce::ModifierKeys::leftButtonModifier | juce::ModifierKeys::shiftModifier;
    drag(at(0.5, 64), {});
    drag(at(later + 0.5, 79), {}, shift);
    drag(at(0.5, 64), {0, two_});
    CHECK(up(one, 2) == -2.0f && up(two, 2) == -2.0f && up(one, 1) == 0.0f);
    history.undo();
    CHECK(clean(one) && clean(two) && !history.canUndo());
    // sideways: both go by the same time, one undo
    drag(at(0.5, 64), {0.5f * roll.getPixelsPerSecond(), 0}); // (Drag Snap is on: half a second is on the grid)
    const auto moved = [](const Project& p, int note) {
        const auto it = p.getPolyphonicEdits().find(note);
        return it != p.getPolyphonicEdits().end() ? it->second.timeOffsetSeconds : 0.0;
    };
    CHECK(std::abs(moved(one, 2) - 0.5) < 0.01 && std::abs(moved(two, 2) - moved(one, 2)) < 1e-6);
    CHECK(up(one, 2) == 0.0f && up(two, 2) == 0.0f && moved(one, 1) == 0.0 && moved(two, 1) == 0.0);
    history.undo();
    CHECK(clean(one) && clean(two) && !history.canUndo());
    // and a click takes the one
    drag(at(0.5, 64), {});
    CHECK(press(juce::KeyPress::downKey) && up(one, 2) == -1.0f && clean(two));
    history.undo();

    // a box over both
    drag(at(0.2, 83), at(1.8, 58) - at(0.2, 83));
    CHECK(press(juce::KeyPress::deleteKey));
    CHECK(one.getPolyphonicEdits().at(1).mute && two.getPolyphonicEdits().at(2).mute);
    history.undo();
    CHECK(clean(one) && clean(two) && !history.canUndo());
    drag(at(0.2, 83), {3, 3}); // an empty box: nothing selected

    // the grid: every start of both on it, in the song's time
    TimeGrid grid;
    grid.quarterNotes = 0.5;
    const double step = 60.0 / 120.0 * 0.5;
    two.setPolyphonicEdits({{0, [] { polyphonic::NoteEdit e; e.timeOffsetSeconds = 0.06; return e; }()}});
    roll.finishTimeQuantize(true, 100, grid);
    const double landed = two.getPolyphonicEdits().count(0) ? two.getPolyphonicEdits().at(0).timeOffsetSeconds + later : later;
    CHECK(std::abs(landed - step * std::round(landed / step)) < 0.02);
    history.undo();
    CHECK(std::abs(two.getPolyphonicEdits().at(0).timeOffsetSeconds - 0.06) < 1e-6);
    two.setPolyphonicEdits({});

    if (const auto to = juce::SystemStats::getEnvironmentVariable("PICTURE", ""); to.isNotEmpty())
    {
        roll.selectAllPolyphonicNotes();
        juce::FileOutputStream stream{juce::File(to)};
        juce::PNGImageFormat().writeImageToStream(roll.createComponentSnapshot(roll.getLocalBounds()), stream);
    }

    // a bass on a third track: which notes it has, in whichever mode it was analysed, where they sound in the song ...
    {
        Project sung, chords, drums;
        const auto frame = [](double seconds) { return juce::roundToInt(seconds * SAMPLE_RATE / HOP_SIZE); };
        sung.getNotes().push_back(Note(frame(0.0), frame(2.0), 33.0f));
        sung.getNotes().push_back(Note(frame(2.0), frame(4.0), 41.0f));
        sung.getNotes().back().setPitchOffset(-3.0f);
        fill(chords, {{33, 0, 2}, {41, 2, 4}}, 4);
        chords.setPolyphonicEdits({{1, [] { polyphonic::NoteEdit e; e.semitones = -3.0f; return e; }()}});
        for (const auto* p : {&sung, &chords})
        {
            const auto line = bassline::notesOf(*p);
            CHECK(line.size() == 2 && juce::roundToInt(line[0].midi) == 33 && juce::roundToInt(line[1].midi) == 38);
            CHECK(bassline::isBass(line));
            // the clip: its seconds 1 to 3.5, at 10 in the song, played at half the speed
            std::vector<polyphonic::ChordNote> placed;
            bassline::place(line, 1.0, 2.5, 10.0, 2.0, placed);
            CHECK(placed.size() == 2 && std::abs(placed[0].startSeconds - 10.0) < 0.02 && std::abs(placed[0].endSeconds - 12.0) < 0.05);
            CHECK(std::abs(placed[1].startSeconds - 12.0) < 0.05 && std::abs(placed[1].endSeconds - 15.0) < 0.05);
        }
        CHECK(!bassline::isBass(bassline::notesOf(one)) && !bassline::isBass(bassline::notesOf(drums)));
    }
    // ... and the chord lane reads the take with it: G A C E over an A, then the same over a C, wherever the clip lies
    {
        Project open;
        fill(open, {{55, 0, 2}, {57, 0, 2}, {60, 0, 2}, {64, 0, 2}, {55, 2, 4}, {59, 2, 4}, {62, 2, 4}, {67, 2, 4}}, 4);
        PianoRollComponent lane;
        lane.setSize(1200, 800);
        lane.setProject(&open);
        lane.setTimelineDisplayOffset(7.0);
        const auto line = [](int root) {
            std::vector<polyphonic::ChordNote> notes(2);
            notes[0].startSeconds = 7.0; notes[0].endSeconds = 9.0; notes[0].midi = static_cast<float>(root);
            notes[1].startSeconds = 9.0; notes[1].endSeconds = 11.0; notes[1].midi = 31.0f;
            return notes;
        };
        for (int root : {33, 36, 33})
        {
            lane.setBassLine(line(root));
            const auto chords = lane.getChords().shown;
            CHECK(chords.size() == 2 && chords[0].chord.root == root % 12 && chords[1].chord.root == 7);
        }
        lane.setProject(nullptr);
    }

    // a clip gone since: the undo brings back the one that is there
    roll.selectAllPolyphonicNotes();
    CHECK(press(juce::KeyPress::upKey) && up(one, 0) == 1.0f && up(two, 0) == 1.0f);
    alive = false;
    history.undo();
    CHECK(up(one, 0) == 0.0f && up(two, 0) == 1.0f);
    std::cout << "chord tracks together ok\n";
    return 0;
}
