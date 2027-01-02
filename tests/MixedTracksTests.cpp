// A vocal track and a chord track ticked together (PianoRollPolyTracks.cpp), whichever is the active one: notes of both picked, boxed,
// dragged, moved by the keys, leveled, put on the grid and undone in one step.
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

// (a drag goes by whole pixels: a fiftieth of a semitone)
static bool near_(float a, float b) { return std::abs(a - b) < 0.05f; }

struct Rig
{
    Project voice, chords;
    PianoRollComponent roll;
    PitchUndoManager history;
    bool chordsFirst;
    const double later = 1.0;            // the other clip's place
    int voiceRenders = 0, chordRenders = 0, voiceLevels = 0;

    explicit Rig(bool chordsActive) : chordsFirst(chordsActive)
    {
        fill(chords, {{48, 0, 2}, {60, 0, 2}, {64, 0, 2}, {67, 0, 2}}, 3);
        auto& audio = voice.getAudioData();
        audio.sampleRate = SAMPLE_RATE;
        audio.f0.assign(300, 440.0f);
        audio.basePitch.assign(300, 69.0f);
        audio.deltaPitch.assign(300, 0.0f);
        audio.melSpectrogram.assign(300, std::vector<float>(4, 0.0f));
        audio.waveform.setSize(1, 300 * HOP_SIZE);
        for (int i = 0; i < audio.waveform.getNumSamples(); ++i)
            audio.waveform.setSample(0, i, (i < 60 * HOP_SIZE ? 0.02f : 0.3f) * std::sin(0.05f * static_cast<float>(i)));
        audio.originalWaveform.makeCopyOf(audio.waveform);
        voice.addNote(Note(10, 50, 74));
        voice.addNote(Note(70, 110, 76));
        for (auto& n : voice.getNotes()) { n.setSrcStartFrame(n.getStartFrame()); n.setSrcEndFrame(n.getEndFrame()); }
        Project &first = chordsFirst ? chords : voice, &second = chordsFirst ? voice : chords;
        roll.setSize(1200, 2200); // (from C3 up in view)
        roll.setProject(&first);
        roll.setUndoManager(&history);
        roll.setTrackViewMode(true);
        roll.setScrollX(0);
        roll.setScrollY((MAX_MIDI_NOTE - 84) * roll.getPixelsPerSemitone());
        auto regions = std::make_shared<std::vector<MainViewRegionPreview>>();
        MainViewRegionPreview a;
        a.active = true; a.sourceProject = &first; a.startSeconds = 0; a.endSeconds = 3;
        regions->push_back(a);
        MainViewRegionPreview b;
        b.project = std::make_shared<Project>(second);
        b.sourceProject = &second; b.startSeconds = later; b.endSeconds = later + 3.0; b.projectHostOffsetSeconds = later;
        b.pinned = true; b.joined = true; b.outlineColour = juce::Colours::orange;
        regions->push_back(b);
        roll.setRegionPreviews(regions);
        int& mine = chordsFirst ? chordRenders : voiceRenders;
        roll.onPitchEditFinished = [&mine] { ++mine; };
        roll.getTrackEditTargets = [this, &first, &second] {
            TrackPitchMacroTarget t;
            t.project = &first; t.frames = {{0, 300}};
            auto u = t;
            u.project = &second; u.joined = true; u.hostOffsetSeconds = later;
            int& theirs = chordsFirst ? voiceRenders : chordRenders;
            u.onChanged = [&theirs](bool render) { theirs += render; };
            u.onAudioChanged = [this] { ++voiceLevels; };
            return std::vector<TrackPitchMacroTarget>{t, u};
        };
    }
    juce::Point<float> at(bool chord, double seconds, float midi)     // in that clip's own time
    {
        return {PianoRollComponent::pianoKeysWidth + static_cast<float>(seconds + (chord == chordsFirst ? 0.0 : later)) * roll.getPixelsPerSecond(),
                static_cast<float>(roll.getHeaderHeight()) + (84 - midi + 0.5f) * roll.getPixelsPerSemitone()};
    }
    void drag(juce::Point<float> from, juce::Point<float> by, int mods = juce::ModifierKeys::leftButtonModifier)
    {
        roll.mouseDown(event(roll, from, mods));
        roll.mouseDrag(event(roll, from + by * 0.5f, mods));
        roll.mouseDrag(event(roll, from + by, mods));
        roll.mouseUp(event(roll, from + by, mods));
    }
    float chord(int note)
    {
        const auto it = chords.getPolyphonicEdits().find(note);
        return it != chords.getPolyphonicEdits().end() ? it->second.semitones : 0.0f;
    }
    double place(int note)
    {
        const auto it = chords.getPolyphonicEdits().find(note);
        return it != chords.getPolyphonicEdits().end() ? it->second.timeOffsetSeconds : 0.0;
    }
    float sung(int note) { return voice.getNotes()[static_cast<size_t>(note)].getMidiNote(); }
    bool clean()
    {
        for (const auto& [key, e] : chords.getPolyphonicEdits())
            if (e != polyphonic::NoteEdit{})
                return false;
        return sung(0) == 74.0f && sung(1) == 76.0f && voice.getNotes()[0].getVolumeDb() == 0.0f && voice.getNotes()[1].getVolumeDb() == 0.0f;
    }
    // one undo brings all back, and it was the only step
    void back() { history.undo(); CHECK(clean() && !history.canUndo()); }
};

static void together(bool chordsActive)
{
    Rig r(chordsActive);
    const auto tell = [&](int line) { std::cerr << "line " << line << " chords active " << chordsActive << ": lit"; for (int k : r.roll.selectedKeys()) std::cerr << " " << k;
        std::cerr << "; chords"; for (int i = 0; i < 4; ++i) std::cerr << " " << r.chord(i) << "@" << r.place(i); std::cerr << "; sung " << r.sung(0) << " " << r.sung(1) << "; undo " << r.history.canUndo() << "\n"; return false; };
    const float h = r.roll.getPixelsPerSemitone();
    const double v = framesToSeconds(30);                             // inside the first vocal note
    const int shift = juce::ModifierKeys::leftButtonModifier | juce::ModifierKeys::shiftModifier;
    const auto lit = [&](int key) { return r.roll.selectedKeys().count(key) == 1; };

    CHECK((r.roll.onlyChordTracks()) || tell(__LINE__));       // no lead and part tools without a second vocal track
    // Select All and the keys: both, one undo, each rendered
    if (chordsActive) r.roll.selectAllPolyphonicNotes();
    else { r.voice.selectAllNotes(); r.roll.selectAllTogether(); }
    CHECK((lit(48) && lit(74) && lit(76)) || tell(__LINE__));
    CHECK((r.roll.keyPressed(juce::KeyPress(juce::KeyPress::upKey))) || tell(__LINE__));
    CHECK((r.chord(0) == 1.0f && r.chord(3) == 1.0f && r.sung(0) == 75.0f && r.sung(1) == 77.0f) || tell(__LINE__));
    CHECK((r.chordRenders == 1 && r.voiceRenders == 1) || tell(__LINE__));
    r.back();
    r.history.redo();
    CHECK((r.chord(0) == 1.0f && r.sung(1) == 77.0f) || tell(__LINE__));
    r.back();

    // a click takes one note, of either kind, and lets go of all others
    r.drag(r.at(true, 0.5, 64), {});
    CHECK((lit(64) && !lit(48) && !lit(74) && !lit(76)) || tell(__LINE__));
    r.drag(r.at(false, v, 74), {});
    CHECK((lit(74) == chordsActive && !lit(64) && !lit(76)) || tell(__LINE__)); // (the active vocal track's own click picks nothing, as ever)
    if (!chordsActive)
        r.drag(r.at(false, v, 74), {}, shift);

    // one of each (Shift): dragging either moves both
    r.drag(r.at(true, 0.5, 64), {}, shift);
    CHECK((lit(74) && lit(64)) || tell(__LINE__));
    r.drag(r.at(true, 0.5, 64), {0, -2 * h});
    CHECK((near_(r.chord(2), 2.0f) && near_(r.sung(0), 76.0f) && near_(r.sung(1), 76.0f) && near_(r.chord(1), 0.0f)) || tell(__LINE__));
    r.back();
    r.drag(r.at(false, v, 74), {0, 3 * h});
    CHECK((near_(r.chord(2), -3.0f) && near_(r.sung(0), 71.0f) && near_(r.sung(1), 76.0f) && near_(r.chord(1), 0.0f)) || tell(__LINE__));
    r.back();

    // a note outside the selection is moved alone
    r.drag(r.at(true, 0.5, 60), {0, -h});
    CHECK((near_(r.chord(1), 1.0f) && near_(r.chord(2), 0.0f) && near_(r.sung(0), 74.0f)) || tell(__LINE__));
    r.back();
    r.drag(r.at(false, framesToSeconds(90), 76), {0, -h});
    CHECK((near_(r.sung(1), 77.0f) && near_(r.chord(1), 0.0f) && near_(r.sung(0), 74.0f)) || tell(__LINE__));
    r.back();

    // a box takes what it covers, of both
    const auto from = r.at(chordsActive, 0.02, 82), to = juce::Point<float>(r.at(chordsActive, 2.6, 82).x, r.at(true, 0, 62).y);
    r.drag(from, to - from);
    CHECK((lit(64) && lit(67) && !lit(60) && !lit(48) && lit(74) && lit(76)) || tell(__LINE__));
    CHECK((r.clean()) || tell(__LINE__));

    // leveling: what is picked, in both; cancelled, nothing
    r.roll.previewLeveling(100, 100);
    r.roll.finishLeveling(false, 100, 100);
    CHECK((r.clean() && !r.history.canUndo()) || tell(__LINE__));
    r.chords.setPolyphonicEdits({{2, [] { polyphonic::NoteEdit e; e.gainDb = 6.0f; return e; }()}});
    r.roll.previewLeveling(100, 100);
    r.roll.finishLeveling(true, 100, 100);
    CHECK((r.voice.getNotes()[0].getVolumeDb() > 1.0f && r.chords.getPolyphonicEdits().at(2).gainDb < 5.0f) || tell(__LINE__));
    r.history.undo();
    CHECK((r.voice.getNotes()[0].getVolumeDb() == 0.0f && r.chords.getPolyphonicEdits().at(2).gainDb == 6.0f && !r.history.canUndo()) || tell(__LINE__));
    r.chords.setPolyphonicEdits({});

    // the grid: both, one undo
    TimeGrid grid;
    grid.quarterNotes = 0.5;
    r.chords.setPolyphonicEdits({{2, [] { polyphonic::NoteEdit e; e.timeOffsetSeconds = 0.06; return e; }()}});
    const int start = r.voice.getNotes()[1].getStartFrame(); // (the first can't go earlier: its clip starts there)
    r.roll.previewTimeQuantize(100, grid);
    r.roll.finishTimeQuantize(true, 100, grid);
    CHECK((std::abs(r.place(2)) < 0.02 && r.voice.getNotes()[1].getStartFrame() != start) || tell(__LINE__));
    r.history.undo();
    CHECK((std::abs(r.place(2) - 0.06) < 1e-6 && r.voice.getNotes()[1].getStartFrame() == start && !r.history.canUndo()) || tell(__LINE__));
    r.chords.setPolyphonicEdits({});
    if (const auto folder = juce::SystemStats::getEnvironmentVariable("PICTURE", ""); folder.isNotEmpty())
    {
        juce::FileOutputStream stream{juce::File(folder).getChildFile(chordsActive ? "chords first.png" : "voice first.png")};
        juce::PNGImageFormat().writeImageToStream(r.roll.createComponentSnapshot(r.roll.getLocalBounds()), stream);
    }
}

int main()
{
    juce::ScopedJuceInitialiser_GUI gui;
    together(true);
    together(false);
    std::cout << "vocal and chord tracks together ok\n";
    return 0;
}
