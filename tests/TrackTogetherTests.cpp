// Several tracks edited together: a ticked track's notes picked, moved, leveled, timed and undone with the active track's, parts
// that follow the lead, and the match to it. PICTURE=<png> keeps the track list and the notes as drawn.
#include "../Source/UI/PianoRollComponent.h"
#include "../Source/UI/TrackListPanel.h"
#include "../Source/Undo/PitchUndoManager.h"
#include "../Source/Utils/TrackTogether.h"
#include "TestAssert.h"
#include <iostream>

using namespace TrackTogether;

static bool near(double a, double b, double by = 1e-3) { return std::abs(a - b) <= by; }

static void arithmetic()
{
    const std::vector<Sung> lead{{1.0, 2.0, 60.0f}, {2.0, 3.0, 62.0f}};
    CHECK(leadOf({1.05, 1.95, 64.0f}, lead) == 0 && leadOf({1.8, 2.9, 64.0f}, lead) == 1);
    CHECK(leadOf({2.9, 4.5, 64.0f}, lead) == -1);                 // only touches the end of one
    CHECK(near(tunedToLead(60.3f, 60.1f, 1.0f), 60.1) && near(tunedToLead(60.3f, 60.1f, 0.5f), 60.2));
    CHECK(near(tunedToLead(64.3f, 60.1f, 1.0f), 64.1));           // a third stays a third, in the lead's tuning
    CHECK(near(tunedToLead(47.8f, 60.1f, 1.0f), 48.1));           // an octave below
    CHECK(near(following(64.2f, 2.0f, ScaleMode::None, -1, 440), 66.2));
    CHECK(near(following(64.2f, 2.0f, ScaleMode::Major, 0, 440), 65.2) || near(following(64.2f, 2.0f, ScaleMode::Major, 0, 440), 67.2));
    using CorrectionMacros::Span;
    const std::vector<Span> spans{{10, 40, true, 0, 0}, {40, 80, true, 0, 0}, {100, 140, true, 0, 0}};
    const auto t = timedToLead(spans, {14, 37, 99}, {37, 85, 150, 400}, 1.0, 12.0, 200);
    CHECK(t[0].start == 14 && t[0].end == 37 && t[1].start == 37); // joined notes stay joined
    CHECK(t[1].end == 85 && t[2].start == 99 && t[2].end == 150);
    const auto half = timedToLead(spans, {14, 37, 99}, {37, 85, 150}, 0.5, 12.0, 200);
    CHECK(half[0].start == 12 && half[2].end == 145);
    const auto far = timedToLead(spans, {60, 200}, {200}, 1.0, 12.0, 200);
    for (size_t i = 0; i < spans.size(); ++i)
        CHECK(far[i].start == spans[i].start && far[i].end == spans[i].end);
    juce::Random random(5);
    for (int round = 0; round < 3000; ++round)
    {
        std::vector<Span> s;
        std::vector<double> a, b;
        int at = random.nextInt(20);
        for (int k = 0; k < 8; ++k)
        {
            const int length = 1 + random.nextInt(40);
            s.push_back({at, at + length, random.nextInt(4) > 0, random.nextInt(3), random.nextInt(3)});
            a.push_back(at + random.nextDouble() * 24.0 - 12.0);
            b.push_back(at + length + random.nextDouble() * 24.0 - 12.0);
            at += length + (random.nextBool() ? 0 : random.nextInt(20));
        }
        const auto q = timedToLead(s, a, b, random.nextDouble(), 13.0, at + 5);
        for (size_t i = 0; i < q.size(); ++i)
        {
            CHECK(q[i].start >= 0 && q[i].end > q[i].start && q[i].end <= at + 8);
            CHECK(i + 1 == q.size() || q[i].end <= q[i + 1].start);
        }
    }
}

static juce::MouseEvent event(juce::Component& c, juce::Point<float> point, int modifiers = juce::ModifierKeys::leftButtonModifier)
{
    const auto now = juce::Time::getCurrentTime();
    return {juce::Desktop::getInstance().getMainMouseSource(), point, juce::ModifierKeys(modifiers), 1.0f, 0, 0, 0, 0,
            &c, &c, now, point, now, 1, true};
}

static void fill(Project& p)
{
    auto& audio = p.getAudioData();
    audio.sampleRate = SAMPLE_RATE;
    audio.f0.assign(300, 440.0f);
    audio.basePitch.assign(300, 69.0f);
    audio.deltaPitch.assign(300, 0.0f);
    audio.melSpectrogram.assign(300, std::vector<float>(4, 0.0f));
    audio.waveform.setSize(1, 300 * HOP_SIZE);
    for (int i = 0; i < audio.waveform.getNumSamples(); ++i)
        audio.waveform.setSample(0, i, (i < 60 * HOP_SIZE ? 0.02f : 0.3f) * std::sin(0.05f * static_cast<float>(i)));
    audio.originalWaveform.makeCopyOf(audio.waveform);
}

int main()
{
    juce::ScopedJuceInitialiser_GUI gui;
    arithmetic();

    Project lead, part;
    fill(lead);
    fill(part);
    // the part's clip starts half a second later in the song: 43 frames
    const double later = framesToSeconds(43);
    lead.addNote(Note(60, 100, 72));
    lead.addNote(Note(110, 160, 74));
    part.addNote(Note(19, 59, 76));    // with the lead's first, 2 frames late, 2 early at its end
    part.addNote(Note(69, 117, 77.3f)); // with its second, 2 late, 30 cents sharp
    part.addNote(Note(200, 240, 79));  // by itself
    for (auto* p : {&lead, &part})
        for (auto& n : p->getNotes()) { n.setSrcStartFrame(n.getStartFrame()); n.setSrcEndFrame(n.getEndFrame()); }
    PianoRollComponent roll;
    PitchUndoManager history;
    roll.setSize(1000, 800);
    roll.setProject(&lead);
    roll.setUndoManager(&history);
    roll.setTrackViewMode(true);
    roll.setScrollX(0);
    roll.setScrollY((MAX_MIDI_NOTE - 84) * roll.getPixelsPerSemitone());
    auto regions = std::make_shared<std::vector<MainViewRegionPreview>>();
    MainViewRegionPreview a;
    a.active = true; a.sourceProject = &lead; a.startSeconds = 0; a.endSeconds = framesToSeconds(300);
    regions->push_back(a);
    MainViewRegionPreview b;
    b.project = std::make_shared<Project>(part);
    b.sourceProject = &part; b.startSeconds = later; b.endSeconds = later + framesToSeconds(300); b.projectHostOffsetSeconds = later;
    b.pinned = true; b.joined = false; b.outlineColour = juce::Colours::orange;
    regions->push_back(b);
    roll.setRegionPreviews(regions);
    bool ticked = false, alive = true;
    int leadRenders = 0, partRenders = 0, partLevels = 0;
    roll.onPitchEditFinished = [&] { ++leadRenders; };
    roll.getTrackEditTargets = [&] {
        std::vector<TrackPitchMacroTarget> targets;
        TrackPitchMacroTarget t;
        t.project = &lead; t.frames = {{0, 300}};
        targets.push_back(t);
        if (ticked)
        {
            t.project = &part; t.joined = true; t.hostOffsetSeconds = later;
            t.isValid = [&] { return alive; };
            t.onChanged = [&](bool render) { partRenders += render; };
            t.onAudioChanged = [&] { ++partLevels; };
            targets.push_back(t);
        }
        return targets;
    };
    auto& L = lead.getNotes();
    auto& P = part.getNotes();
    const float h = roll.getPixelsPerSemitone(), header = static_cast<float>(roll.getHeaderHeight());
    const auto at = [&](double seconds, float midi) {
        return juce::Point<float>(PianoRollComponent::pianoKeysWidth + static_cast<float>(seconds) * roll.getPixelsPerSecond(),
                                  header + (84 - midi + 0.5f) * h);
    };
    const auto drag = [&](juce::Point<float> from, float semitones, int mods = juce::ModifierKeys::leftButtonModifier) {
        if (!roll.beginTrackGesture(event(roll, from, mods))) return false;
        roll.updateTrackGesture(event(roll, from.translated(0, -semitones * h), mods));
        roll.finishTrackGesture();
        return true;
    };
    const auto onLead = at(framesToSeconds(95), 72), onPart = at(later + framesToSeconds(40), 76);

    // pinned only to look at: nothing reaches it
    roll.beginTrackGesture(event(roll, onPart));
    roll.finishTrackGesture();
    CHECK(!P[0].isSelected() && !history.canUndo());
    CHECK(!roll.keyPressed(juce::KeyPress(juce::KeyPress::upKey)));

    // ticked: its note is dragged where it is, alone, and comes back in one undo
    ticked = true;
    (*regions)[1].joined = true;
    roll.setRegionPreviews(regions);
    CHECK(drag(onPart, 2.0f));
    CHECK(P[0].getMidiNote() == 78 && L[0].getMidiNote() == 72 && P[0].isSelected() && partRenders == 1 && leadRenders == 0);
    CHECK(b.project->getNotes()[0].getMidiNote() == 78); // drawn there too
    history.undo();
    CHECK(P[0].getMidiNote() == 76 && partRenders == 2 && !history.canUndo());
    roll.refreshJoinedNotes();

    // Select All and the arrows move both tracks
    for (auto& n : L) n.setSelected(true);
    roll.selectAllTogether();
    for (auto& n : P) CHECK(n.isSelected());
    CHECK(roll.keyPressed(juce::KeyPress(juce::KeyPress::downKey)));
    CHECK(L[0].getMidiNote() == 71 && L[1].getMidiNote() == 73 && P[0].getMidiNote() == 75 && near(P[1].getMidiNote(), 76.3));
    history.undo();
    CHECK(L[1].getMidiNote() == 74 && near(P[1].getMidiNote(), 77.3) && !history.canUndo());
    for (auto* p : {&lead, &part}) for (auto& n : p->getNotes()) n.setSelected(false);
    roll.refreshJoinedNotes();

    // Others follow: only what sings with the note that moves
    roll.setOthersFollow(true);
    CHECK(drag(onLead, -3.0f));
    CHECK(L[0].getMidiNote() == 69 && L[1].getMidiNote() == 74);
    CHECK(P[0].getMidiNote() == 73 && near(P[1].getMidiNote(), 77.3) && P[2].getMidiNote() == 79);
    history.undo();
    CHECK(L[0].getMidiNote() == 72 && P[0].getMidiNote() == 76);
    roll.refreshJoinedNotes();
    CHECK(L[0].isSelected() && roll.keyPressed(juce::KeyPress(juce::KeyPress::upKey)));
    CHECK(L[0].getMidiNote() == 73 && P[0].getMidiNote() == 77 && P[2].getMidiNote() == 79);
    history.undo();
    roll.setOthersFollow(false);
    L[0].setSelected(false);

    // the match: tuning to the lead's, starts and ends to its; what it sings alone stays
    roll.refreshJoinedNotes();
    roll.previewMatchToLead(100, 100);
    CHECK(near(P[1].getMidiNote(), 77.3) && P[0].getStartFrame() == 19); // only drawn
    CHECK(near(b.project->getNotes()[1].getMidiNote(), 77.0));
    roll.finishMatchToLead(false, 100, 100);
    CHECK(near(b.project->getNotes()[1].getMidiNote(), 77.3) && !history.canUndo());
    roll.finishMatchToLead(true, 100, 100);
    CHECK(near(P[1].getMidiNote(), 77.0) && P[0].getMidiNote() == 76);
    std::cout << "matched: " << P[0].getStartFrame() << "-" << P[0].getEndFrame() << ", " << P[1].getStartFrame() << "-" << P[1].getEndFrame() << "\n";
    // (the first note of a file can only start later: the sound before it reaches the start)
    CHECK(P[0].getStartFrame() == 19 && P[0].getEndFrame() == 57 && P[1].getStartFrame() == 67 && P[1].getEndFrame() == 117);
    CHECK(P[2].getMidiNote() == 79 && P[2].getStartFrame() == 200 && L[0].getStartFrame() == 60);
    history.undo();
    CHECK(near(P[1].getMidiNote(), 77.3) && P[0].getStartFrame() == 19 && P[0].getEndFrame() == 59);

    // levels: each track to its own average, one undo
    const float loud = part.getAudioData().waveform.getMagnitude(0, 205 * HOP_SIZE, 20 * HOP_SIZE);
    roll.previewLeveling(100, 100);
    roll.finishLeveling(true, 100, 100);
    CHECK(partLevels == 1 && P[0].getVolumeDb() > 1.0f && P[2].getVolumeDb() < -1.0f);
    CHECK(part.getAudioData().waveform.getMagnitude(0, 205 * HOP_SIZE, 20 * HOP_SIZE) < 0.9f * loud);
    history.undo();
    CHECK(P[0].getVolumeDb() == 0.0f && near(part.getAudioData().waveform.getMagnitude(0, 205 * HOP_SIZE, 20 * HOP_SIZE), loud, 1e-3));

    // the grid, for both
    TimeGrid grid;
    grid.quarterNotes = 0.25;
    roll.finishTimeQuantize(true, 100, grid);
    const double step = 60.0 / 120.0 * 0.25;
    for (const auto& [notes, offset] : {std::pair{&L, 0.0}, std::pair{&P, later}})
        for (const auto& n : *notes)
        {
            const double t = framesToSeconds(n.getStartFrame()) + offset;
            CHECK(std::abs(t - step * std::round(t / step)) < framesToSeconds(1));
        }
    history.undo();
    CHECK(L[0].getStartFrame() == 60 && P[0].getStartFrame() == 19 && P[2].getStartFrame() == 200);

    // a clip gone since: undo and redo leave it alone
    CHECK(drag(onPart, 1.0f));
    alive = false;
    history.undo();
    CHECK(P[0].getMidiNote() == 77);

    // the list: a tick asks for it, the active track's is always on, the two controls come with the first tick
    TrackListPanel panel;
    juce::String asked;
    panel.onTrackJoinChanged = [&](const juce::String& key, bool on) { asked = key + (on ? "+" : "-"); };
    std::vector<MainViewTrackEntry> tracks{{"a", "Lead", juce::Colours::black, true, false, false}, {"b", "Double", juce::Colours::black, true, false, false}};
    panel.setTracks(tracks, "a");
    const int small = panel.getPreferredHeight();
    panel.setVisible(true);
    panel.setSize(200, 300);
    auto* tick = dynamic_cast<juce::Button*>(panel.getComponentAt(15, TrackListPanel::rowHeight + TrackListPanel::rowGap + 20));
    CHECK(tick != nullptr);
    tick->setToggleState(true, juce::sendNotificationSync);
    if (asked.isEmpty() && tick->onClick) tick->onClick();
    CHECK(asked == "b+");
    tracks[1].joined = true;
    panel.setTracks(tracks, "a");
    CHECK(panel.getPreferredHeight() > small);
    panel.setChordTracks(true); // no lead and parts among chords
    panel.setTracks(tracks, "a");
    CHECK(panel.getPreferredHeight() == small);
    panel.setChordTracks(false);
    panel.setTracks(tracks, "a");
    if (const auto to = juce::SystemStats::getEnvironmentVariable("PICTURE", ""); to.isNotEmpty())
    {
        alive = true;
        roll.refreshJoinedNotes();
        juce::Image both(juce::Image::RGB, 1200, 800, true);
        juce::Graphics g(both);
        g.drawImageAt(panel.createComponentSnapshot(panel.getLocalBounds()), 0, 0);
        g.drawImageAt(roll.createComponentSnapshot(roll.getLocalBounds()), 200, 0);
        juce::FileOutputStream stream{juce::File(to)};
        juce::PNGImageFormat().writeImageToStream(both, stream);
    }
    std::cout << "tracks together ok\n";
    return 0;
}
