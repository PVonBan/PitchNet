// Several chord tracks, and chord tracks with vocal ones, edited together: each ticked polyphonic clip has a note layer of its own on the canvas, and a command, a
// macro, a drag or a changed chord reaches all of them as one undo step.
#include "../Undo/PolyphonicEditAction.h"
#include "../Undo/TracksAction.h"
#include "../Utils/Localization.h"
#include "../Utils/PitchMacroScope.h"
#include "PianoRollComponent.h"

double PianoRollComponent::polyTrackZero(const PolyTrack& track) const { return timelineToProject(track.target.hostOffsetSeconds); }

bool PianoRollComponent::syncPolyTracks()
{
  std::vector<PolyTrack> now;
  if (trackViewMode && getTrackEditTargets && project != nullptr && !(isPolyphonicActive() && polyphonicLayer->isAssignmentMode()))
    for (auto& target : getTrackEditTargets())
    {
      if (!target.joined || target.project == nullptr || target.project == project || !target.project->isPolyphonic() ||
          (target.isValid && !target.isValid()))
        continue;
      PolyTrack track;
      track.target = target;
      for (auto& old : polyTracks)
        if (old.layer != nullptr && old.target.project == target.project)
          track.layer = std::move(old.layer);
      if (track.layer == nullptr)
      {
        track.layer = std::make_unique<PolyphonicNoteLayer>();
        track.layer->setCoordinateMapper(coordMapper.get());
      }
      track.layer->setProject(target.project);
      std::vector<juce::Range<double>> windows;
      if (regionPreviews)
        for (const auto& region : *regionPreviews)
          if (region.sourceProject == target.project)
            windows.emplace_back(region.startSeconds - target.hostOffsetSeconds, region.endSeconds - target.hostOffsetSeconds);
      track.layer->setWindows(std::move(windows));
      auto* owner = target.project;
      track.layer->onEditsCommitted = [this, owner](const PolyphonicNoteLayer::Edits& before, const PolyphonicNoteLayer::Edits& after,
                                                    const juce::String& name) { polyEdited(owner, before, after, name); };
      now.push_back(std::move(track));
    }
  polyTracks = std::move(now);
  return !polyTracks.empty();
}

PolyphonicNoteLayer* PianoRollComponent::polyTrackLayer(const Project* owner) const
{
  for (const auto& track : polyTracks)
    if (track.target.project == owner && isAlive(track))
      return track.layer.get();
  return nullptr;
}

// A clip can go while a gesture runs: its layer goes before anything reads its project.
void PianoRollComponent::dropDeadPolyTracks()
{
  for (const auto& track : polyTracks)
    if (!isAlive(track) && polyGrabbed == track.layer.get())
      polyGrabbed = polyphonicLayer.get();
  polyTracks.erase(std::remove_if(polyTracks.begin(), polyTracks.end(), [](const auto& track) { return !isAlive(track); }), polyTracks.end());
}

// An edit of one take: gathered while a step over several is open.
void PianoRollComponent::polyEdited(Project* owner, const PolyphonicNoteLayer::Edits& before, const PolyphonicNoteLayer::Edits& after,
                                    const juce::String& name)
{
  const bool alone = !polyStepOpen;
  polyStep.push_back({owner, before, after});
  polyStepName = name;
  if (alone)
    closePolyStep();
}

void PianoRollComponent::closePolyStep()
{
  polyStepOpen = false;
  auto edits = std::move(polyStep);
  auto parts = std::move(lineStep);
  const auto name = std::exchange(polyStepName, juce::String());
  polyStep.clear();
  lineStep.clear();
  if (edits.empty() && parts.empty())
    return;
  juce::Component::SafePointer<PianoRollComponent> safe(this);
  if (parts.empty() && edits.size() == 1 && edits.front().owner == project)
  {
    // the track on the canvas alone: as ever
    if (undoManager)
      undoManager->addAction(std::make_unique<PolyphonicEditAction>(*project, edits.front().before, edits.front().after, name, [safe] {
        if (safe != nullptr)
          safe->polyphonicEditsChanged();
      }));
    repaint();
    if (onPolyphonicSelectionChanged)
      onPolyphonicSelectionChanged(); // the Level field shows the new gain
    if (onPitchEditFinished)
      onPitchEditFinished(); // renders the take (resynthesizeIncremental)
    return;
  }
  const auto targets = getTrackEditTargets ? getTrackEditTargets() : std::vector<TrackPitchMacroTarget>{};
  for (const auto& edit : edits)
  {
    const auto target = std::find_if(targets.begin(), targets.end(), [&](const auto& t) { return t.project == edit.owner; });
    if (target == targets.end())
      continue;
    parts.push_back({target->isValid, [safe, edit, changed = target->onChanged](bool redo) {
      edit.owner->setPolyphonicEdits(redo ? edit.after : edit.before);
      if (safe != nullptr && edit.owner == safe->project)
      {
        safe->polyphonicEditsChanged();
        if (safe->onPitchEditFinished)
          safe->onPitchEditFinished();
      }
      else if (changed)
        changed(true); // stored, rendered, drawn
      if (safe != nullptr)
      {
        if (auto* layer = safe->polyTrackLayer(edit.owner))
          layer->dropMissingCopies();
        safe->pinnedLayer = {};
        safe->repaint();
      }
    }});
  }
  if (parts.empty())
    return;
  commitParts(std::move(parts), name);
}

void PianoRollComponent::forPolyphonicTracks(const std::function<void(PolyphonicNoteLayer&, double)>& f, const std::function<void()>& lines)
{
  syncPolyTracks();
  // Selected notes anywhere: a take without any is left alone (to one take on its own, none selected means all).
  const bool selected = anyTrackSelection();
  polyStepOpen = true;
  if (isPolyphonicActive() && (!selected || !polyphonicLayer->getSelection().empty()))
    f(*polyphonicLayer, 0.0);
  for (auto& track : polyTracks)
    if (!selected || !track.layer->getSelection().empty())
      f(*track.layer, polyTrackZero(track));
  if (lines)
    lines();
  closePolyStep();
  if (!polyTracks.empty())
    pinnedLayer = {};
  repaint();
}

bool PianoRollComponent::onlyChordTracks() const
{
  if (isPolyphonicActive())
    return true;
  bool chords = false;
  if (regionPreviews)
    for (const auto& region : *regionPreviews)
      if (region.joined && region.project)
      {
        if (!region.project->isPolyphonic())
          return false;
        chords = true;
      }
  return chords;
}

bool PianoRollComponent::anyPolyTrackSelection() const
{
  return std::any_of(polyTracks.begin(), polyTracks.end(), [](const auto& track) { return isAlive(track) && !track.layer->getSelection().empty(); });
}

bool PianoRollComponent::anyPolyphonicSelection()
{
  syncPolyTracks();
  return !polyphonicLayer->getSelection().empty() || anyPolyTrackSelection();
}

void PianoRollComponent::selectAllPolyphonicNotes()
{
  flushPendingAccessibilityCommit();
  syncPolyTracks();
  polyphonicLayer->selectAll();
  for (auto& track : polyTracks)
    track.layer->selectAll();
  selectAllTogether();                       // (the vocal ones)
  pinnedLayer = {};
  repaint();
}

// ---- the pointer: a note is dragged in its own take, the selected notes of the others follow its pitch and its place in time (vocal
// notes its pitch); a box takes from all ----

bool PianoRollComponent::polyNoteAt(float worldX, float worldY) const
{
  return std::any_of(polyTracks.begin(), polyTracks.end(), [&](const auto& track) {
    return isAlive(track) && track.layer->noteAt(worldX - static_cast<float>(polyTrackZero(track) * pixelsPerSecond), worldY) != -1;
  });
}

// The ticked vocal tracks' note at a place, while the gesture's targets are `trackGestureTargets`.
Note* PianoRollComponent::lineAt(float worldX, float worldY, Project** owner) const
{
  const juce::Point<float> point(worldX + pianoKeysWidth - static_cast<float>(scrollX), worldY + getHeaderHeight() - static_cast<float>(scrollY));
  for (const auto& target : trackGestureTargets)
    if (isLine(target))
      for (auto* note : collectPitchMacroNotes(*target.project, true, target.frames))
        for (const auto& bounds : trackNoteBounds(*note, *target.project))
          if (bounds.contains(point))
          {
            *owner = target.project;
            return note;
          }
  return nullptr;
}

// Lets go of every vocal note but one.
void PianoRollComponent::selectLines(const Note* only)
{
  for (const auto& target : trackGestureTargets)
    if (isLine(target))
      for (auto& note : target.project->getNotes())
        note.setSelected(&note == only);
  refreshLineHandles();
}

// The active vocal track's handles and play button sit on its selected notes: left where they were, they would take the next click.
void PianoRollComponent::refreshLineHandles()
{
  if (isPolyphonicActive())
    return;
  updatePitchToolHandlesFromSelection();
  updatePreviewButtonBounds();
}

void PianoRollComponent::polyMouseDown(float worldX, float worldY, const juce::ModifierKeys& mods)
{
  polyGrabbed = nullptr;
  lineGrabbed = nullptr;
  trackGestureNotes.clear();
  const bool chordsActive = isPolyphonicActive(), chords = syncPolyTracks();
  trackGestureTargets = joinedEditTargets();
  const bool lines = std::any_of(trackGestureTargets.begin(), trackGestureTargets.end(), isLine);
  if (!chords && !lines)
  {
    polyphonicLayer->mouseDown(worldX, worldY, mods);
    return;
  }
  const auto localX = [&](const PolyTrack& track) { return worldX - static_cast<float>(polyTrackZero(track) * pixelsPerSecond); };
  // (where notes lie on one another, the active track's is meant)
  const bool additive = mods.isShiftDown() || mods.isCommandDown();
  PolyTrack* other = nullptr;
  Project* lineOwner = nullptr;
  if (chordsActive && (polyphonicLayer->noteAt(worldX, worldY) != -1 || (!additive && polyphonicLayer->isOverStretchEdge(worldX, worldY))))
    polyGrabbed = polyphonicLayer.get();
  else
    for (auto& track : polyTracks)
      if (track.layer->noteAt(localX(track), worldY) != -1)
      {
        polyGrabbed = track.layer.get();
        other = &track;
        break;
      }
  Note* line = polyGrabbed == nullptr ? lineAt(worldX, worldY, &lineOwner) : nullptr;
  polyGrabbedAdditive = additive;
  polyPressed = {worldX, worldY};
  if (line != nullptr)
  {
    if (additive)
      line->setSelected(!line->isSelected());
    else
    {
      if (!line->isSelected())
      {
        clearOtherPolySelections(nullptr);
        selectLines(line);
      }
      lineGrabbed = line;
      trackGestureSnap = line->getMidiNote();
    }
  }
  else if (polyGrabbed == nullptr)
  {
    if (chordsActive)
      polyphonicLayer->mouseDown(worldX, worldY, mods);
    for (auto& track : polyTracks)
      track.layer->mouseDown(localX(track), worldY, mods);
    if (!additive)
      selectLines(nullptr);
    trackBoxInitialSelection.clear();
    for (const auto& target : trackGestureTargets)
      if (isLine(target))
        for (const auto& note : target.project->getNotes())
          if (note.isSelected())
            trackBoxInitialSelection.push_back(&note);
  }
  else
  {
    const float x = other != nullptr ? localX(*other) : worldX;
    if (other != nullptr)
    {
      const double zero = polyTrackZero(*other);
      other->layer->setDragSnap(snapToSemitoneDrag, [this](float raw, float anchorMidi) { return pitchEditor->getSnappedDragOffset(raw, anchorMidi); });
      other->layer->setTimeSnap([this, zero](double seconds, const juce::ModifierKeys& m) { return snapDragTime(seconds + zero, m) - zero; });
    }
    // a note outside the selection is taken alone
    if (!additive && polyGrabbed->getSelection().count(polyGrabbed->noteAt(x, worldY)) == 0)
    {
      clearOtherPolySelections(polyGrabbed);
      selectLines(nullptr);
    }
    polyGrabbed->mouseDown(x, worldY, mods);
  }
  if (polyGrabbed != nullptr || lineGrabbed != nullptr)
  {
    std::vector<Note*> activeNotes;
    for (const auto& target : trackGestureTargets)
      if (isLine(target))
        for (auto* note : collectPitchMacroNotes(*target.project, true, target.frames))
          if (note->isSelected())
          {
            trackGestureNotes.push_back({note, target.project, note->getMidiNote(), note->getMidiNote()});
            if (target.project == project)
              activeNotes.push_back(note);
          }
    if (!activeNotes.empty())
      beginMacroCurvePreview(activeNotes);
  }
  syncTrackPreviewSelection();
}

// (the vocal tracks' selection is let go by selectLines)
void PianoRollComponent::clearOtherPolySelections(const PolyphonicNoteLayer* keep)
{
  if (polyphonicLayer.get() != keep)
    polyphonicLayer->clearSelection();
  for (auto& track : polyTracks)
    if (track.layer.get() != keep)
      track.layer->clearSelection();
}

bool PianoRollComponent::polyDragging() const
{
  return lineGrabbed != nullptr || polyphonicLayer->isDragging() ||
         std::any_of(polyTracks.begin(), polyTracks.end(), [](const auto& track) { return track.layer->isDragging(); });
}

void PianoRollComponent::polyMouseDrag(float worldX, float worldY, const juce::ModifierKeys& mods)
{
  dropDeadPolyTracks();
  const bool chordsActive = isPolyphonicActive(), held = polyGrabbed != nullptr || lineGrabbed != nullptr;
  const auto each = [&](PolyphonicNoteLayer& layer, double zero) {
    if (!held || polyGrabbed == &layer)
      layer.mouseDrag(worldX - static_cast<float>(zero * pixelsPerSecond), worldY, mods);
  };
  if (chordsActive)
    each(*polyphonicLayer, 0.0);
  for (auto& track : polyTracks)
    each(*track.layer, polyTrackZero(track));
  const auto alive = [&](const Project* owner) {
    return std::any_of(trackGestureTargets.begin(), trackGestureTargets.end(), [&](const auto& t) { return t.project == owner && isLine(t); });
  };
  if (held)
  {
    float by = 0.0f;
    double later = 0.0;
    if (polyGrabbed != nullptr)
    {
      by = polyGrabbed->getDraggedSemitones();
      later = polyGrabbed->getDraggedSeconds();
    }
    else
    {
      by = (polyPressed.y - worldY) / pixelsPerSemitone;
      if (snapToSemitoneDrag != mods.isAltDown())
        by = trackGestureSnap ? pitchEditor->getSnappedDragOffset(by, *trackGestureSnap) : std::round(by);
    }
    trackGestureBy = by;
    if (chordsActive && polyphonicLayer.get() != polyGrabbed)
      polyphonicLayer->previewSelectionMove(by, later);
    for (auto& track : polyTracks)
      if (track.layer.get() != polyGrabbed)
        track.layer->previewSelectionMove(by, later);
    for (auto& item : trackGestureNotes)
      if (alive(item.owner))
        item.note->setMidiNote(item.midi + by);
    if (!trackGestureNotes.empty())
      refreshJoinedNotes();
  }
  else
  {
    const auto corner = [&](float x, float y) {
      return juce::Point<float>(x + pianoKeysWidth - static_cast<float>(scrollX), y + getHeaderHeight() - static_cast<float>(scrollY));
    };
    const juce::Rectangle<float> box(corner(polyPressed.x, polyPressed.y), corner(worldX, worldY));
    bool lines = false;
    for (const auto& target : trackGestureTargets)
      if (isLine(target))
        for (auto* note : collectPitchMacroNotes(*target.project, true, target.frames))
        {
          lines = true;
          bool in = std::find(trackBoxInitialSelection.begin(), trackBoxInitialSelection.end(), note) != trackBoxInitialSelection.end();
          for (const auto& bounds : trackNoteBounds(*note, *target.project))
            in = in || box.intersects(bounds);
          note->setSelected(in);
        }
    if (lines)
      syncTrackPreviewSelection();
  }
  if (!polyTracks.empty())
    pinnedLayer = {};
}

void PianoRollComponent::polyMouseUp()
{
  dropDeadPolyTracks();
  const bool chordsActive = isPolyphonicActive();
  if (polyGrabbed == nullptr && lineGrabbed == nullptr)
  {
    if (chordsActive)
      polyphonicLayer->mouseUp();
    for (auto& track : polyTracks)
      track.layer->mouseUp();
  }
  else
  {
    const float by = polyGrabbed != nullptr ? polyGrabbed->getDraggedSemitones() : trackGestureBy;
    const double later = polyGrabbed != nullptr ? polyGrabbed->getDraggedSeconds() : 0.0;
    const bool moved = polyGrabbed != nullptr ? polyGrabbed->hasDragMoved() : std::abs(by) > 0.0001f;
    endMacroCurvePreview();
    polyStepOpen = true;
    if (polyGrabbed != nullptr)
      polyGrabbed->mouseUp();
    const auto follow = [&](PolyphonicNoteLayer& layer) {
      if (&layer == polyGrabbed)
        return;
      layer.endPreview();
      layer.moveSelection(by, later, "Move Notes");
    };
    if (chordsActive)
      follow(*polyphonicLayer);
    for (auto& track : polyTracks)
      follow(*track.layer);
    std::vector<TrackNoteEdit> edits;
    for (const auto& item : trackGestureNotes)
      if (std::any_of(trackGestureTargets.begin(), trackGestureTargets.end(), [&](const auto& t) { return t.project == item.owner && isLine(t); }))
      {
        TrackNoteEdit edit{item.note, item.owner, TrackNoteState::of(*item.note), TrackNoteState::of(*item.note)};
        edit.before.midi = item.midi;
        edits.push_back(edit);
      }
    commitTrackEdits(std::move(edits), trackGestureTargets, "Move Notes");
    closePolyStep();
    refreshLineHandles();
    if (!moved && !polyGrabbedAdditive)
    {
      clearOtherPolySelections(polyGrabbed); // a click takes the one note
      selectLines(lineGrabbed);
      syncTrackPreviewSelection();
    }
  }
  polyGrabbed = nullptr;
  lineGrabbed = nullptr;
  trackGestureBy = 0.0f;
  trackGestureNotes.clear();
  pinnedLayer = {};
}

// A chord of the lane changed with its notes: in every ticked take, by the chords that one plays there.
std::uint16_t PianoRollComponent::retuneChordIn(Project& owner, double zero, double startSeconds, double endSeconds, const polyphonic::Chord& to,
                                                int& moved, PolyphonicNoteLayer::Edits& after)
{
  const auto take = owner.getPolyphonicTake();
  after = owner.getPolyphonicEdits();
  if (take == nullptr || take->analysis == nullptr)
    return 0;
  std::vector<polyphonic::ChordSpan> spans;
  if (&owner == project)
    spans = chordLane->getDetectedChords(getChordGrid());
  else
  {
    const auto grid = getChordGrid();
    polyphonic::ChordOptions options;
    options.beatSeconds = grid.beatSeconds;
    options.gridOriginSeconds = grid.originProjectSeconds - zero;
    options.beatsPerBar = grid.beatsPerBar;
    spans = polyphonic::detectChords(polyphonic::chordNotes(*take->analysis, nullptr, &after), options,
                                     chordLane->bassLineFrom(projectToTimeline(zero)));
  }
  std::uint16_t missing = 0;
  // Each detected chord in the span maps its own tones to the new chord.
  for (const auto& span : spans)
  {
    const double s = std::max(startSeconds - zero, span.startSeconds);
    const double e = std::min(endSeconds - zero, span.endSeconds);
    if (!(e > s))
      continue;
    const auto r = polyphonic::retuneToChord(*take->analysis, after, s, e, span.chord, to);
    after = r.edits;
    moved += r.movedNotes;
    missing = static_cast<std::uint16_t>(missing | r.missing);
  }
  return missing;
}
