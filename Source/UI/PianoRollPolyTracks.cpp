// Several chord tracks edited together: each ticked polyphonic clip has a note layer of its own on the canvas, and a command, a
// macro, a drag or a changed chord reaches all of them as one undo step.
#include "../Undo/PolyphonicEditAction.h"
#include "../Undo/TracksAction.h"
#include "../Utils/Localization.h"
#include "PianoRollComponent.h"

double PianoRollComponent::polyTrackZero(const PolyTrack& track) const { return timelineToProject(track.target.hostOffsetSeconds); }

bool PianoRollComponent::syncPolyTracks()
{
  std::vector<PolyTrack> now;
  if (trackViewMode && getTrackEditTargets && isPolyphonicActive() && !polyphonicLayer->isAssignmentMode())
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
  polyStep.clear();
  if (edits.empty())
    return;
  juce::Component::SafePointer<PianoRollComponent> safe(this);
  if (edits.size() == 1 && edits.front().owner == project)
  {
    // the track on the canvas alone: as ever
    if (undoManager)
      undoManager->addAction(std::make_unique<PolyphonicEditAction>(*project, edits.front().before, edits.front().after, polyStepName, [safe] {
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
  std::vector<TracksAction::Part> parts;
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
  auto action = std::make_unique<TracksAction>(std::move(parts), polyStepName);
  action->redo();
  if (undoManager)
    undoManager->addAction(std::move(action));
}

void PianoRollComponent::forPolyphonicTracks(const std::function<void(PolyphonicNoteLayer&, double)>& f)
{
  syncPolyTracks();
  // Selected notes anywhere: a take without any is left alone (to one take on its own, none selected means all).
  bool selected = !polyphonicLayer->getSelection().empty();
  for (const auto& track : polyTracks)
    selected = selected || !track.layer->getSelection().empty();
  polyStepOpen = true;
  if (!selected || !polyphonicLayer->getSelection().empty())
    f(*polyphonicLayer, 0.0);
  for (auto& track : polyTracks)
    if (!selected || !track.layer->getSelection().empty())
      f(*track.layer, polyTrackZero(track));
  closePolyStep();
  if (!polyTracks.empty())
    pinnedLayer = {};
  repaint();
}

bool PianoRollComponent::anyPolyphonicSelection()
{
  syncPolyTracks();
  return !polyphonicLayer->getSelection().empty() ||
         std::any_of(polyTracks.begin(), polyTracks.end(), [](const auto& track) { return !track.layer->getSelection().empty(); });
}

void PianoRollComponent::selectAllPolyphonicNotes()
{
  flushPendingAccessibilityCommit();
  syncPolyTracks();
  polyphonicLayer->selectAll();
  for (auto& track : polyTracks)
    track.layer->selectAll();
  pinnedLayer = {};
  repaint();
}

// ---- the pointer: a note is dragged in its own take, the selected notes of the others follow its pitch; a box takes from all ----

void PianoRollComponent::polyMouseDown(float worldX, float worldY, const juce::ModifierKeys& mods)
{
  polyGrabbed = nullptr;
  if (!syncPolyTracks())
  {
    polyphonicLayer->mouseDown(worldX, worldY, mods);
    return;
  }
  const auto localX = [&](const PolyTrack& track) { return worldX - static_cast<float>(polyTrackZero(track) * pixelsPerSecond); };
  // (where notes lie on one another, the active track's is meant)
  const bool additive = mods.isShiftDown() || mods.isCommandDown();
  PolyTrack* other = nullptr;
  if (polyphonicLayer->noteAt(worldX, worldY) != -1 || (!additive && polyphonicLayer->isOverStretchEdge(worldX, worldY)))
    polyGrabbed = polyphonicLayer.get();
  else
    for (auto& track : polyTracks)
      if (track.layer->noteAt(localX(track), worldY) != -1)
      {
        polyGrabbed = track.layer.get();
        other = &track;
        break;
      }
  if (polyGrabbed == nullptr)
  {
    polyphonicLayer->mouseDown(worldX, worldY, mods);
    for (auto& track : polyTracks)
      track.layer->mouseDown(localX(track), worldY, mods);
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
      clearOtherPolySelections(polyGrabbed);
    polyGrabbed->mouseDown(x, worldY, mods);
  }
  polyGrabbedAdditive = additive;
  pinnedLayer = {};
}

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
  return polyphonicLayer->isDragging() ||
         std::any_of(polyTracks.begin(), polyTracks.end(), [](const auto& track) { return track.layer->isDragging(); });
}

void PianoRollComponent::polyMouseDrag(float worldX, float worldY, const juce::ModifierKeys& mods)
{
  dropDeadPolyTracks();
  const auto each = [&](PolyphonicNoteLayer& layer, double zero) {
    if (polyGrabbed == nullptr || polyGrabbed == &layer)
      layer.mouseDrag(worldX - static_cast<float>(zero * pixelsPerSecond), worldY, mods);
  };
  each(*polyphonicLayer, 0.0);
  for (auto& track : polyTracks)
    each(*track.layer, polyTrackZero(track));
  if (polyTracks.empty())
    return;
  if (polyGrabbed != nullptr)
  {
    const float by = polyGrabbed->getDraggedSemitones();
    if (polyphonicLayer.get() != polyGrabbed)
      polyphonicLayer->previewSelectionShift(by);
    for (auto& track : polyTracks)
      if (track.layer.get() != polyGrabbed)
        track.layer->previewSelectionShift(by);
  }
  pinnedLayer = {};
}

void PianoRollComponent::polyMouseUp()
{
  dropDeadPolyTracks();
  if (polyTracks.empty() || polyGrabbed == nullptr)
  {
    polyphonicLayer->mouseUp();
    for (auto& track : polyTracks)
      track.layer->mouseUp();
  }
  else
  {
    const float by = polyGrabbed->getDraggedSemitones();
    const bool moved = polyGrabbed->hasDragMoved();
    polyStepOpen = true;
    polyGrabbed->mouseUp();
    const auto follow = [&](PolyphonicNoteLayer& layer) {
      if (&layer == polyGrabbed)
        return;
      layer.endPreview();
      layer.shiftSelectionSemitones(by, "Move Notes");
    };
    follow(*polyphonicLayer);
    for (auto& track : polyTracks)
      follow(*track.layer);
    closePolyStep();
    if (!moved && !polyGrabbedAdditive)
      clearOtherPolySelections(polyGrabbed); // a click takes the one note
  }
  polyGrabbed = nullptr;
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
    spans = polyphonic::detectChords(polyphonic::chordNotes(*take->analysis, nullptr, &after), options);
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
