// Several tracks edited together: the ticked tracks' notes moved, corrected, leveled and timed with the active track's, parts
// that follow the lead, and parts drawn to its tuning and timing.
#include "../Utils/PitchCurveProcessor.h"
#include "../Utils/PitchMacroScope.h"
#include "../Utils/TrackTogether.h"
#include "../Undo/GainEditAction.h"
#include "../Undo/TimingAction.h"
#include "../Undo/TracksAction.h"
#include "PianoRollComponent.h"

#include <map>

namespace
{
bool anySelected(const std::vector<TrackPitchMacroTarget>& targets)
{
  for (const auto& target : targets)
    if (target.project != nullptr && !target.project->isPolyphonic() && (!target.isValid || target.isValid()))
      for (const auto& note : target.project->getNotes())
        if (!note.isRest() && note.isSelected())
          return true;
  return false;
}

TrackTogether::Sung sung(const Note& note, const TrackPitchMacroTarget& target)
{
  return {framesToSeconds(note.getStartFrame()) + target.hostOffsetSeconds,
          framesToSeconds(note.getEndFrame()) + target.hostOffsetSeconds, note.getAdjustedMidiNote()};
}
} // namespace

bool PianoRollComponent::hasJoinedTargets(const std::vector<TrackPitchMacroTarget>& targets)
{
  return std::any_of(targets.begin(), targets.end(), [](const auto& target) { return target.joined; });
}

std::vector<TrackPitchMacroTarget> PianoRollComponent::joinedEditTargets() const
{
  if (!trackViewMode || !getTrackEditTargets || project == nullptr)
    return {};
  auto targets = getTrackEditTargets();
  return hasJoinedTargets(targets) ? targets : std::vector<TrackPitchMacroTarget>{};
}

std::vector<Note*> PianoRollComponent::notesInOrder(Project& owner)
{
  std::vector<Note*> notes;
  for (auto& note : owner.getNotes())
    if (!note.isRest())
      notes.push_back(&note);
  std::stable_sort(notes.begin(), notes.end(),
                   [](const Note* a, const Note* b) { return a->getStartFrame() < b->getStartFrame(); });
  return notes;
}

std::vector<CorrectionMacros::Span> PianoRollComponent::timingSpans(const Project& owner, const std::vector<Note*>& notes,
                                                                    bool selectedOnly)
{
  std::vector<CorrectionMacros::Span> spans;
  for (const auto* note : notes)
  {
    CorrectionMacros::Span span{note->getStartFrame(), note->getEndFrame(), !selectedOnly || note->isSelected(), 0, 0};
    const auto region = timingRegions::getSourceRegion(owner, *note);
    if (timingRegions::isFirstNote(owner, *note))
      span.lead = std::max(0, note->getSrcStartFrame() - region.start);
    if (timingRegions::isLastNote(owner, *note))
      span.tail = std::max(0, region.end - note->getSrcEndFrame());
    spans.push_back(span);
  }
  return spans;
}

float PianoRollComponent::followingMidi(float midi, float by) const
{
  const bool inKey = pitchEditor->getDragSnapMode() == DragSnapMode::Scale && project != nullptr;
  return TrackTogether::following(midi, by, inKey ? project->getPreferredScaleMode() : ScaleMode::None,
                                  inKey ? project->getScaleRootNote() : -1, pitchReferenceHz);
}

// With "Others follow": what the other ticked tracks sing with the active track's notes in `notes`.
void PianoRollComponent::addFollowers(const std::vector<TrackPitchMacroTarget>& targets,
                                      std::vector<TrackGestureNote>& notes) const
{
  if (!othersFollow)
    return;
  std::vector<TrackTogether::Sung> moved, lead;
  for (const auto& target : targets)
    if (!target.joined && isLine(target))
      for (const auto& note : target.project->getNotes())
        if (!note.isRest())
        {
          // (a part's note goes with the lead's note it sings with most, and only with that one)
          lead.push_back(sung(note, target));
          const bool moves = std::any_of(notes.begin(), notes.end(), [&](const auto& item) { return item.note == &note; });
          moved.push_back(moves ? lead.back() : TrackTogether::Sung{0.0, -1.0, 0.0f});
        }
  for (const auto& target : targets)
    if (target.joined && isLine(target))
      for (auto* note : collectPitchMacroNotes(*target.project, true, target.frames))
      {
        if (std::any_of(notes.begin(), notes.end(), [&](const auto& item) { return item.note == note; }))
          continue;
        const int with = TrackTogether::leadOf(sung(*note, target), lead);
        if (with >= 0 && moved[static_cast<size_t>(with)].end >= 0.0)
          notes.push_back({note, target.project, note->getMidiNote(), note->getMidiNote(), true});
      }
}

void PianoRollComponent::commitTrackEdits(std::vector<TrackNoteEdit> edits, const std::vector<TrackPitchMacroTarget>& targets,
                                          const juce::String& name)
{
  auto safe = juce::Component::SafePointer<PianoRollComponent>(this);
  std::vector<TracksAction::Part> parts;
  for (const auto& target : targets)
  {
    std::vector<TrackNoteEdit> mine;
    for (const auto& edit : edits)
      if (edit.owner == target.project && (std::abs(edit.before.midi - edit.after.midi) > 0.0001f ||
                                           edit.before.start != edit.after.start || edit.before.end != edit.after.end))
        mine.push_back(edit);
    if (mine.empty())
      continue;
    parts.push_back({target.isValid, [safe, mine, target](bool redo) {
      if (!safe)
        return;
      auto& owner = *target.project;
      int first = std::numeric_limits<int>::max(), last = -1;
      std::vector<NoteTimingState> places;
      for (const auto& edit : mine)
      {
        auto* note = edit.note.get(owner);
        if (note == nullptr)
          continue;
        const auto& to = redo ? edit.after : edit.before;
        places.push_back({note, to.start, to.end});
        if (std::abs(edit.before.midi - edit.after.midi) <= 0.0001f)
          continue;
        note->setMidiNote(to.midi);
        note->markDirty();
        note->markSynthDirty();
        first = std::min(first, std::min(note->getStartFrame(), to.start));
        last = std::max(last, std::max(note->getEndFrame(), to.end));
      }
      applyNoteTimingStates(owner, places); // (marks what it moves; does the base pitch for all)
      if (last >= first)
        owner.markNoteEditDirtyRange(first, last);
      owner.setModified(true);
      safe->invalidateBasePitchCache();
      if (&owner == safe->project)
      {
        if (safe->onPitchEdited) safe->onPitchEdited();
        if (safe->onPitchEditFinished) safe->onPitchEditFinished();
      }
      else
      {
        if (target.onChanged)
          target.onChanged(true);
        if (safe)
          safe->refreshJoinedNotes(); // (drawn from copies: an undone move showed until the next refresh)
      }
      if (safe)
        safe->repaint();
    }});
  }
  commitParts(std::move(parts), name);
}

void PianoRollComponent::commitParts(std::vector<TracksAction::Part> parts, const juce::String& name)
{
  if (parts.empty())
    return;
  if (polyStepOpen)
  {
    for (auto& part : parts)
      lineStep.push_back(std::move(part));
    if (polyStepName.isEmpty())
      polyStepName = name;
    return;
  }
  auto action = std::make_unique<TracksAction>(std::move(parts), name);
  action->redo();
  if (undoManager)
    undoManager->addAction(std::move(action));
}

bool PianoRollComponent::anyTrackSelection() const
{
  return (isPolyphonicActive() && !polyphonicLayer->getSelection().empty()) || anyPolyTrackSelection() || anySelected(joinedEditTargets());
}

bool PianoRollComponent::nudgeTracksTogether(float semitones)
{
  const auto targets = joinedEditTargets();
  if (targets.empty())
    return false;
  std::vector<TrackGestureNote> notes;
  for (const auto& target : targets)
    if (isLine(target))
      for (auto* note : collectPitchMacroNotes(*target.project, true, target.frames))
        if (note->isSelected())
          notes.push_back({note, target.project, note->getMidiNote(), note->getMidiNote()});
  addFollowers(targets, notes);
  syncPolyTracks();
  if (!anyPolyTrackSelection() && std::none_of(notes.begin(), notes.end(), [&](const auto& item) { return item.owner != project; }))
    return false; // this clip's alone: as ever
  std::vector<TrackNoteEdit> edits;
  for (const auto& item : notes)
  {
    const auto before = TrackNoteState::of(*item.note);
    auto after = before;
    const float offset = item.note->getPitchOffset();
    after.midi = juce::jlimit(static_cast<float>(MIN_MIDI_NOTE), static_cast<float>(MAX_MIDI_NOTE),
                              (item.follows ? followingMidi(item.midi, semitones) : item.midi + semitones) + offset) - offset;
    edits.push_back({item.note, item.owner, before, after});
  }
  forPolyphonicTracks([semitones](PolyphonicNoteLayer& layer, double) { layer.shiftSelectionSemitones(semitones, "Transpose Notes"); },
                      [&] { commitTrackEdits(std::move(edits), targets, "Nudge Note Pitch"); });
  updatePitchToolHandlesFromSelection();
  updatePreviewButtonBounds();
  return true;
}

bool PianoRollComponent::quantizeTracksTogether(float amount, const TimeGrid& grid)
{
  const auto targets = joinedEditTargets();
  if (targets.empty())
    return false;
  const bool selected = anyTrackSelection();
  std::vector<TrackNoteEdit> edits;
  for (const auto& target : targets)
    if (isLine(target))
      for (const auto& state : quantizedTiming(*target.project, selected, timelineToProject(target.hostOffsetSeconds), amount, grid))
      {
        const auto before = TrackNoteState::of(*state.note);
        edits.push_back({state.note, target.project, before, {before.midi, state.startFrame, state.endFrame}});
      }
  commitTrackEdits(std::move(edits), targets, "Quantize Time");
  repaint();
  return true;
}

bool PianoRollComponent::levelTracksTogether(float quietUp, float loudDown)
{
  const auto targets = joinedEditTargets();
  if (targets.empty())
    return false;
  const bool selected = anyTrackSelection();
  auto safe = juce::Component::SafePointer<PianoRollComponent>(this);
  std::vector<TracksAction::Part> parts;
  for (const auto& target : targets)
  {
    if (!isLine(target))
      continue;
    auto notes = collectPitchMacroNotes(*target.project, true, target.frames);
    if (selected)
      notes.erase(std::remove_if(notes.begin(), notes.end(), [](const Note* note) { return !note->isSelected(); }), notes.end());
    std::vector<float> before, balances;
    for (const auto* note : notes)
    {
      before.push_back(note->getVolumeDb());
      balances.push_back(note->getSibilantBalance());
    }
    const auto after = leveledVolumes(*target.project, notes, before, quietUp, loudDown);
    if (notes.empty() || after == before)
      continue;
    const auto changed = [safe, target] {
      if (!safe)
        return;
      if (target.project == safe->project)
        safe->pitchToolController->onAmplitudeEdited();
      else if (target.onAudioChanged)
        target.onAudioChanged();
    };
    std::shared_ptr<UndoableAction> gains =
        gainedit::noteGains(*target.project, notes, before, after, balances, balances, changed, "Level Notes");
    parts.push_back({target.isValid, [gains](bool redo) { redo ? gains->redo() : gains->undo(); }});
  }
  commitParts(std::move(parts), "Level Notes");
  return true;
}

std::vector<PianoRollComponent::TrackNoteEdit>
PianoRollComponent::matchedToLead(const std::vector<TrackPitchMacroTarget>& targets, float tuning, float timing) const
{
  std::vector<TrackTogether::Sung> lead;
  std::vector<TrackPitchMacroTarget> others;
  for (const auto& target : targets)
    if (isLine(target))
    {
      if (target.joined)
        others.push_back(target);
      else
        for (const auto* note : notesInOrder(*target.project))
          lead.push_back(sung(*note, target));
    }
  const bool selected = anySelected(others);
  const double perSecond = static_cast<double>(SAMPLE_RATE) / HOP_SIZE;
  std::vector<TrackNoteEdit> edits;
  for (const auto& target : others)
  {
    const auto notes = notesInOrder(*target.project);
    std::vector<double> starts, ends; // the lead's, in this clip's frames
    for (const auto& note : lead)
    {
      starts.push_back((note.start - target.hostOffsetSeconds) * perSecond);
      ends.push_back((note.end - target.hostOffsetSeconds) * perSecond);
    }
    // (0.15 s: further off, a part was written to come in by itself)
    const auto placed = TrackTogether::timedToLead(timingSpans(*target.project, notes, selected), starts, ends, timing / 100.0,
                                                   0.15 * perSecond, target.project->getAudioData().getNumFrames());
    for (size_t i = 0; i < notes.size(); ++i)
    {
      const auto before = TrackNoteState::of(*notes[i]);
      TrackNoteState after{before.midi, placed[i].start, placed[i].end};
      const auto here = sung(*notes[i], target);
      if (!selected || notes[i]->isSelected())
        if (const int with = TrackTogether::leadOf(here, lead); with >= 0)
          after.midi += TrackTogether::tunedToLead(here.midi, lead[static_cast<size_t>(with)].midi, tuning / 100.0f) - here.midi;
      edits.push_back({notes[i], target.project, before, after});
    }
  }
  return edits;
}

void PianoRollComponent::previewMatchToLead(float tuning, float timing)
{
  refreshJoinedNotes();
  if (!regionPreviews)
    return;
  // Drawn on the copies the ticked tracks are shown from; their notes wait for OK.
  std::map<std::tuple<const Project*, int, int>, TrackNoteState> places;
  for (const auto& edit : matchedToLead(joinedEditTargets(), tuning, timing))
    places[{edit.owner, edit.before.start, edit.before.end}] = edit.after;
  for (const auto& region : *regionPreviews)
    if (region.joined && region.project && region.sourceProject)
      for (auto& copy : region.project->getNotes())
        if (const auto at = places.find({region.sourceProject, copy.getStartFrame() + region.sourceFirstFrame,
                                         copy.getEndFrame() + region.sourceFirstFrame}); at != places.end())
        {
          copy.setMidiNote(at->second.midi);
          copy.setTimingPreviewStartFrame(static_cast<float>(at->second.start - region.sourceFirstFrame));
          copy.setTimingPreviewEndFrame(static_cast<float>(at->second.end - region.sourceFirstFrame));
        }
  pinnedLayer = {};
  repaint();
}

void PianoRollComponent::finishMatchToLead(bool accepted, float tuning, float timing)
{
  refreshJoinedNotes();
  if (!accepted || (tuning <= 0.0f && timing <= 0.0f))
    return;
  const auto targets = joinedEditTargets();
  commitTrackEdits(matchedToLead(targets, tuning, timing), targets, "Match to Lead");
}

void PianoRollComponent::selectAllTogether()
{
  auto targets = joinedEditTargets();
  if (targets.empty())
    return;
  for (const auto& target : targets)
    if (isLine(target))
      for (auto* note : collectPitchMacroNotes(*target.project, true, target.frames))
        note->setSelected(true);
  syncPolyTracks();
  for (auto& track : polyTracks)
    track.layer->selectAll();
  trackGestureTargets = std::move(targets);
  syncTrackPreviewSelection();
}

void PianoRollComponent::refreshJoinedNotes()
{
  if (!regionPreviews)
    return;
  bool any = false;
  for (const auto& region : *regionPreviews)
  {
    if (!region.joined || !region.project || !region.sourceProject)
      continue;
    any = true;
    std::map<std::pair<int, int>, const Note*> notes;
    for (const auto& note : region.sourceProject->getNotes())
      notes[{note.getStartFrame(), note.getEndFrame()}] = &note;
    for (auto& copy : region.project->getNotes())
    {
      copy.clearTimingPreview();
      if (const auto note = notes.find({copy.getStartFrame() + region.sourceFirstFrame,
                                        copy.getEndFrame() + region.sourceFirstFrame}); note != notes.end())
      {
        copy.setMidiNote(note->second->getMidiNote());
        copy.setSelected(note->second->isSelected());
      }
    }
  }
  if (!any)
    return;
  pinnedLayer = {};
  repaint();
}
