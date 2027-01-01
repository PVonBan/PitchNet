// The selected vocal notes' values, shown and typed in the toolbar (PolyphonicSelectionBar), as a polyphonic take's are.
#include "../Undo/AmplitudeAction.h"
#include "../Undo/NoteStateAction.h"
#include "../Utils/ScaleUtils.h"
#include "PianoRollComponent.h"

#include <cmath>
#include <limits>

namespace
{
std::vector<Note *> sungNotes(const Project *project)
{
  std::vector<Note *> notes;
  if (project != nullptr)
    for (auto *note : project->getSelectedNotes())
      if (note != nullptr && !note->isRest())
        notes.push_back(note);
  return notes;
}
} // namespace

PolyphonicSelectionBar::State PianoRollComponent::getVocalSelectionValues() const
{
  PolyphonicSelectionBar::State state;
  state.vocal = true;
  if (project == nullptr)
    return state;
  state.referenceHz = project->getPitchReferenceHz();
  const float offset = ScaleUtils::getReferenceOffsetSemitones(state.referenceHz);
  const auto nearestAndCents = [offset](float midi) {
    const int total = static_cast<int>(std::lround((midi - offset) * 100.0f));
    const int nearest = static_cast<int>(std::floor((total + 50) / 100.0));
    return std::pair<int, int>{nearest, total - nearest * 100};
  };
  constexpr float differ = std::numeric_limits<float>::quiet_NaN();
  for (const auto *note : sungNotes(project))
  {
    const float midi = note->getAdjustedMidiNote();
    if (!state.hasSelection)
    {
      state.hasSelection = true;
      state.midi = midi;
      state.levelDb = note->getVolumeDb();
      state.formant = note->getFormantShift();
      continue;
    }
    const auto first = nearestAndCents(state.midi), here = nearestAndCents(midi);
    state.notesDiffer = state.notesDiffer || here.first != first.first;
    state.centsDiffer = state.centsDiffer || here.second != first.second;
    if (std::abs(*state.levelDb - note->getVolumeDb()) > 0.05f)
      state.levelDb = differ;
    if (std::abs(*state.formant - note->getFormantShift()) > 0.05f)
      state.formant = differ;
  }
  return state;
}

void PianoRollComponent::setSelectedVocalLevel(float gainDb)
{
  const auto notes = sungNotes(project);
  std::vector<float> before;
  for (const auto *note : notes)
    before.push_back(note->getVolumeDb());
  const std::vector<float> after(notes.size(), juce::jlimit(-60.0f, 24.0f, gainDb));
  if (notes.empty() || before == after)
    return;
  auto action = std::make_unique<AmplitudeAction>(*project, notes, before, after, onAmplitudeEdited);
  action->redo();
  if (undoManager != nullptr)
    undoManager->addAction(std::move(action));
  invalidateWaveformCache();
  updatePitchToolHandlesFromSelection();
  repaint();
}

void PianoRollComponent::setSelectedVocalFormant(float semitones)
{
  std::vector<NoteStateAction::Change> changes;
  bool changed = false;
  for (auto *note : sungNotes(project))
  {
    auto after = NoteState::capture(*note);
    changed = changed || std::abs(after.formant - semitones) > 0.0005f;
    after.formant = juce::jlimit(-12.0f, 12.0f, semitones);
    changes.push_back({note, after});
  }
  if (!changed)
    return;
  auto action = std::make_unique<NoteStateAction>(*project, changes, "Change Formant");
  action->redo();
  if (undoManager != nullptr)
    undoManager->addAction(std::move(action));
  invalidateBasePitchCache();
  updatePitchToolHandlesFromSelection();
  updatePreviewButtonBounds();
  if (onPitchEdited)
    onPitchEdited();
  if (onPitchEditFinished)
    onPitchEditFinished();
  repaint();
}
