#pragma once

#include "../Audio/Polyphonic/PolyChords.h"
#include "../Utils/Constants.h"
#include "PolyphonicTake.h"
#include "Project.h"

#include <algorithm>
#include <utility>
#include <vector>

/**
 * A bass track beside the one being edited, as evidence for its chords (PolyChords.h, `bassLine`): a clip's notes with their edits, whichever
 * way it was analysed, and whether a track's notes are a bass's at all.
 */
namespace bassline
{
constexpr float kLowestTop = 47.0f; // a bass plays below B2 more than half of the time; a man's voice seldom does
constexpr double kLeastSeconds = 2.0;

/** The clip's notes, in the clip's own time. Drum hits, rests and muted notes are none. */
inline std::vector<polyphonic::ChordNote> notesOf(const Project &project)
{
  auto take = project.isPolyphonic() ? project.getPolyphonicTake() : nullptr;
  if (const auto pending = project.getPendingPolyphonicRestore(); take == nullptr && pending != nullptr)
  {
    int numSamples = 0;
    for (const auto &note : pending->notes)
      numSamples = std::max(numSamples, (note.endFrame + 1) * pending->params.hop);
    take = makeRestoringTake(*pending, numSamples);
  }
  if (take != nullptr)
  {
    if (take->analysis == nullptr || take->analysis->params.detectionMode == polyphonic::DetectionMode::Percussive)
      return {};
    return polyphonic::chordNotes(*take->analysis, nullptr, &project.getPolyphonicEdits());
  }
  std::vector<polyphonic::ChordNote> out;
  if (!project.isPolyphonic())
    for (const auto &note : project.getNotes())
    {
      if (note.isRest() || note.getEndFrame() <= note.getStartFrame())
        continue;
      polyphonic::ChordNote n;
      n.startSeconds = framesToSeconds(note.getStartFrame());
      n.endSeconds = framesToSeconds(note.getEndFrame());
      n.midi = note.getAdjustedMidiNote();
      out.push_back(std::move(n));
    }
  return out;
}

/** The pitch a line is below for half of its time. */
inline float middle(const std::vector<polyphonic::ChordNote> &notes)
{
  std::vector<std::pair<float, double>> by;
  double all = 0.0;
  for (const auto &n : notes)
    if (n.endSeconds > n.startSeconds)
    {
      by.emplace_back(n.midi, n.endSeconds - n.startSeconds);
      all += n.endSeconds - n.startSeconds;
    }
  std::sort(by.begin(), by.end());
  double sum = 0.0;
  for (const auto &[midi, seconds] : by)
    if ((sum += seconds) >= 0.5 * all)
      return midi;
  return 127.0f;
}

inline bool isBass(const std::vector<polyphonic::ChordNote> &notes)
{
  double all = 0.0;
  for (const auto &n : notes)
    all += std::max(0.0, n.endSeconds - n.startSeconds);
  return all >= kLeastSeconds && middle(notes) < kLowestTop;
}

/** Whether two lines are the same notes. */
inline bool same(const std::vector<polyphonic::ChordNote> &a, const std::vector<polyphonic::ChordNote> &b)
{
  return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const auto &x, const auto &y)
                    { return x.startSeconds == y.startSeconds && x.endSeconds == y.endSeconds && x.midi == y.midi && x.gain == y.gain; });
}

/** A clip's notes where they sound in the song: only its own stretch [from, from + length) of the recording, which starts at `at`. */
inline void place(std::vector<polyphonic::ChordNote> notes, double from, double length, double at, double speed, std::vector<polyphonic::ChordNote> &out)
{
  for (auto &n : notes)
  {
    const double a = std::max(n.startSeconds, from), b = std::min(n.endSeconds, from + length);
    if (!(b > a))
      continue;
    if (a > n.startSeconds && n.levelStepSeconds > 0.0 && !n.levels.empty())
      n.levels.erase(n.levels.begin(), n.levels.begin() + std::min(static_cast<std::ptrdiff_t>((a - n.startSeconds) / n.levelStepSeconds),
                                                                   static_cast<std::ptrdiff_t>(n.levels.size()) - 1));
    n.levelStepSeconds *= speed;
    n.startSeconds = at + (a - from) * speed;
    n.endSeconds = at + (b - from) * speed;
    out.push_back(std::move(n));
  }
}
} // namespace bassline
