// The chord lane with a host that shares its chord track (ChordLink.h): its chords are edited here as in the host, by name only or
// with the notes, and a polyphonic take gives it the chords it plays.
#include "../Utils/Localization.h"
#include "ChordLink.h"
#include "Components/DarkLookAndFeel.h"
#include "PianoRollComponent.h"

#include <cmath>

namespace
{
constexpr double kSame = 1.0e-6;
}

std::pair<double, double> PianoRollComponent::chordSourceRange() const
{
  // the clip's own stretch of the song
  if (const auto *region = trackViewMode ? findActiveRegionPreview() : nullptr)
    return {region->startSeconds, region->endSeconds};
  if (project == nullptr)
    return {0.0, 0.0};
  return {projectToTimeline(0.0), projectToTimeline(project->getAudioData().getDuration())};
}

std::string PianoRollComponent::chordSource() const
{
  const auto *region = findActiveRegionPreview();
  return region != nullptr ? region->key.toStdString() : std::string("take");
}

std::vector<polyphonic::ChordSpan> PianoRollComponent::chordsToShare()
{
  const auto take = project->getPolyphonicTake();
  auto spans = chordlink::withoutGuesses(chordLane->getDetectedChords(getChordGrid()),
                                         polyphonic::chordNotes(*take->analysis, nullptr, &project->getPolyphonicEdits()));
  const auto [from, to] = chordSourceRange();
  std::vector<polyphonic::ChordSpan> out;
  for (auto &span : spans)
  {
    span.startSeconds = std::max(from, projectToTimeline(span.startSeconds));
    span.endSeconds = std::min(to, projectToTimeline(span.endSeconds));
    if (span.endSeconds > span.startSeconds + 0.02)
      out.push_back(span);
  }
  return chordlink::withoutOrnaments(std::move(out));
}

void PianoRollComponent::shareDetectedChords(bool chosen)
{
  if (!chordlink::isConnected() || !isPolyphonicActive() || project == nullptr || polyphonicLayer->isAssignmentMode())
    return;
  const auto take = project->getPolyphonicTake();
  if (take == nullptr || take->analysis == nullptr || take->restoring || (!shareChords && !chosen))
    return;
  const auto [from, to] = chordSourceRange();
  if (!(to > from))
    return;
  const auto source = chordSource();
  auto chords = chordsToShare();
  if (!chosen && source == sharedSource && chords == sharedChords)
    return;
  sharedSource = source;
  sharedChords = chords;
  if (!chords.empty())
    chordlink::send(chosen ? chordlink::chosen : chordlink::detected, from, to, chords, source);
}

void PianoRollComponent::chordsFromHost()
{
  chordLane->setLinked(chordlink::isConnected());
  if (!chordlink::isConnected())
  {
    setHostChords({});
    return;
  }
  setChordTrackHostOnly(false);
  setHostChords(chordlink::hostChords());
}

void PianoRollComponent::sendChordEdit(double from, double to, std::vector<polyphonic::ChordSpan> chords)
{
  chordlink::send(chordlink::edited, from, to, chords, chordSource());
}

// The host's chord at a project time, in timeline seconds.
std::optional<polyphonic::ChordSpan> PianoRollComponent::hostChordAt(double projectSeconds) const
{
  const double t = projectToTimeline(projectSeconds);
  for (const auto &span : chordlink::hostChords())
    if (t >= span.startSeconds - kSame && t < span.endSeconds - kSame)
      return span;
  return std::nullopt;
}

bool PianoRollComponent::hostLaneMouseDown(const juce::MouseEvent &e, double time)
{
  if (!chordLane->showsHostChords() || !chordlink::isConnected())
    return false;
  const auto here = hostChordAt(time);
  if (e.mods.isPopupMenu())
  {
    juce::PopupMenu menu;
    menu.setLookAndFeel(&DarkLookAndFeel::getInstance());
    menu.addItem(1, TR("chord_track.edit_name"), here.has_value());
    menu.addItem(2, TR("chord_track.delete"), here.has_value());
    if (isPolyphonicActive())
    {
      menu.addSeparator();
      menu.addItem(3, TR("chord_track.use_these"));
      menu.addItem(4, TR("chord_track.keep_shared"), true, shareChords);
    }
    juce::Component::SafePointer<PianoRollComponent> safeThis(this);
    menu.showMenuAsync(juce::PopupMenu::Options().withDeletionCheck(*this), [safeThis, here, time](int result) {
      if (safeThis == nullptr || result == 0)
        return;
      if (result == 1)
        safeThis->showChordEditor(time);
      else if (result == 2 && here)
        safeThis->sendChordEdit(here->startSeconds, here->endSeconds, {});
      else if (result == 3)
        safeThis->shareDetectedChords(true);
      else if (result == 4)
      {
        safeThis->shareChords = !safeThis->shareChords;
        safeThis->sharedSource.clear();
        if (safeThis->onShareChordsChanged)
          safeThis->onShareChordsChanged(safeThis->shareChords);
      }
    });
    return true;
  }
  if (!e.mods.isLeftButtonDown())
    return true;
  const auto hit = chordLaneHit(e.x);
  if (hit.kind == ChordLane::Hit::Kind::StartEdge || hit.kind == ChordLane::Hit::Kind::EndEdge)
  {
    const bool start = hit.kind == ChordLane::Hit::Kind::StartEdge;
    hostChordDrag = hostChordAt(hit.boundarySeconds + (start ? 0.001 : -0.001));
    hostChordDragStart = start;
    hostChordDragged = hostChordDrag;
    swallowGestureUntilMouseUp = !hostChordDrag.has_value();
  }
  else if (hit.kind == ChordLane::Hit::Kind::Name)
    showChordEditor(time);
  else if (hit.kind == ChordLane::Hit::Kind::Chord && here)
  {
    polyphonic::ChordSpan local = *here;
    local.startSeconds = timelineToProject(local.startSeconds);
    local.endSeconds = timelineToProject(local.endSeconds);
    if (const auto t = chordSplitTime(time, local))
    {
      auto first = *here, second = *here;
      first.endSeconds = second.startSeconds = projectToTimeline(*t);
      sendChordEdit(here->startSeconds, here->endSeconds, {first, second});
    }
  }
  else if (hit.kind == ChordLane::Hit::Kind::Boundary)
  {
    const auto before = hostChordAt(hit.boundarySeconds - 0.001), after = hostChordAt(hit.boundarySeconds + 0.001);
    if (before && after)
    {
      auto whole = *before;
      whole.endSeconds = after->endSeconds;
      sendChordEdit(whole.startSeconds, whole.endSeconds, {whole});
    }
  }
  return true;
}

void PianoRollComponent::dragHostChord(const juce::MouseEvent &e)
{
  if (!hostChordDrag)
    return;
  const float x = e.x - pianoKeysWidth + static_cast<float>(scrollX);
  const double t = projectToTimeline(snapDragTime(xToTime(x), e.mods));
  // as far as the chord beside it, and it keeps some length
  double low = 0.0, high = std::numeric_limits<double>::max();
  for (const auto &span : chordlink::hostChords())
  {
    if (span.endSeconds <= hostChordDrag->startSeconds + kSame)
      low = std::max(low, span.endSeconds);
    if (span.startSeconds >= hostChordDrag->endSeconds - kSame)
      high = std::min(high, span.startSeconds);
  }
  hostChordDragged = hostChordDrag;
  if (hostChordDragStart)
    hostChordDragged->startSeconds = std::min(hostChordDrag->endSeconds - 0.05, std::max(low, t));
  else
    hostChordDragged->endSeconds = std::max(hostChordDrag->startSeconds + 0.05, std::min(high, t));
  auto shown = chordlink::hostChords();
  for (auto &span : shown)
    if (span == *hostChordDrag)
      span = *hostChordDragged;
  chordLane->setHostChords(std::move(shown));
  repaint();
}

void PianoRollComponent::finishHostChordDrag()
{
  const auto was = std::exchange(hostChordDrag, std::nullopt), now = std::exchange(hostChordDragged, std::nullopt);
  if (was && now && *was != *now)
    sendChordEdit(std::min(was->startSeconds, now->startSeconds), std::max(was->endSeconds, now->endSeconds), {*now});
  else
    chordLane->setHostChords(chordlink::hostChords());
  repaint();
}

// Under the name being typed: only the name, or the notes with it.
void PianoRollComponent::showChordChoice(bool canMove)
{
  const bool shown = chordlink::isConnected() && chordLane->showsHostChords();
  const auto make = [this](std::unique_ptr<juce::TextButton> &button, const juce::String &text, const juce::String &tip, bool move) {
    if (button == nullptr)
    {
      button = std::make_unique<juce::TextButton>();
      button->setLookAndFeel(&DarkLookAndFeel::getInstance());
      button->setWantsKeyboardFocus(false); // the name keeps the keyboard, and stays open for the click
      button->setMouseClickGrabsKeyboardFocus(false);
      button->setColour(juce::TextButton::textColourOffId, juce::Colour(0xFFEFEFEFu));
      button->setColour(juce::TextButton::buttonColourId, juce::Colour(move ? 0xFF4A4A4Au : 0xFF6B57E0u));
      button->onClick = [this, move] { commitChordEditor(move); };
      addChildComponent(*button);
    }
    button->setButtonText(text);
    button->setTooltip(tip);
  };
  make(chordNameOnly, TR("chord_track.name_only"), TR("chord_track.name_only_tip"), false);
  make(chordMoveNotes, TR("chord_track.move_notes"), TR("chord_track.move_notes_tip"), true);
  chordMoveNotes->setEnabled(canMove);
  chordNameOnly->setVisible(shown);
  chordMoveNotes->setVisible(shown);
  layOutChordChoice();
}

void PianoRollComponent::layOutChordChoice()
{
  if (chordEditor == nullptr || chordNameOnly == nullptr)
    return;
  constexpr int width = 100, height = 24, gap = 4;
  const int right = pianoKeysWidth + getVisibleContentWidth();
  const int x = juce::jlimit(pianoKeysWidth + 2, juce::jmax(pianoKeysWidth + 2, right - 2 * width - gap), chordEditor->getX());
  chordNameOnly->setBounds(x, getHeaderHeight() + 2, width, height);
  chordMoveNotes->setBounds(x + width + gap, getHeaderHeight() + 2, width, height);
  chordNameOnly->toFront(false);
  chordMoveNotes->toFront(false);
}
