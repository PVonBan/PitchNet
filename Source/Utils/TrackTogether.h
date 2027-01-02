#pragma once

#include "CorrectionMacros.h"
#include "ScaleUtils.h"

#include <algorithm>
#include <cmath>
#include <vector>

/** The arithmetic of editing several tracks together: which notes sound with the lead's, and how parts are drawn to it. */
namespace TrackTogether
{
/** A note on the song's timeline. */
struct Sung
{
    double start = 0.0, end = 0.0; // seconds
    float midi = 0.0f;
};

/** The index of the lead's note a part's note sounds with: the one it shares most time with, at least a third of the shorter of
 *  the two; -1 when there is none. */
inline int leadOf(const Sung& note, const std::vector<Sung>& lead)
{
    int best = -1;
    double most = 0.0;
    for (size_t i = 0; i < lead.size(); ++i)
    {
        const double shared = std::min(note.end, lead[i].end) - std::max(note.start, lead[i].start);
        const double shorter = std::min(note.end - note.start, lead[i].end - lead[i].start);
        if (shared > most && shared * 3.0 >= shorter)
        {
            most = shared;
            best = static_cast<int>(i);
        }
    }
    return best;
}

/** A part's pitch drawn to the lead's tuning by `amount` (0..1): the interval between them comes to whole semitones, so a double
 *  lands on the lead, and a harmony or an octave keeps its place. */
inline float tunedToLead(float midi, float lead, float amount)
{
    return midi + amount * (lead + std::round(midi - lead) - midi);
}

/** Where a note goes when the lead moves by `by` semitones: the same way, and to a note of the scale when `mode` has one (each keeps
 *  how far it was sung from it). */
inline float following(float midi, float by, ScaleMode mode, int root, int referenceHz)
{
    if (mode == ScaleMode::None || mode == ScaleMode::Chromatic || root < 0)
        return midi + by;
    const float close = ScaleUtils::snapMidiToSemitone(midi, referenceHz);
    return ScaleUtils::snapMidiToScale(close + by, mode, root, referenceHz) + midi - close;
}

/** The nearest of `places` within `reach` of `at`; `at` itself when there is none. */
inline double nearest(const std::vector<double>& places, double at, double reach)
{
    double best = at, away = reach;
    for (double p : places)
        if (std::abs(p - at) <= away)
        {
            away = std::abs(p - at);
            best = p;
        }
    return best;
}

/** A part's notes drawn to the lead's starts and ends by `amount` (0..1), frames. Starts as the timing macro places them; an end that
 *  the next note doesn't follow at once goes to the lead's end. What is more than `reach` frames off was sung so on purpose. */
inline std::vector<CorrectionMacros::Span> timedToLead(const std::vector<CorrectionMacros::Span>& spans,
                                                       const std::vector<double>& starts, const std::vector<double>& ends,
                                                       double amount, double reach, int numFrames, int least = 4)
{
    std::vector<double> move;
    for (const auto& span : spans)
        move.push_back((nearest(starts, span.start, reach) - span.start) * amount);
    auto out = CorrectionMacros::quantizeSpans(spans, move, numFrames, least);
    for (size_t i = 0; i < out.size(); ++i)
    {
        const bool last = i + 1 == out.size();
        if (!spans[i].moves || (!last && spans[i + 1].start <= spans[i].end))
            continue;
        const double to = nearest(ends, spans[i].end, reach);
        if (to == spans[i].end)
            continue;
        const int wanted = static_cast<int>(std::lround(spans[i].end + (to - spans[i].end) * amount));
        const int room = last ? std::max(out[i].end, numFrames - spans[i].tail)
                              : out[i + 1].start - std::min(spans[i + 1].start - spans[i].end, spans[i].tail + spans[i + 1].lead + 1);
        const int shortest = out[i].start + std::max(1, std::min(least, spans[i].end - spans[i].start));
        out[i].end = std::max(shortest, std::min(wanted, std::max(room, shortest)));
    }
    return out;
}
} // namespace TrackTogether
