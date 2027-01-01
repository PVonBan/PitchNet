#include "ChordLink.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(_WIN32)
#define PITCHNET_EXPORT extern "C" __declspec(dllexport)
#else
#define PITCHNET_EXPORT extern "C" __attribute__((visibility("default"), used))
#endif

extern "C"
{
/** A chord as it crosses: root and bass as pitch classes (C 0), bit i of intervals the tone i semitones over the root. */
struct PitchNetChord
{
    double start, end;
    int root, bass;
    unsigned intervals; // (bit 12: a doubtful reading; hosts from before it look at the twelve tones only)
    char name[28]; // "D/F#"
};
typedef void (*PitchNetChordsChanged)(void* context, int kind, double from, double to, const PitchNetChord* chords, int count,
                                      const char* source);
}

namespace
{
constexpr unsigned kDoubtful = 1u << 12;
PitchNetChordsChanged toHost = nullptr;
void* hostContext = nullptr;

std::vector<polyphonic::ChordSpan>& chords()
{
    static std::vector<polyphonic::ChordSpan> list;
    return list;
}

std::vector<chordlink::Listener*>& listeners()
{
    static std::vector<chordlink::Listener*> list;
    return list;
}

void tell()
{
    const auto all = listeners();
    for (auto* one : all)
        if (std::find(listeners().begin(), listeners().end(), one) != listeners().end() && one->changed)
            one->changed();
}
} // namespace

/** The host asks to share its chord track (null: no longer). */
PITCHNET_EXPORT void pitchnet_chords_connect(void* context, PitchNetChordsChanged changed)
{
    hostContext = context;
    toHost = changed;
    if (changed == nullptr)
        chords().clear();
    tell();
}

/** The host's chords, all of them, in time order. */
PITCHNET_EXPORT void pitchnet_chords_set(const PitchNetChord* list, int count)
{
    std::vector<polyphonic::ChordSpan> now;
    for (int i = 0; list != nullptr && i < count; ++i)
    {
        const auto& c = list[i];
        if (!(std::isfinite(c.start) && std::isfinite(c.end) && c.end > c.start) || c.root < 0 || c.root > 11)
            continue;
        polyphonic::ChordSpan span;
        span.startSeconds = c.start;
        span.endSeconds = c.end;
        span.chord.root = c.root;
        span.chord.bass = c.bass >= 0 && c.bass < 12 ? c.bass : c.root;
        span.chord.intervals = static_cast<std::uint16_t>((c.intervals & 0xFFFu) | 1u);
        span.unsure = (c.intervals & kDoubtful) != 0;
        span.name.assign(c.name, strnlen(c.name, sizeof(c.name)));
        now.push_back(std::move(span));
    }
    if (now == chords())
        return;
    chords() = std::move(now);
    tell();
}

namespace chordlink
{
bool isConnected() { return toHost != nullptr; }
const std::vector<polyphonic::ChordSpan>& hostChords() { return chords(); }

void send(Kind kind, double from, double to, const std::vector<polyphonic::ChordSpan>& list, const std::string& source)
{
    if (toHost == nullptr || !(to > from))
        return;
    std::vector<PitchNetChord> out;
    for (const auto& span : list)
    {
        if (span.chord.isNone())
            continue;
        PitchNetChord c{};
        c.start = std::max(from, span.startSeconds);
        c.end = std::min(to, span.endSeconds);
        if (!(c.end > c.start))
            continue;
        c.root = span.chord.root;
        c.bass = span.chord.bass < 0 ? span.chord.root : span.chord.bass;
        c.intervals = span.chord.intervals | (span.unsure && kind != edited ? kDoubtful : 0u);
        std::strncpy(c.name, span.name.c_str(), sizeof(c.name) - 1);
        out.push_back(c);
    }
    toHost(hostContext, kind, from, to, out.data(), static_cast<int>(out.size()), source.c_str());
}

Listener::Listener(std::function<void()> f) : changed(std::move(f)) { listeners().push_back(this); }
Listener::~Listener() { listeners().erase(std::remove(listeners().begin(), listeners().end(), this), listeners().end()); }

std::vector<polyphonic::ChordSpan> withoutOrnaments(std::vector<polyphonic::ChordSpan> list)
{
    const auto suspended = [](const polyphonic::Chord& c) {
        return !c.isNone() && (c.intervals & 0b11000u) == 0 && (c.intervals & 0b100100u) != 0;
    };
    const auto length = [](const polyphonic::ChordSpan& s) { return s.endSeconds - s.startSeconds; };
    const auto touching = [](const polyphonic::ChordSpan& a, const polyphonic::ChordSpan& b) {
        return std::abs(a.endSeconds - b.startSeconds) < 1.0e-6;
    };
    for (size_t i = 0; i < list.size(); ++i)
    {
        if (!suspended(list[i].chord))
            continue;
        const polyphonic::ChordSpan* rest = nullptr; // what it hangs on: the longer neighbour on its root with a third
        for (const int side : {-1, 1})
        {
            const size_t j = i + static_cast<size_t>(side);
            if ((side < 0 && i == 0) || j >= list.size() || list[j].chord.root != list[i].chord.root || list[j].chord.isNone() ||
                suspended(list[j].chord) || (list[j].chord.intervals & 0b11000u) == 0 ||
                !(side < 0 ? touching(list[j], list[i]) : touching(list[i], list[j])) || length(list[j]) < length(list[i]) - 1.0e-6)
                continue;
            if (rest == nullptr || length(list[j]) > length(*rest))
                rest = &list[j];
        }
        if (rest != nullptr)
        {
            list[i].chord = rest->chord;
            list[i].name = rest->name;
            list[i].unsure = rest->unsure;
        }
    }
    std::vector<polyphonic::ChordSpan> out;
    for (auto& span : list)
        if (!out.empty() && out.back().chord == span.chord && touching(out.back(), span))
        {
            out.back().endSeconds = span.endSeconds;
            out.back().unsure = out.back().unsure && span.unsure;
        }
        else
            out.push_back(std::move(span));
    return out;
}

std::vector<polyphonic::ChordSpan> withoutGuesses(std::vector<polyphonic::ChordSpan> list, const std::vector<polyphonic::ChordNote>& notes)
{
    const auto guessed = [&notes](const polyphonic::ChordSpan& span) {
        unsigned played = 0;
        for (const auto& n : notes)
            if (std::min(n.endSeconds, span.endSeconds) - std::max(n.startSeconds, span.startSeconds) > 0.05)
                played |= 1u << (((static_cast<int>(std::lround(n.midi)) % 12) + 12) % 12);
        int different = 0;
        for (int pc = 0; pc < 12; ++pc)
            different += static_cast<int>((played >> pc) & 1u);
        return !span.chord.isNone() && different < 3 && ((played >> span.chord.root) & 1u) == 0;
    };
    list.erase(std::remove_if(list.begin(), list.end(), guessed), list.end());
    return list;
}

void keepExports()
{
    static void* volatile kept[2];
    kept[0] = reinterpret_cast<void*>(&pitchnet_chords_connect);
    kept[1] = reinterpret_cast<void*>(&pitchnet_chords_set);
}
} // namespace chordlink
