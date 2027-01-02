#include "PolyChords.h"

#include "PolyBassModel.h"
#include "PolyChordModel.h"
#include "PolyEngine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <cctype>
#include <limits>
#include <optional>

namespace polyphonic
{
namespace
{
constexpr int kNoChordState = -1;
// How a note weighs in a stretch of time, as fit_chords.py measured it (the numbers and PolyChordModel.h belong together).
constexpr double kStruckPower = 0.5;     // a struck note's level, compressed: a soft third is still the third
constexpr double kHeldPower = 0.8;       // ... of one that rings on from before the stretch, and for the bass
constexpr double kRecentShare = 0.6;     // a note's weight falls to 1 - this share as its attack recedes ...
constexpr double kRecentSeconds = 1.5;   // ... over this time: what is struck now outweighs what still rings
constexpr double kOwnChordLead = 0.1;    // a note struck this soon before a beat or a chord belongs to it
constexpr float kMelodyMidi = 72.0f;     // from C5 up, notes weigh less (a melody's passing notes are not the harmony) ...
constexpr double kMelodyLess = 3.0;      // ... a third, and less the higher; but a long one is a chord's top note:
constexpr double kRepeatAlike = 0.6;     // another place counts as a repeat from this likeness up
constexpr double kMelodyShort = 0.5;     // from this length (seconds) up it weighs more again,
constexpr double kMelodyLong = 1.5;      // and from this one like any other
constexpr double kHeldBass = 0.3;        // a bass that only rings on weighs this much
constexpr double kBassShare = 0.15;      // the lowest note above this share of the strongest is the bass
constexpr double kMinGridSlice = 0.3;    // a faster beat is read two beats at a time
constexpr double kSignificant = 0.12;    // a pitch class counts at this share of the slice's strongest
constexpr double kSilentShare = 0.02;    // a slice this far below the take's typical slice is silent
constexpr double kNoneSingle = 0.83;     // no chord, for a slice with one pitch class, in chord changes: a passing melody
                                         // note continues a chord, a lone line has none

// A reading is doubtful where the notes speak weakly for it and another chord comes close (chord_doubt.py): about one chord in
// ten of real guitar playing, half of them wrong, against one in eleven of the others.
constexpr double kDoubtMargin = 0.46;    // what the margin counts against the fit
constexpr double kDoubtBelow = 4.35;
constexpr double kFreeCost = 1.6;         // a change without a beat grid, against one on it

std::uint16_t mask(std::initializer_list<int> intervals)
{
    std::uint16_t m = 0;
    for (int i : intervals)
        m = static_cast<std::uint16_t>(m | (1u << i));
    return m;
}

struct Quality
{
    std::uint16_t intervals;
    const char* suffix;
    double prior;  // added to the score; favours the simpler reading of an ambiguous slice
    bool detect;   // a template for detection, or only a name for host chords
    bool extended = false; // named only where each of its tones really sounds (kColour)
};

const std::vector<Quality>& qualities()
{
    // Detection templates first, in menu-like order; then names only, for
    // chords that are typed or come from a host (anything else is named by
    // chordSuffix's general rules).
    static const std::vector<Quality> table = {
        {mask({0, 4, 7}), "", 0.0, true},
        {mask({0, 3, 7}), "m", -0.01, true},
        {mask({0, 4, 7, 10}), "7", -0.03, true},
        {mask({0, 4, 7, 11}), "maj7", -0.04, true},
        {mask({0, 3, 7, 10}), "m7", -0.04, true},
        {mask({0, 3, 6}), "dim", -0.06, true},
        {mask({0, 3, 6, 10}), "m7b5", -0.06, true},
        {mask({0, 3, 6, 9}), "dim7", -0.08, true},
        {mask({0, 4, 8}), "aug", -0.10, true},
        {mask({0, 5, 7}), "sus4", -0.07, true},
        {mask({0, 2, 7}), "sus2", -0.08, true},
        {mask({0, 5, 7, 10}), "7sus4", -0.09, true},
        {mask({0, 4, 7, 9}), "6", -0.07, true},
        {mask({0, 3, 7, 9}), "m6", -0.08, true},
        {mask({0, 7}), "5", -0.06, true},
        {mask({0, 2, 4, 7}), "add9", -0.05, true},
        {mask({0, 2, 3, 7}), "madd9", -0.06, true},
        {mask({0, 2, 4, 7, 10}), "9", -0.09, true},
        {mask({0, 2, 4, 7, 11}), "maj9", -0.10, true},
        {mask({0, 2, 3, 7, 10}), "m9", -0.10, true},
        {mask({0, 3, 7, 11}), "mMaj7", -0.12, true},
        {mask({0, 2, 4, 7, 9}), "6/9", -0.12, true},
        {mask({0, 4, 8, 10}), "7#5", -0.12, true},
        // names only
        // Extended and altered chords: only where each of their tones really sounds (kColour)
        {mask({0, 2, 3, 7, 9}), "m6/9", -0.12, true, true},
        {mask({0, 4, 6, 10}), "7b5", -0.11, true, true},
        {mask({0, 4, 8, 11}), "maj7#5", -0.12, true, true},
        {mask({0, 1, 4, 7, 10}), "7b9", -0.10, true, true},
        {mask({0, 3, 4, 7, 10}), "7#9", -0.10, true, true},
        {mask({0, 4, 6, 7, 10}), "7#11", -0.12, true, true},
        {mask({0, 4, 7, 8, 10}), "7b13", -0.12, true, true},
        {mask({0, 2, 5, 7, 10}), "9sus4", -0.11, true, true},
        {mask({0, 2, 4, 5, 7, 10}), "11", -0.16, true, true},
        {mask({0, 3, 5, 7, 10}), "m11", -0.12, true, true},
        {mask({0, 2, 3, 5, 7, 10}), "m11", -0.13, true, true},
        {mask({0, 4, 7, 9, 10}), "13", -0.12, true, true},
        {mask({0, 2, 4, 7, 9, 10}), "13", -0.13, true, true},
        {mask({0, 2, 3, 7, 9, 10}), "m13", -0.14, true, true},
        {mask({0, 2, 3, 5, 7, 9, 10}), "m13", -0.17, true, true},
        {mask({0, 4, 7, 9, 11}), "maj13", -0.13, true, true},
        {mask({0, 2, 4, 7, 9, 11}), "maj13", -0.14, true, true},
        {mask({0, 4, 6, 7, 11}), "maj7#11", -0.12, true, true},
        {mask({0, 2, 4, 6, 7, 11}), "maj9#11", -0.14, true, true},
        {mask({0, 4, 5, 7}), "add11", -0.09, true, true},
        {mask({0, 3, 5, 7}), "madd11", -0.09, true, true},
        {mask({0, 4}), "(no5)", 0.0, false},
        {mask({0, 3}), "m(no5)", 0.0, false},
    };
    return table;
}

int popcount(std::uint16_t m)
{
    int n = 0;
    for (; m != 0; m = static_cast<std::uint16_t>(m & (m - 1)))
        ++n;
    return n;
}

bool has(std::uint16_t intervals, int i) { return (intervals >> (((i % 12) + 12) % 12)) & 1u; }

int pitchClassOf(float midi)
{
    const int m = static_cast<int>(std::lround(midi));
    return ((m % 12) + 12) % 12;
}

/** Slice boundaries over [first, last). */
std::vector<double> boundaries(double first, double last, const ChordOptions& options)
{
    std::vector<double> b;
    double step = options.sliceSeconds > 0.0 ? options.sliceSeconds : 0.25;
    double origin = 0.0;
    if (options.beatSeconds > 0.0 && std::isfinite(options.beatSeconds))
    {
        step = options.beatSeconds;
        while (step < kMinGridSlice)
            step *= 2.0;
        origin = std::isfinite(options.gridOriginSeconds) ? options.gridOriginSeconds : 0.0;
    }
    const double k0 = std::floor((first - origin) / step);
    const double k1 = std::ceil((last - origin) / step);
    if (!(k1 > k0) || k1 - k0 > 200000.0)
        return b;
    for (double k = k0; k <= k1; k += 1.0)
        b.push_back(origin + k * step);
    return b;
}

/** What one note gives to one slice. */
struct Share
{
    int own = 0;           // the slice it was struck in (struck just before one: that one)
    int pc = 0;
    int midi = 0;
    double struck = 0.0;   // its weight in a stretch that holds its attack ...
    double held = 0.0;     // ... and in one it only rings into
};

using Slices = std::vector<std::vector<Share>>;

Slices share(const std::vector<ChordNote>& notes, const std::vector<double>& edges)
{
    Slices slices(edges.size() > 1 ? edges.size() - 1 : 0);
    if (slices.empty())
        return slices;
    auto usable = [](const ChordNote& n)
    { return std::isfinite(n.midi) && std::isfinite(n.startSeconds) && std::isfinite(n.endSeconds) && n.endSeconds > n.startSeconds && n.gain > 0.0; };
    const auto measured = [](const ChordNote& n) { return !n.levels.empty() && n.levelStepSeconds > 0.0; };
    double peak = 0.0;
    for (const auto& n : notes)
        if (usable(n))
        {
            if (!measured(n))
                peak = std::max(peak, n.gain);
            else
                for (float v : n.levels)
                    if (std::isfinite(v))
                        peak = std::max(peak, n.gain * static_cast<double>(v));
        }
    if (!(peak > 0.0))
        return slices;
    // Slices can be of any width (chordsOver's are the user's), so a time is found among the edges, not by division.
    const int last = static_cast<int>(slices.size()) - 1;
    auto sliceAt = [&](double t)
    { return std::clamp(static_cast<int>(std::upper_bound(edges.begin(), edges.end(), t) - edges.begin()) - 1, 0, last); };

    for (const auto& n : notes)
    {
        if (!usable(n))
            continue;
        const double brief = std::clamp((kMelodyLong - (n.endSeconds - n.startSeconds)) / (kMelodyLong - kMelodyShort), 0.0, 1.0);
        const double high = n.midi < kMelodyMidi - 0.5f ? 1.0 : (1.0 + (kMelodyLess - 1.0) * brief) * (1.0 + std::max(0.0, static_cast<double>(n.midi - kMelodyMidi)) / 12.0);
        Share shareOf;
        shareOf.own = sliceAt(n.startSeconds + kOwnChordLead);
        shareOf.pc = pitchClassOf(n.midi);
        shareOf.midi = static_cast<int>(std::lround(n.midi));
        const double level = (measured(n) ? static_cast<double>(n.levels.front()) : 1.0) * n.gain / peak;
        for (int s = sliceAt(n.startSeconds); s <= last && edges[static_cast<size_t>(s)] < n.endSeconds; ++s)
        {
            const double a = std::max(n.startSeconds, edges[static_cast<size_t>(s)]);
            const double b = std::min(n.endSeconds, edges[static_cast<size_t>(s) + 1]);
            if (b <= a)
                continue;
            double struck = 0.0, held = 0.0; // the mean level over the note's part of the slice, compressed
            if (!measured(n) || n.constantLevel)
            {
                struck = level > 0.0 ? std::pow(level, kStruckPower) : 0.0;
                held = level > 0.0 ? std::pow(level, kHeldPower) : 0.0;
            }
            else
            {
                const auto count = n.levels.size();
                const auto k0 = static_cast<size_t>(std::max(0.0, std::floor((a - n.startSeconds) / n.levelStepSeconds)));
                const auto k1 = static_cast<size_t>(std::max(1.0, std::ceil((b - n.startSeconds) / n.levelStepSeconds)));
                for (size_t k = k0; k < std::min(count, k1); ++k)
                    if (const double v = static_cast<double>(n.levels[k]) * n.gain / peak; std::isfinite(v) && v > 0.0)
                    {
                        struck += std::pow(v, kStruckPower);
                        held += std::pow(v, kHeldPower);
                    }
                const double frames = static_cast<double>(std::max<size_t>(1, k1 > k0 ? k1 - k0 : 1));
                struck /= frames;
                held /= frames;
            }
            const double ring = (b - a) / (edges[static_cast<size_t>(s) + 1] - edges[static_cast<size_t>(s)])
                * (1.0 - kRecentShare + kRecentShare * std::exp(-(0.5 * (a + b) - n.startSeconds) / kRecentSeconds)) / high;
            shareOf.struck = struck * ring;
            shareOf.held = held * ring;
            if (shareOf.held > 0.0)
                slices[static_cast<size_t>(std::max(s, shareOf.own))].push_back(shareOf);
        }
    }
    return slices;
}

/** A stretch of slices as the chord model reads it. */
struct Stretch
{
    std::array<int, 12> struck{}, held{}; // bins
    int bass = -1;                        // the lowest note's pitch class; -1: nothing sounds
    int present = 0;                      // pitch classes that clearly sound
};

Stretch readStretch(const Slices& slices, size_t from, size_t to)
{
    std::array<double, 12> struck{}, held{};
    std::array<double, 128> low{};
    for (size_t s = from; s < to; ++s)
        for (const auto& n : slices[s])
        {
            const auto m = static_cast<size_t>(std::clamp(n.midi, 0, 127));
            if (n.own >= static_cast<int>(from))
            {
                struck[static_cast<size_t>(n.pc)] += n.struck;
                low[m] += n.held;
            }
            else
            {
                held[static_cast<size_t>(n.pc)] += n.held;
                low[m] += kHeldBass * n.held;
            }
        }
    Stretch out;
    if (!(*std::max_element(struck.begin(), struck.end()) > 0.0))
        std::swap(struck, held); // nothing new: what rings is the chord
    auto sorted = struck;
    std::sort(sorted.begin(), sorted.end());
    // against the two strongest: a bass struck on every beat is no measure for the rest
    const double top = std::max(0.5 * (sorted[11] + sorted[10]), 0.5 * *std::max_element(held.begin(), held.end()));
    if (!(top > 0.0))
        return out;
    auto bin = [top](double v, const auto& edges)
    {
        int b = 0;
        if (v > 0.0)
            for (double e : edges)
                b += v / top >= e ? 1 : 0;
        return b;
    };
    double strongest = 0.0;
    for (size_t pc = 0; pc < 12; ++pc)
    {
        out.struck[pc] = bin(struck[pc], chordModel::kStruckEdges);
        out.held[pc] = bin(held[pc], chordModel::kHeldEdges);
        strongest = std::max(strongest, struck[pc] + held[pc]);
    }
    for (size_t pc = 0; pc < 12; ++pc)
        out.present += struck[pc] + held[pc] >= kSignificant * strongest ? 1 : 0;
    const double big = *std::max_element(low.begin(), low.end());
    for (size_t m = 0; m < low.size() && out.bass < 0; ++m)
        if (low[m] > 0.0 && low[m] >= kBassShare * big)
            out.bass = static_cast<int>(m % 12);
    return out;
}

enum Role { RootTone, Third, Fifth, Seventh, Extension, Outside };

/** What each interval is in a chord. */
std::array<int, 12> rolesOf(std::uint16_t tones)
{
    std::array<int, 12> role{};
    for (int i = 0; i < 12; ++i)
        role[static_cast<size_t>(i)] = has(tones, i) ? Extension : Outside;
    role[0] = RootTone;
    if (has(tones, 4))
        role[4] = Third;
    else if (has(tones, 3))
        role[3] = Third;
    role[has(tones, 7) ? 7 : has(tones, 6) ? 6 : 8] = has(tones, 7) || has(tones, 6) || has(tones, 8) ? Fifth : Outside;
    for (int i : {10, 11})
        if (has(tones, i))
            role[static_cast<size_t>(i)] = Seventh;
    if (!has(tones, 10) && !has(tones, 11) && has(tones, 9))
        role[9] = Seventh;
    return role;
}

struct Template
{
    const Quality* quality;
    std::array<int, 12> role;
    double beatPrior, wholePrior;
};

const std::vector<Template>& templates()
{
    static const std::vector<Template> table = []
    {
        std::vector<Template> out;
        for (const auto& q : qualities())
            if (q.detect)
            {
                const double size = popcount(q.intervals), plain = out.size() >= 2 ? 1.0 : 0.0, rare = q.extended ? 1.0 : 0.0;
                using namespace chordModel;
                out.push_back({&q, rolesOf(q.intervals), -kSize1 * size - kPlain1 * plain - kRare1 * rare,
                               -kSize2 * size - kPlain2 * plain - kRare2 * rare});
            }
        return out;
    }();
    return table;
}

/**
 * How well each chord (template * 12 + root) explains a stretch: its log chances against any notes at all. With a bass track (`trust`, 0 to 1)
 * the take's own lowest note says less: a guitar's, which need not be the root when somebody else plays it.
 */
void scoreChords(const Stretch& stretch, bool whole, double trust, double* out)
{
    using namespace chordModel;
    std::array<std::array<double, 12>, 6> level;
    for (size_t role = 0; role < 6; ++role)
        for (size_t pc = 0; pc < 12; ++pc)
        {
            const auto s = static_cast<size_t>(stretch.struck[pc]), h = static_cast<size_t>(stretch.held[pc]);
            level[role][pc] = whole ? kWholeLevel[role][s][h] : kBeatLevel[role][s][h];
        }
    const double bassWeight = (whole ? kBass2 : kBass1) * (1.0 - bassModel::kOwnLess * trust);
    for (const auto& t : templates())
        for (int root = 0; root < 12; ++root)
        {
            double v = whole ? t.wholePrior : t.beatPrior;
            for (int pc = 0; pc < 12; ++pc)
                v += level[static_cast<size_t>(t.role[static_cast<size_t>((pc - root + 12) % 12)])][static_cast<size_t>(pc)];
            const auto under = static_cast<size_t>(t.role[static_cast<size_t>((stretch.bass - root + 12) % 12)]);
            *out++ = v + bassWeight * static_cast<double>(whole ? kWholeBass[under] : kBeatBass[under]);
        }
}

/** The bass track under a stretch: how much of it each pitch class is, where the stretch starts and after that (each sums to 1, or 0: silent). */
struct BassUnder
{
    std::array<double, 12> first{}, later{};
    double beats = 0.0; // how many slices the later part counts as
    double trust = 0.0; // 0 to 1 (bassTrust)
};

std::array<double, 12> bassShares(const Slices& line, size_t slice)
{
    std::array<double, 12> pc{};
    if (slice >= line.size())
        return pc;
    double sum = 0.0;
    for (const auto& n : line[slice])
    {
        const double v = n.own >= static_cast<int>(slice) ? n.struck : 0.5 * n.held;
        pc[static_cast<size_t>(n.pc)] += v;
        sum += v;
    }
    if (sum > 0.0)
        for (auto& v : pc)
            v /= sum;
    return pc;
}

BassUnder bassUnder(const Slices& line, double trust, size_t from, size_t to)
{
    BassUnder out;
    out.trust = trust;
    out.first = bassShares(line, from);
    for (size_t s = from + 1; s < to; ++s)
    {
        const auto pc = bassShares(line, s);
        double sum = 0.0;
        for (size_t i = 0; i < 12; ++i)
        {
            out.later[i] += pc[i];
            sum += pc[i];
        }
        out.beats += sum > 0.0 ? 1.0 : 0.0;
    }
    if (out.beats > 0.0)
        for (auto& v : out.later)
            v /= out.beats;
    return out;
}

/**
 * How far a bass track is this take's: how often it starts a chord (`roots`, read without it) on its root, against how often it would by
 * chance with the same notes in any order. A held pedal, another song's line or one in another tuning comes to nothing.
 */
double bassTrust(const Slices& line, const std::vector<std::pair<size_t, int>>& roots)
{
    double n = 0.0, hits = 0.0, chance = 0.0;
    std::array<double, 12> played{}, wanted{};
    for (const auto& [slice, root] : roots)
    {
        const auto pc = bassShares(line, slice);
        double sum = 0.0;
        for (size_t i = 0; i < 12; ++i)
        {
            played[i] += pc[i];
            sum += pc[i];
        }
        if (!(sum > 0.0))
            continue;
        n += 1.0;
        wanted[static_cast<size_t>(root)] += 1.0;
        hits += pc[static_cast<size_t>(root)];
    }
    if (!(n > 0.0))
        return bassModel::kExpected / bassModel::kFull;
    for (size_t i = 0; i < 12; ++i)
        chance += played[i] * wanted[i] / (n * n);
    // (few chords say little: as if so many more had agreed as a bass usually does)
    const double agreed = (n * (hits / n - chance) + bassModel::kUsual * bassModel::kExpected * (1.0 - chance))
        / ((n + bassModel::kUsual) * std::max(1.0e-6, 1.0 - chance));
    return std::clamp(agreed / bassModel::kFull, 0.0, 1.0);
}

/** Adds what the bass track says for each chord (template * 12 + root), `weight` times: of its root only, its other tones are the take's to tell. */
void addBass(const std::array<double, 12>& pc, const float (&says)[3], double weight, double* out)
{
    std::array<size_t, 12> sounding{};
    size_t count = 0;
    for (size_t i = 0; i < 12; ++i)
        if (pc[i] > 0.0)
            sounding[count++] = i;
    if (count == 0)
        return;
    std::array<double, 12> byRoot{};
    for (int root = 0; root < 12; ++root)
        for (size_t k = 0; k < count; ++k)
        {
            const int over = (static_cast<int>(sounding[k]) - root + 12) % 12;
            byRoot[static_cast<size_t>(root)] += weight * pc[sounding[k]] * static_cast<double>(says[over == 0 ? 0 : over == 7 ? 1 : 2]);
        }
    for (size_t t = 0; t < templates().size(); ++t)
        for (const double v : byRoot)
            *out++ += v;
}

/** The chord a whole stretch plays; `margin`: how much worse the best chord on another root, or with another third, explains it. */
Chord nameStretch(const Stretch& stretch, const BassUnder& under, double* margin = nullptr, double* fit = nullptr)
{
    Chord chord;
    if (stretch.bass < 0)
        return chord;
    std::vector<double> score(templates().size() * 12);
    scoreChords(stretch, true, under.trust, score.data());
    addBass(under.first, bassModel::kFirst, under.trust * bassModel::kWhole, score.data());
    addBass(under.later, bassModel::kLater, under.trust * bassModel::kWhole * std::min(under.beats, bassModel::kMost), score.data());
    const auto best = static_cast<size_t>(std::max_element(score.begin(), score.end()) - score.begin());
    chord.root = static_cast<int>(best % 12);
    chord.intervals = templates()[best / 12].quality->intervals;
    // another chord tone in the bass is an inversion; a bass outside the chord is left out of its name
    chord.bass = has(chord.intervals, stretch.bass - chord.root) ? stretch.bass : chord.root;
    if (margin != nullptr)
    {
        // (the same notes under another root are another name, not a doubt)
        const auto third = [](std::uint16_t tones) { return has(tones, 4) ? 4 : has(tones, 3) ? 3 : 0; };
        const auto notes = [](std::uint16_t tones, int root)
        { return static_cast<unsigned>(((tones << root) | (tones >> (12 - root))) & 0xFFF); };
        double other = -std::numeric_limits<double>::max();
        for (size_t i = 0; i < score.size(); ++i)
        {
            const auto tones = templates()[i / 12].quality->intervals;
            const auto root = static_cast<int>(i % 12);
            if ((root != chord.root || third(tones) != third(chord.intervals))
                && notes(tones, root) != notes(chord.intervals, chord.root))
                other = std::max(other, score[i]);
        }
        *margin = score[best] - other;
    }
    if (fit != nullptr)
        *fit = score[best];
    return chord;
}

using Repeats = std::vector<std::vector<std::pair<int, double>>>;

/**
 * Where else the take plays what it plays at each slice (a verse's second time round): lags of whole bars, from two up, and how alike (0 to 1),
 * the two most alike. Half a bar either side is compared. Only the search uses it: the two times share the harmony, not every note, so the
 * chord's name is read from its own (pooled there too, full names got worse).
 */
Repeats repeats(const Slices& slices, int bar)
{
    const int T = static_cast<int>(slices.size());
    Repeats out(slices.size());
    if (bar <= 0)
        return out;
    std::vector<std::array<double, 12>> tone(slices.size());
    for (size_t t = 0; t < slices.size(); ++t)
    {
        auto& v = tone[t];
        v.fill(0.0);
        for (const auto& n : slices[t])
            v[static_cast<size_t>(n.pc)] += n.own >= static_cast<int>(t) ? n.struck : 0.5 * n.held;
        double sum = 0.0;
        for (auto& x : v)
            sum += x;
        for (auto& x : v)
            x = sum > 0.0 ? std::sqrt(x / sum) : 0.0;         // (its dot product with another: 1 for the same)
    }
    const int reach = bar / 2;
    for (int lag = 2 * bar; lag < T; lag += bar)
    {
        std::vector<double> sum(static_cast<size_t>(T - lag) + 1, 0.0);
        for (int t = 0; t + lag < T; ++t)
        {
            double d = 0.0;
            for (size_t i = 0; i < 12; ++i)
                d += tone[static_cast<size_t>(t)][i] * tone[static_cast<size_t>(t + lag)][i];
            sum[static_cast<size_t>(t) + 1] = sum[static_cast<size_t>(t)] + d;
        }
        for (int t = 0; t + lag < T; ++t)
        {
            const int a = std::max(0, t - reach), b = std::min(T - lag, t + reach + 1);
            const double alike = (sum[static_cast<size_t>(b)] - sum[static_cast<size_t>(a)]) / (2 * reach + 1);
            if (alike > kRepeatAlike)
            {
                const double w = (alike - kRepeatAlike) / (1.0 - kRepeatAlike);
                out[static_cast<size_t>(t)].push_back({ lag, w });
                out[static_cast<size_t>(t + lag)].push_back({ -lag, w });
            }
        }
    }
    for (auto& v : out)
    {
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        if (v.size() > 2)
            v.resize(2);
    }
    return out;
}

double totalOf(const std::vector<Share>& slice)
{
    double sum = 0.0;
    for (const auto& n : slice)
        sum += n.held;
    return sum;
}

double nearestOnset(const std::vector<ChordNote>& notes, const Chord& chord, double t, double before,
                    double after)
{
    double best = t, bestDistance = std::numeric_limits<double>::max();
    for (const auto& n : notes)
    {
        if (!std::isfinite(n.midi) || !has(chord.intervals, pitchClassOf(n.midi) - chord.root))
            continue;
        const double d = n.startSeconds - t;
        if (d < -before || d > after)
            continue;
        if (std::abs(d) < bestDistance)
        {
            bestDistance = std::abs(d);
            best = n.startSeconds;
        }
    }
    return best;
}

const std::array<double, 12> kMajorProfile = {6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                                              2.52, 5.19, 2.39, 3.66, 2.29, 2.88};
const std::array<double, 12> kMinorProfile = {6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                                              2.54, 4.75, 3.98, 2.69, 3.34, 3.17};

double correlation(const std::array<double, 12>& x, const std::array<double, 12>& profile, int tonic)
{
    double mx = 0.0, mp = 0.0;
    for (int i = 0; i < 12; ++i)
    {
        mx += x[static_cast<size_t>(i)];
        mp += profile[static_cast<size_t>(i)];
    }
    mx /= 12.0;
    mp /= 12.0;
    double sxy = 0.0, sxx = 0.0, syy = 0.0;
    for (int i = 0; i < 12; ++i)
    {
        const double a = x[static_cast<size_t>((tonic + i) % 12)] - mx;
        const double b = profile[static_cast<size_t>(i)] - mp;
        sxy += a * b;
        sxx += a * a;
        syy += b * b;
    }
    return sxx > 0.0 && syy > 0.0 ? sxy / std::sqrt(sxx * syy) : 0.0;
}
} // namespace

// ---------------------------------------------------------------------------

std::vector<ChordSpan> detectChords(const std::vector<ChordNote>& notes, const ChordOptions& options,
                                    const std::vector<ChordNote>& bassLine)
{
    double first = std::numeric_limits<double>::max(), last = std::numeric_limits<double>::lowest();
    for (const auto& n : notes)
    {
        if (!std::isfinite(n.startSeconds) || !std::isfinite(n.endSeconds) || n.endSeconds <= n.startSeconds)
            continue;
        first = std::min(first, n.startSeconds);
        last = std::max(last, n.endSeconds);
    }
    if (!(last > first))
        return {};

    const auto edges = boundaries(first, last, options);
    const auto slices = share(notes, edges);
    if (slices.empty())
        return {};
    const auto bass = bassLine.empty() ? Slices{} : share(bassLine, edges);
    double trust = 0.0;
    if (!bass.empty())
    {
        std::vector<std::pair<size_t, int>> roots;
        for (const auto& span : detectChords(notes, options))
            roots.emplace_back(static_cast<size_t>(std::clamp<std::ptrdiff_t>(
                                   std::upper_bound(edges.begin(), edges.end(), 0.5 * (edges[1] - edges[0]) + span.startSeconds) - edges.begin() - 1,
                                   0, static_cast<std::ptrdiff_t>(slices.size()) - 1)), span.chord.root);
        trust = bassTrust(bass, roots);
    }

    // What a silent slice is, relative to the take's busier slices.
    std::vector<double> totals;
    for (const auto& s : slices)
        if (const double t = totalOf(s); t > 0.0)
            totals.push_back(t);
    if (totals.empty())
        return {};
    std::sort(totals.begin(), totals.end());
    const double silent = kSilentShare * totals[static_cast<size_t>(0.9 * static_cast<double>(totals.size() - 1))];

    // ---- slice by slice: Viterbi over the chords and no chord, with a cost per change ----
    const size_t T = slices.size();
    const size_t numChords = templates().size() * 12, none = numChords, numStates = numChords + 1;
    const bool grid = options.beatSeconds > 0.0 && std::isfinite(options.beatSeconds);
    const double cost = chordModel::kCost * options.changeCost * (grid ? 1.0 : kFreeCost);
    const double sliceWidth = (edges.back() - edges.front()) / static_cast<double>(T);
    // Chords change on the bar's strong beats more than between them (4 beats to a bar only: measured on nothing else).
    const int beatsPerSlice = grid ? static_cast<int>(std::lround(sliceWidth / options.beatSeconds)) : 0;
    const auto firstBeat = grid ? std::llround((edges.front() - (std::isfinite(options.gridOriginSeconds) ? options.gridOriginSeconds : 0.0))
                                               / options.beatSeconds) : 0;
    auto changeCost = [&](size_t t)
    {
        if (!grid || options.beatsPerBar != 4)
            return cost;
        const long long beat = firstBeat + static_cast<long long>(t) * beatsPerSlice;
        return cost + options.changeCost * (beat % 2 != 0 ? chordModel::kOff : beat % 4 != 0 ? chordModel::kHalf : 0.0);
    };
    std::vector<double> score(numStates, 0.0), all(T * numStates), starting(numStates, 0.0);
    std::vector<std::uint16_t> back(T * numStates, 0);
    for (size_t t = 0; t < T; ++t)
    {
        std::vector<double> emission(numStates);
        const auto stretch = readStretch(slices, t, t + 1);
        if (stretch.bass < 0 || totalOf(slices[t]) <= silent)
        {
            std::fill(emission.begin(), emission.end(), -4.0 * chordModel::kCost);
            emission[none] = 0.0;
        }
        else
        {
            scoreChords(stretch, false, trust, emission.data());
            emission[none] = -2.0 * chordModel::kCost;
            if (stretch.present <= 1)
            {
                for (auto& e : emission)
                    e = std::min(e, 0.0);
                emission[none] = kNoneSingle * chordModel::kCost;
            }
            addBass(bassShares(bass, t), bassModel::kLater, trust * bassModel::kBeat, emission.data());
        }
        std::copy(emission.begin(), emission.end(), all.begin() + static_cast<std::ptrdiff_t>(t * numStates));
    }
    // A place played again is read with its other times: the mean of what they say.
    const auto again = repeats(slices, grid && beatsPerSlice > 0 ? std::max(1, options.beatsPerBar / beatsPerSlice) : 0);
    for (size_t t = 0; t < T; ++t)
    {
        const double* const own = all.data() + t * numStates;
        std::vector<double> emission(own, own + numStates);
        double with = 1.0;
        for (const auto& [lag, weight] : again[t])
        {
            const double* const there = all.data() + static_cast<size_t>(static_cast<int>(t) + lag) * numStates;
            for (size_t k = 0; k < numStates; ++k)
                emission[k] += weight * there[k];
            with += weight;
        }
        for (auto& e : emission)
            e /= with;
        const auto top = static_cast<size_t>(std::max_element(score.begin(), score.end()) - score.begin());
        const double change = score[top] - (t > 0 ? changeCost(t) : 0.0);
        // Where a chord starts, the bass says more: it is nearly always on the root there.
        std::fill(starting.begin(), starting.end(), 0.0);
        if (!bass.empty() && totalOf(slices[t]) > silent)
        {
            const auto pc = bassShares(bass, t);
            addBass(pc, bassModel::kFirst, trust * bassModel::kBeat, starting.data());
            addBass(pc, bassModel::kLater, -trust * bassModel::kBeat, starting.data());
        }
        for (size_t k = 0; k < numStates; ++k)
        {
            const double start = change + starting[k];
            const bool stay = score[k] >= start;
            back[t * numStates + k] = static_cast<std::uint16_t>(stay ? k : top);
            score[k] = (stay ? score[k] : start) + emission[k];
        }
    }
    std::vector<size_t> path(T);
    auto state = static_cast<size_t>(std::max_element(score.begin(), score.end()) - score.begin());
    for (size_t t = T; t-- > 0;)
    {
        path[t] = state;
        state = back[t * numStates + state];
    }

    // ---- then each stretch read whole ----
    struct Run { size_t from, to; Chord chord; double margin = 0.0, fit = 0.0; };
    std::vector<Run> runs;
    for (size_t t = 0; t < T;)
    {
        size_t u = t + 1;
        while (u < T && path[u] == path[t])
            ++u;
        if (path[t] != none)
        {
            Run run{t, u, {}};
            run.chord = nameStretch(readStretch(slices, t, u), bassUnder(bass, trust, t, u), &run.margin, &run.fit);
            if (!runs.empty() && runs.back().to == t && runs.back().chord.root == run.chord.root
                && runs.back().chord.intervals == run.chord.intervals)
            {
                // the same chord twice is one chord
                run.from = runs.back().from;
                run.chord = nameStretch(readStretch(slices, run.from, u), bassUnder(bass, trust, run.from, u), &run.margin, &run.fit);
                runs.pop_back();
            }
            if (!run.chord.isNone())
                runs.push_back(run);
        }
        t = u;
    }

    const bool flats = keyPrefersFlats(notes);
    std::vector<ChordSpan> spans;
    for (const auto& run : runs)
    {
        ChordSpan span;
        span.chord = run.chord;
        span.startSeconds = edges[run.from];
        span.endSeconds = edges[run.to];
        if (!grid)
        {
            // Free time: the chord starts where its notes do.
            const double w = edges[run.from + 1] - edges[run.from];
            span.startSeconds = nearestOnset(notes, span.chord, edges[run.from], w, w);
        }
        span.startSeconds = std::max(span.startSeconds, first);
        span.endSeconds = std::min(span.endSeconds, last);
        span.name = chordName(span.chord, flats);
        span.margin = run.margin;
        span.fit = run.fit;
        span.unsure = run.fit + kDoubtMargin * run.margin < kDoubtBelow;
        spans.push_back(std::move(span));
    }

    // A chord lasts until the next one starts: it rings over a short gap, and a
    // chord whose notes come in before its slice ends the previous one there.
    for (size_t i = 1; i < spans.size(); ++i)
        if (spans[i].startSeconds - spans[i - 1].endSeconds < sliceWidth)
            spans[i - 1].endSeconds = spans[i].startSeconds;
    spans.erase(std::remove_if(spans.begin(), spans.end(),
                               [](const ChordSpan& s) { return !(s.endSeconds > s.startSeconds); }),
                spans.end());
    return spans;
}

std::vector<ChordSpan> chordsOver(const std::vector<ChordNote>& notes, const std::vector<double>& boundaries,
                                  const std::vector<ChordNote>& bassLine)
{
    std::vector<double> edges;
    for (double b : boundaries)
        if (std::isfinite(b) && (edges.empty() || b > edges.back()))
            edges.push_back(b);
    if (edges.size() < 2)
        return {};
    const auto slices = share(notes, edges);
    const auto bass = bassLine.empty() ? Slices{} : share(bassLine, edges);
    double trust = 0.0;
    if (!bass.empty())
    {
        std::vector<std::pair<size_t, int>> roots;
        for (size_t t = 0; t < slices.size(); ++t)
            if (const auto chord = nameStretch(readStretch(slices, t, t + 1), {}); !chord.isNone())
                roots.emplace_back(t, chord.root);
        trust = bassTrust(bass, roots);
    }
    const bool flats = keyPrefersFlats(notes);

    // Silence by level (a share is a mean over its slice, so the spans can be of any length).
    std::vector<double> rates;
    for (const auto& s : slices)
        if (const double t = totalOf(s); t > 0.0)
            rates.push_back(t);
    std::sort(rates.begin(), rates.end());
    const double typical =
        rates.empty() ? 0.0 : rates[static_cast<size_t>(0.9 * static_cast<double>(rates.size() - 1))];

    std::vector<ChordSpan> out;
    for (size_t s = 0; s < slices.size(); ++s)
    {
        ChordSpan span;
        span.startSeconds = edges[s];
        span.endSeconds = edges[s + 1];
        const auto stretch = readStretch(slices, s, s + 1);
        if (totalOf(slices[s]) > kSilentShare * typical && stretch.present >= 2)
        {
            span.chord = nameStretch(stretch, bassUnder(bass, trust, s, s + 1), &span.margin, &span.fit);
            span.unsure = span.fit + kDoubtMargin * span.margin < kDoubtBelow;
            span.name = chordName(span.chord, flats);
        }
        out.push_back(std::move(span));
    }
    return out;
}

std::vector<ChordNote> chordNotes(const Analysis& analysis, const std::vector<std::vector<float>>* levels,
                                  const std::map<int, NoteEdit>* edits)
{
    std::vector<ChordNote> out;
    if (!(analysis.params.sampleRate > 0.0) || analysis.params.hop <= 0)
        return out;
    const double hop = analysis.frameToSeconds(1.0);
    // each note, then each copy (a pasted note) where it plays
    std::vector<std::pair<size_t, const NoteEdit*>> entries;
    for (size_t i = 0; i < analysis.notes.size(); ++i)
    {
        const NoteEdit* edit = nullptr;
        if (edits != nullptr)
            if (const auto it = edits->find(static_cast<int>(i)); it != edits->end())
                edit = &it->second;
        entries.emplace_back(i, edit);
    }
    if (edits != nullptr)
        for (auto it = edits->begin(); it != edits->end() && isCopyKey(it->first); ++it)
            if (it->second.copyOf >= 0 && static_cast<size_t>(it->second.copyOf) < analysis.notes.size())
                entries.emplace_back(static_cast<size_t>(it->second.copyOf), &it->second);
    for (const auto& [i, edit] : entries)
    {
        const auto& note = analysis.notes[i];
        if (!note.active || note.f0.empty())
            continue;
        if (edit != nullptr && edit->mute)
            continue;

        ChordNote n;
        n.midi = note.medianMidi();
        n.startSeconds = analysis.frameToSeconds(note.startFrame);
        double frames = note.numFrames();
        n.levelStepSeconds = hop;
        if (levels != nullptr && i < levels->size())
            n.levels = (*levels)[i];
        if (n.levels.empty() && note.energy > 0.0)
        {
            // no levels: a constant one from the energy the note took out of the mix
            n.levels.assign(static_cast<size_t>(note.numFrames()),
                            static_cast<float>(std::sqrt(note.energy / note.numFrames())));
            n.constantLevel = true;
        }
        if (edit != nullptr)
        {
            float curve = 0.0f;
            if (!edit->pitchCurve.empty())
            {
                double sum = 0.0;
                for (float c : edit->pitchCurve)
                    sum += c;
                curve = static_cast<float>(sum / static_cast<double>(edit->pitchCurve.size()));
            }
            n.midi += edit->semitones + curve;
            n.startSeconds += edit->timeOffsetSeconds;
            n.gain = std::pow(10.0, edit->gainDb / 20.0);
            const double stretch = std::clamp(static_cast<double>(edit->stretch), 0.0, 4.0);
            if (stretch > 1.0)
            {
                n.levelStepSeconds = hop * stretch;
                frames *= stretch;
            }
            else if (stretch < 1.0)
            {
                frames = std::max(1.0, std::ceil(frames * stretch));
                if (n.levels.size() > static_cast<size_t>(frames))
                    n.levels.resize(static_cast<size_t>(frames));
            }
        }
        n.endSeconds = n.startSeconds + frames * hop;
        out.push_back(std::move(n));
    }
    return out;
}

// ---- retuning ----

namespace
{
int circularDelta(int from, int to)
{
    int d = ((to - from) % 12 + 12) % 12; // 0..11
    if (d > 6)
        d -= 12;                          // -5..6
    return d;
}

/** How much a tone of a chord matters to hearing it as that chord. */
double toneWeight(int interval)
{
    switch (interval)
    {
    case 0: return 1.5;           // root
    case 3: case 4: return 1.5;   // third
    case 10: case 11: return 1.0; // seventh
    default: return 0.7;          // fifth, sixth, suspensions, extensions
    }
}

std::vector<int> tonesOf(const Chord& c)
{
    std::vector<int> t;
    for (int i = 0; i < 12; ++i)
        if (has(c.intervals, i))
            t.push_back((c.root + i) % 12);
    return t;
}

int effectivePitchClass(const Note& note, const NoteEdit* edit)
{
    float midi = note.medianMidi();
    if (edit != nullptr)
        midi += edit->semitones;
    return pitchClassOf(midi);
}

/** The cheapest way from the source tones to `to`; `given`: tones of `to` (bits over its root) that are played anyway. */
std::array<int, 12> toneMotion(const std::vector<int>& source, const Chord& to, std::uint16_t given, std::uint16_t* missing)
{
    std::array<int, 12> motion;
    motion.fill(kNotAChordTone);
    const auto target = tonesOf(to);
    std::uint16_t givenTargets = 0;
    for (size_t j = 0; j < target.size(); ++j)
        if (has(given, ((target[j] - to.root) % 12 + 12) % 12))
            givenTargets = static_cast<std::uint16_t>(givenTargets | (1u << j));
    constexpr double kUncovered = 4.0; // a lost tone of the new chord, per unit of weight

    // Brute force over every assignment: a chord has at most a handful of tones.
    std::vector<size_t> pick(source.size(), 0), best;
    double bestCost = std::numeric_limits<double>::max();
    int bestLargest = 99;
    while (true)
    {
        double cost = 0.0;
        int largest = 0;
        std::uint16_t covered = givenTargets;
        for (size_t i = 0; i < source.size(); ++i)
        {
            const int d = circularDelta(source[i], target[pick[i]]);
            cost += std::abs(d);
            largest = std::max(largest, std::abs(d));
            covered = static_cast<std::uint16_t>(covered | (1u << pick[i]));
        }
        for (size_t j = 0; j < target.size(); ++j)
            if (!(covered & (1u << j)))
                cost += kUncovered * toneWeight(((target[j] - to.root) % 12 + 12) % 12);
        if (cost < bestCost - 1.0e-9 || (std::abs(cost - bestCost) <= 1.0e-9 && largest < bestLargest))
        {
            bestCost = cost;
            bestLargest = largest;
            best = pick;
        }
        size_t k = 0;
        while (k < pick.size() && ++pick[k] == target.size())
            pick[k++] = 0;
        if (k == pick.size())
            break;
    }

    std::uint16_t covered = given;
    for (size_t i = 0; i < source.size(); ++i)
    {
        motion[static_cast<size_t>(source[i])] = circularDelta(source[i], target[best[i]]);
        covered = static_cast<std::uint16_t>(covered | (1u << ((target[best[i]] - to.root + 12) % 12)));
    }
    if (missing != nullptr)
        *missing = static_cast<std::uint16_t>(to.intervals & ~covered);
    return motion;
}
} // namespace

std::array<int, 12> chordToneMotion(const Chord& from, const Chord& to, std::uint16_t* missing)
{
    if (missing != nullptr)
        *missing = 0;
    if (from.isNone() || to.isNone())
    {
        std::array<int, 12> motion;
        motion.fill(kNotAChordTone);
        return motion;
    }
    return toneMotion(tonesOf(from), to, 0, missing);
}

ChordRetune retuneToChord(const Analysis& analysis, const std::map<int, NoteEdit>& edits,
                          double startSeconds, double endSeconds, const Chord& from, const Chord& to,
                          double toleranceSeconds)
{
    ChordRetune result;
    result.edits = edits;
    auto motion = chordToneMotion(from, to, &result.missing);
    if (from.isNone() || to.isNone())
        return result;

    // The notes of the span that are tones of the original chord.
    struct Tone
    {
        int index;
        float midi;
        int pc;
    };
    std::vector<Tone> tones;
    // each note, then each copy (a pasted note, retuned by its own edit)
    std::vector<std::pair<int, size_t>> entries; // (key in edits, analysis note)
    for (size_t i = 0; i < analysis.notes.size(); ++i)
        entries.emplace_back(static_cast<int>(i), i);
    for (auto it = edits.begin(); it != edits.end() && isCopyKey(it->first); ++it)
        if (it->second.copyOf >= 0 && static_cast<size_t>(it->second.copyOf) < analysis.notes.size())
            entries.emplace_back(it->first, static_cast<size_t>(it->second.copyOf));
    for (const auto& [key, i] : entries)
    {
        const auto& note = analysis.notes[i];
        if (!note.active || note.f0.empty())
            continue;
        const auto it = edits.find(key);
        const NoteEdit* edit = it != edits.end() ? &it->second : nullptr;
        if (edit != nullptr && edit->mute)
            continue;
        const double start =
            analysis.frameToSeconds(note.startFrame) + (edit != nullptr ? edit->timeOffsetSeconds : 0.0);
        if (start < startSeconds - toleranceSeconds || start >= endSeconds - toleranceSeconds)
            continue;
        const int pc = effectivePitchClass(note, edit);
        if (motion[static_cast<size_t>(pc)] == kNotAChordTone)
            continue;
        tones.push_back({key, note.medianMidi() + (edit != nullptr ? edit->semitones : 0.0f), pc});
    }

    // An explicit bass: the lowest of them go to it.
    float lowest = std::numeric_limits<float>::max();
    for (const auto& t : tones)
        lowest = std::min(lowest, t.midi);

    // The note sent to the bass may have been the only one for a tone of the new chord (F A C to Dm: the F, now a D). Then the notes
    // above find the way again, without the one the bass plays: the C goes to F, not to a second D.
    if (to.bass >= 0)
    {
        std::vector<int> above;
        for (const auto& t : tones)
            if (t.midi > lowest + 0.5f && std::find(above.begin(), above.end(), t.pc) == above.end())
                above.push_back(t.pc);
        const int bass = ((to.bass - to.root) % 12 + 12) % 12;
        unsigned played = 1u << bass;
        for (const int pc : above)
            played |= 1u << (((pc + motion[static_cast<size_t>(pc)] - to.root) % 12 + 12) % 12);
        if (!above.empty() && (to.intervals & ~played & ~result.missing & 0xFFFu) != 0)
        {
            const auto over = toneMotion(above, to, has(to.intervals, bass) ? static_cast<std::uint16_t>(1u << bass) : std::uint16_t{0},
                                         &result.missing);
            for (const int pc : above)
                motion[static_cast<size_t>(pc)] = over[static_cast<size_t>(pc)];
        }
    }

    for (const auto& t : tones)
    {
        int d = motion[static_cast<size_t>(t.pc)];
        if (to.bass >= 0 && t.midi <= lowest + 0.5f)
            d = circularDelta(t.pc, to.bass);
        if (d == 0)
            continue;
        result.edits[t.index].semitones += static_cast<float>(d);
        ++result.movedNotes;
    }
    // A pitch edit back to nothing is no edit (as Project::setPolyphonicEdits keeps them).
    for (auto it = result.edits.begin(); it != result.edits.end();)
        it = it->second.isIdentity() ? result.edits.erase(it) : std::next(it);
    return result;
}

// ---- names ----

std::string pitchClassName(int pitchClass, bool preferFlats)
{
    static const char* sharps[12] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
    static const char* flats[12] = {"C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"};
    const int pc = ((pitchClass % 12) + 12) % 12;
    return preferFlats ? flats[pc] : sharps[pc];
}

std::string circleOfFifthsName(int index)
{
    // F C G D A E B at -1..5; each further 7 steps adds a sharp (or a flat going down).
    static const char letters[7] = {'F', 'C', 'G', 'D', 'A', 'E', 'B'};
    const int shifted = index + 1;
    const int letter = ((shifted % 7) + 7) % 7;
    const int accidentals = (shifted - letter) / 7; // floor division, exact
    std::string name(1, letters[letter]);
    if (accidentals > 0)
        name.append(static_cast<size_t>(std::min(accidentals, 3)), '#');
    else if (accidentals < 0)
        name.append(static_cast<size_t>(std::min(-accidentals, 3)), 'b');
    return name;
}

int circleOfFifthsPitchClass(int index) { return (((index * 7) % 12) + 12) % 12; }

std::string chordSuffix(std::uint16_t intervals)
{
    for (const auto& q : qualities())
        if (q.intervals == intervals)
            return q.suffix;

    // Anything else, by the usual rules: quality, then the highest extension
    // over a seventh (or a sixth), then alterations, added tones, suspensions.
    const auto b = [intervals](int i) { return has(intervals, i); };
    const bool M3 = b(4), m3 = b(3) && !b(4);
    const bool sus4 = !b(3) && !b(4) && b(5), sus2 = !b(3) && !b(4) && !b(5) && b(2);
    const bool P5 = b(7), d5 = b(6) && !b(7), a5 = b(8) && !b(7) && M3;
    const bool dim7 = m3 && d5 && b(9) && !b(10) && !b(11);
    const bool seventh = b(10) || b(11) || dim7;
    const bool halfDim = m3 && d5 && b(10);
    const bool six = !seventh && b(9);

    int ext = seventh ? 7 : 0;
    bool used2 = sus2, used5 = sus4;
    if (seventh && !dim7 && b(2) && !sus2)
    {
        ext = 9;
        used2 = true;
        if (b(5) && !sus4)
        {
            ext = 11;
            used5 = true;
        }
    }
    if (seventh && !dim7 && b(9))
        ext = 13; // a 13th over a seventh (C7 with A is C13)

    std::string s;
    if (dim7)
        s = "dim7";
    else if (halfDim)
        s = ext > 7 ? "m" + std::to_string(ext) + "b5" : "m7b5";
    else if (m3 && d5 && !seventh)
        s = "dim";
    else
    {
        if (m3)
            s = "m";
        else if (a5 && !seventh)
            s = "aug";
        if (b(11))
            s += (m3 ? "Maj" : "maj") + std::to_string(ext);
        else if (b(10))
            s += std::to_string(ext);
        else if (six)
        {
            s += b(2) && !sus2 ? "6/9" : "6";
            used2 = used2 || b(2);
        }
        if (d5 && seventh)
            s += "b5";
        if (a5 && seventh)
            s += "#5";
    }
    if (b(1))
        s += "b9";
    if (b(3) && M3)
        s += "#9";
    if (b(6) && P5)
        s += "#11";
    if (b(8) && P5 && (seventh || m3))
        s += "b13";
    else if (b(8) && P5)
        s += "addb13";
    if (b(2) && !used2)
        s += "add9";
    if (b(5) && !used5)
        s += "add11";
    if (sus4)
        s += "sus4";
    else if (sus2)
        s += "sus2";
    else if (!M3 && !b(3))
        s += "(no3)";
    if (!P5 && !d5 && !b(8) && popcount(intervals) > 2)
        s += "(no5)";
    return s;
}

namespace
{
/** A note name at `text[pos]` (letter, then sharps and flats): its pitch class. */
std::optional<int> readNoteName(const std::string& text, size_t& pos)
{
    if (pos >= text.size())
        return std::nullopt;
    static const int letters[7] = {9, 11, 0, 2, 4, 5, 7}; // A B C D E F G
    const char c = static_cast<char>(std::toupper(static_cast<unsigned char>(text[pos])));
    if (c < 'A' || c > 'G')
        return std::nullopt;
    int pc = letters[c - 'A'];
    ++pos;
    while (pos < text.size() && (text[pos] == '#' || text[pos] == 'b'))
        pc += text[pos++] == '#' ? 1 : -1;
    return ((pc % 12) + 12) % 12;
}

bool startsWith(const std::string& text, size_t pos, const char* prefix)
{
    return text.compare(pos, std::char_traits<char>::length(prefix), prefix) == 0;
}

void replaceAll(std::string& text, const std::string& from, const std::string& to)
{
    for (auto p = text.find(from); p != std::string::npos; p = text.find(from, p + to.size()))
        text.replace(p, from.size(), to);
}
} // namespace

std::optional<Chord> parseChord(const std::string& input)
{
    // Normalise: symbols to letters, no spaces, brackets or commas.
    std::string t;
    for (char c : input)
        if (c != ' ' && c != '\t' && c != '(' && c != ')' && c != ',')
            t += c;
    replaceAll(t, "\xE2\x99\xAD", "b");     // flat sign
    replaceAll(t, "\xE2\x99\xAF", "#");     // sharp sign
    replaceAll(t, "\xC3\xB8" "7", "m7b5");   // half-diminished, o-slash
    replaceAll(t, "\xC3\xB8", "m7b5");
    replaceAll(t, "\xC2\xB0" "7", "dim7");   // degree sign
    replaceAll(t, "\xC2\xB0", "dim");
    for (const char* delta : {"\xCE\x94", "\xE2\x96\xB3"}) // triangle
    {
        replaceAll(t, std::string(delta) + "7", "maj7");
        replaceAll(t, std::string(delta) + "9", "maj9");
        replaceAll(t, std::string(delta) + "11", "maj11");
        replaceAll(t, std::string(delta) + "13", "maj13");
        replaceAll(t, delta, "maj7");
    }
    replaceAll(t, "6/9", "69");
    if (t.empty())
        return std::nullopt;

    size_t pos = 0;
    const auto root = readNoteName(t, pos);
    if (!root)
        return std::nullopt;

    // A slash bass at the end.
    std::optional<int> bass;
    if (const auto slash = t.rfind('/'); slash != std::string::npos && slash >= pos)
    {
        size_t bp = slash + 1;
        bass = readNoteName(t, bp);
        if (!bass || bp != t.size())
            return std::nullopt;
        t.resize(slash);
    }

    // ---- quality ----
    enum class Triad { Major, Minor, Dim, Aug, Power };
    Triad triad = Triad::Major;
    bool majSeventh = false; // maj7 / mMaj7 family
    bool halfDim = false;
    auto takeMaj = [&]()
    {
        for (const char* m : {"maj", "Maj", "MAJ", "ma", "Ma", "M"})
            if (startsWith(t, pos, m) && !(std::string(m) == "ma" && startsWith(t, pos, "mad")))
            {
                pos += std::char_traits<char>::length(m);
                return true;
            }
        return false;
    };
    if (startsWith(t, pos, "m7b5"))
    {
        triad = Triad::Minor;
        halfDim = true;
        pos += 1; // the 7 and b5 are read below
    }
    else if (startsWith(t, pos, "dim") || startsWith(t, pos, "o"))
    {
        triad = Triad::Dim;
        pos += t[pos] == 'o' ? 1 : 3;
    }
    else if (startsWith(t, pos, "aug") || startsWith(t, pos, "+"))
    {
        triad = Triad::Aug;
        pos += t[pos] == '+' ? 1 : 3;
    }
    else if (!startsWith(t, pos, "maj") && !startsWith(t, pos, "Maj") && !startsWith(t, pos, "M")
             && !(startsWith(t, pos, "ma") && !startsWith(t, pos, "mad")) // "ma7" is maj7, "madd9" minor
             && (startsWith(t, pos, "min") || startsWith(t, pos, "mi") || startsWith(t, pos, "m")
                 || startsWith(t, pos, "-")))
    {
        triad = Triad::Minor;
        pos += startsWith(t, pos, "min") ? 3 : startsWith(t, pos, "mi") && !startsWith(t, pos, "mid") ? 2 : 1;
    }
    if (takeMaj())
        majSeventh = true;

    // ---- the number: 5, 6, 69, 7, 9, 11, 13 (2 and 4: add2, sus4) ----
    int number = 0;
    if (pos < t.size() && std::isdigit(static_cast<unsigned char>(t[pos])))
    {
        size_t end = pos;
        while (end < t.size() && std::isdigit(static_cast<unsigned char>(t[end])))
            ++end;
        number = std::stoi(t.substr(pos, end - pos));
        if (number != 2 && number != 4 && number != 5 && number != 6 && number != 69 && number != 7
            && number != 9 && number != 11 && number != 13)
            return std::nullopt;
        pos = end;
    }

    std::uint16_t m = 0;
    auto set = [&](int i) { m = static_cast<std::uint16_t>(m | (1u << i)); };
    auto clear = [&](int i) { m = static_cast<std::uint16_t>(m & ~(1u << i)); };
    switch (triad)
    {
    case Triad::Major: set(0); set(4); set(7); break;
    case Triad::Minor: set(0); set(3); set(7); break;
    case Triad::Dim: set(0); set(3); set(6); break;
    case Triad::Aug: set(0); set(4); set(8); break;
    case Triad::Power: break;
    }
    if (number == 5)
    {
        if (triad != Triad::Major || majSeventh)
            return std::nullopt;
        m = 0;
        set(0);
        set(7);
    }
    else if (number == 2)
        set(2);
    else if (number == 4)
    {
        clear(3); clear(4); set(5);
    }
    else if (number == 6)
        set(9);
    else if (number == 69)
    {
        set(9); set(2);
    }
    else if (number >= 7)
    {
        if (majSeventh)
            set(11);
        else if (triad == Triad::Dim && !halfDim)
            set(9); // diminished seventh
        else
            set(10);
        if (number >= 9)
            set(2);
        if (number >= 11 && (number == 11 || triad == Triad::Minor))
            set(5);
        if (number == 13)
            set(9);
    }
    else if (majSeventh)
    {
        // "Cmaj" or "CM": the major triad; "CmM" alone is not a chord.
        if (triad == Triad::Minor)
            set(11);
    }

    // ---- modifiers ----
    while (pos < t.size())
    {
        if (startsWith(t, pos, "sus"))
        {
            pos += 3;
            int which = 4;
            if (startsWith(t, pos, "2") || startsWith(t, pos, "4"))
                which = t[pos++] - '0';
            clear(3);
            clear(4);
            set(which == 2 ? 2 : 5);
            continue;
        }
        if (startsWith(t, pos, "alt"))
        {
            pos += 3;
            clear(7); clear(2);
            set(1); set(3); set(8);
            continue;
        }
        if (startsWith(t, pos, "no") || startsWith(t, pos, "omit"))
        {
            pos += startsWith(t, pos, "no") ? 2 : 4;
            if (startsWith(t, pos, "3"))
            {
                clear(3); clear(4);
            }
            else if (startsWith(t, pos, "5"))
            {
                clear(6); clear(7); clear(8);
            }
            else
                return std::nullopt;
            ++pos;
            continue;
        }
        const bool add = startsWith(t, pos, "add");
        if (add)
            pos += 3;
        int accidental = 0;
        if (pos < t.size() && (t[pos] == 'b' || t[pos] == '#' || t[pos] == '+' || t[pos] == '-'))
            accidental = t[pos] == 'b' || t[pos] == '-' ? -1 : 1, ++pos;
        if (pos >= t.size() || !std::isdigit(static_cast<unsigned char>(t[pos])))
            return std::nullopt;
        size_t end = pos;
        while (end < t.size() && std::isdigit(static_cast<unsigned char>(t[end])))
            ++end;
        const int degree = std::stoi(t.substr(pos, end - pos));
        pos = end;
        int interval;
        switch (degree)
        {
        case 2: case 9: interval = 2; break;
        case 4: case 11: interval = 5; break;
        case 5: interval = 7; break;
        case 6: case 13: interval = 9; break;
        default: return std::nullopt;
        }
        if (!add && accidental == 0)
            return std::nullopt; // "C7 9": a bare number after the chord
        if (accidental != 0)
        {
            // An altered fifth replaces the fifth; an altered 9, 11 or 13 replaces it too.
            clear(interval);
            if (degree == 5)
                clear(7);
        }
        set((interval + accidental + 12) % 12);
    }

    Chord chord;
    chord.root = *root;
    chord.intervals = static_cast<std::uint16_t>(m | 1u);
    chord.bass = bass ? *bass : chord.root;
    return chord;
}

std::string chordName(const Chord& chord, bool preferFlats)
{
    if (chord.isNone())
        return {};
    std::string name = pitchClassName(chord.root, preferFlats) + chordSuffix(chord.intervals);
    if (chord.bass >= 0 && chord.bass != chord.root)
        name += "/" + pitchClassName(chord.bass, preferFlats);
    return name;
}

bool keyPrefersFlats(const std::vector<ChordNote>& notes)
{
    std::array<double, 12> chroma{};
    for (const auto& n : notes)
        if (std::isfinite(n.midi) && n.endSeconds > n.startSeconds && n.gain > 0.0)
            chroma[static_cast<size_t>(pitchClassOf(n.midi))] += (n.endSeconds - n.startSeconds) * n.gain;
    double best = -2.0;
    int tonic = 0;
    bool major = true;
    for (int k = 0; k < 12; ++k)
    {
        const double a = correlation(chroma, kMajorProfile, k);
        const double b = correlation(chroma, kMinorProfile, k);
        if (a > best)
        {
            best = a;
            tonic = k;
            major = true;
        }
        if (b > best)
        {
            best = b;
            tonic = k;
            major = false;
        }
    }
    // F, Bb, Eb, Ab, Db major; D, G, C, F, Bb, Eb minor
    static const bool flatMajor[12] = {false, true, false, true, false, true, false, false, true, false, true, false};
    static const bool flatMinor[12] = {true, false, true, true, false, true, false, true, false, false, true, false};
    return major ? flatMajor[tonic] : flatMinor[tonic];
}
} // namespace polyphonic
