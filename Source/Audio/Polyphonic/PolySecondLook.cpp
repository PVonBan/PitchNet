// A second look at what the learned detector found, once all of it is there: each note and each half-believed candidate
// is weighed again on its own evidence and on what sounds around it (was the key struck just before, does a louder note
// an octave or a twelfth below explain it, what starts with it), by a small tree model (PolySecondLookModel.h, learned
// by tools/polyphonic/research/second_look.py, whose features() this file must match).
#include "PolyInternal.h"
#include "PolySecondLookModel.h"
#include <array>

namespace polyphonic
{
namespace detail
{
namespace
{
struct Heard
{
    double start, end, midi, level;
};

double chance(const std::array<double, static_cast<size_t>(secondLook::kNumFeatures)>& x)
{
    double raw = secondLook::kInit;
    for (int k = 0; k < secondLook::kNumTrees; ++k)
    {
        int i = secondLook::kTreeStart[k];
        while (secondLook::kNodes[i].feature >= 0)
            i = x[static_cast<size_t>(secondLook::kNodes[i].feature)] <= secondLook::kNodes[i].threshold ? secondLook::kNodes[i].left : secondLook::kNodes[i].right;
        raw += static_cast<double>(secondLook::kRate) * secondLook::kNodes[i].value;
    }
    return 1.0 / (1.0 + std::exp(-raw));
}
} // namespace

void secondLookAt(const Context& ctx, const NoteEvidence& ev, std::vector<Candidate>& sure, std::vector<Candidate>& unsure)
{
    const Params& p = ctx.p;
    const int frames = static_cast<int>(ev.frameTimes.size());
    if (frames == 0 || ev.onset.size() != ev.note.size())
        return;
    const double hop = static_cast<double>(p.hop) / p.sampleRate;
    auto heard = [&](const Candidate& c) {
        std::vector<float> f = c.f0;
        std::sort(f.begin(), f.end());
        const size_t m = f.size() / 2;
        const double hz = f.size() % 2 == 1 ? f[m] : 0.5 * (static_cast<double>(f[m - 1]) + f[m]);
        const double level = std::sqrt(std::max(c.energy, 0.0) / c.length());
        return Heard{ c.start * hop, (c.end + 1) * hop, 69.0 + 12.0 * std::log2(hz / 440.0), level > 0.0 ? level : 1e-6 };
    };
    std::vector<Heard> there;
    for (const auto& c : sure)
        if (!c.f0.empty())
            there.push_back(heard(c));
    std::sort(there.begin(), there.end(), [](const Heard& a, const Heard& b) { return a.start < b.start; });

    auto weigh = [&](const Candidate& c, bool reported) {
        const Heard x = heard(c);
        const auto& t = ev.frameTimes;
        auto at = [&](double s) { return static_cast<int>(std::lower_bound(t.begin(), t.end(), s, [](float a, double b) { return static_cast<double>(a) < b; }) - t.begin()); };
        const int i = std::min(at(x.start - 0.03), frames - 1), j = std::max(at(x.end), i + 1), lo = std::max(0, i - 1), hi = std::min(frames, i + 6);
        const int key = std::clamp(static_cast<int>(std::floor(x.midi + 0.5)) - 21, 0, 87);
        auto cell = [&](const std::vector<float>& m, int f, int k) { return static_cast<double>(m[static_cast<size_t>(f) * 88 + static_cast<size_t>(k)]); };
        double mean = 0.0, most = 0.0, onset = 0.0, anyOnset = 0.0, before = 0.0;
        for (int f = i; f < j; ++f)
        {
            mean += cell(ev.note, f, key);
            most = std::max(most, cell(ev.note, f, key));
        }
        for (int f = lo; f < hi; ++f)
        {
            onset = std::max(onset, cell(ev.onset, f, key));
            for (int k = 0; k < 88; ++k)
                anyOnset = std::max(anyOnset, cell(ev.onset, f, k));
        }
        const int from = std::max(0, i - 4);
        for (int f = from; f < lo; ++f)
            before += cell(ev.note, f, key) / (lo - from);

        double ringing = 0, together = 0, over = 0, under = 0, twelfth = 0, beside = 0, parent = 0, lowest = x.midi, lastEnd = -1e9, lastStart = -1e9;
        std::vector<double> levels;
        for (const auto& o : there)
        {
            if (o.start >= x.end && o.start - x.start >= 0.035)
                break;
            if (o.start == x.start && o.midi == x.midi)
                continue;
            together += std::fabs(o.start - x.start) < 0.035;
            if (std::fabs(o.midi - x.midi) < 0.7 && o.start < x.start)
            {
                lastEnd = std::max(lastEnd, o.end);
                lastStart = std::max(lastStart, o.start);
            }
            if (!(o.start < x.end && o.end > x.start))
                continue;
            ++ringing;
            levels.push_back(o.level);
            lowest = ringing == 1 ? o.midi : std::min(lowest, o.midi);
            const int iv = static_cast<int>(std::floor(x.midi - o.midi + 0.5));
            over += iv == 12;
            under += iv == -12;
            twelfth += iv == 19;
            beside += std::abs(iv) == 1;
            if (iv == 12 || iv == 19 || iv == 24)
                parent = std::max(parent, o.level);
        }
        std::sort(levels.begin(), levels.end());
        return static_cast<float>(chance({ reported ? 1.0 : 0.0, mean / (j - i), most, onset, x.end - x.start, x.midi, anyOnset, before, ringing, together,
                                           std::min(9.0, x.start - lastEnd), std::min(9.0, x.start - lastStart), over, under, twelfth, beside,
                                           parent / x.level, levels.empty() ? 1.0 : levels[levels.size() / 2] / x.level, x.midi - lowest }));
    };

    // on the note assignment slider's scale: a note scores from the activation threshold up, a candidate below it
    const float th = p.activationThreshold, bar = p.secondLookBar;
    std::vector<Candidate> in, out;
    auto sort = [&](std::vector<Candidate>& from, bool reported) {
        for (auto& c : from)
        {
            bool real = reported;
            if (!c.f0.empty())
            {
                const float q = weigh(c, reported);
                real = q > bar;
                c.probability = real ? th + (1.0f - th) * (q - bar) / (1.0f - bar) : 0.98f * th * q / bar;
            }
            (real ? in : out).push_back(std::move(c));
        }
    };
    sort(sure, true);
    // A start taken back inside a note that sounds on was no new stroke: what it began is the rest of that note, not a hole in it.
    std::stable_sort(out.begin(), out.end(), [](const Candidate& a, const Candidate& b) { return a.start < b.start; });
    std::vector<Candidate> apart;
    for (auto& c : out)
    {
        Candidate* held = nullptr;
        for (auto& n : in)
            if (!c.f0.empty() && !n.f0.empty() && n.start < c.start && c.start - n.end <= 3 && c.end > n.end && std::fabs(n.midi() - c.midi()) < 0.7f)
                held = &n;
        const bool struckLater = std::any_of(in.begin(), in.end(), [&](const Candidate& n) { return n.start >= c.start && n.start <= c.end && !n.f0.empty() && std::fabs(n.midi() - c.midi()) < 0.7f; });
        if (held == nullptr || struckLater)
        {
            apart.push_back(std::move(c));
            continue;
        }
        for (int t = held->end + 1; t <= c.end; ++t)
        {
            const auto i = static_cast<size_t>(std::clamp(t - c.start, 0, c.length() - 1));
            held->f0.push_back(c.f0[std::min(i, c.f0.size() - 1)]);
            held->cents.push_back(c.cents[std::min(i, c.cents.size() - 1)]);
            held->strength.push_back(c.strength[std::min(i, c.strength.size() - 1)]);
        }
        held->end = c.end;
        held->energy += c.energy;
    }
    out = std::move(apart);
    sort(unsure, false);
    sure = std::move(in);
    unsure = std::move(out);
}
} // namespace detail
} // namespace polyphonic
