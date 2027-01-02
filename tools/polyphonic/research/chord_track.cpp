// The chord track of many note lists in one go, as the editor reads them (PolyChords.h): the detector's or the true notes.
//   g++ -O2 -std=c++17 chord_track.cpp ../../../Source/Audio/Polyphonic/Poly*.cpp -lpthread -o chord_track
//   chord_track JOBS      each line of JOBS: NOTES OUT BEAT_SECONDS GRID_ORIGIN [BASS_NOTES]   (BEAT_SECONDS 0: free time; -1: the tempo found)
// NOTES: lines "start end midi level" (seconds, level: the note's constant one). OUT: lines "start end root bass intervals margin fit name".
#include "../../../Source/Audio/Polyphonic/PolyChords.h"
#include "../../../Source/Audio/Polyphonic/PolyTempo.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
using namespace polyphonic;

int main(int argc, char** argv)
{
    if (argc < 2) { std::fprintf(stderr, "usage: chord_track JOBS\n"); return 2; }
    std::ifstream jobs(argv[1]);
    for (std::string line; std::getline(jobs, line);)
    {
        std::istringstream in(line);
        std::string notesPath, outPath;
        ChordOptions o;
        if (!(in >> notesPath >> outPath >> o.beatSeconds >> o.gridOriginSeconds)) continue;
        std::string bassPath;
        in >> bassPath;
        std::vector<ChordNote> notes, bass;
        std::vector<TempoOnset> onsets;
        for (const bool line : {true, false})
        {
        const auto& path = line ? bassPath : notesPath;
        if (path.empty()) continue;
        std::ifstream f(path);
        if (!f) { std::fprintf(stderr, "cannot read %s\n", path.c_str()); return 1; }
        for (double a, b, midi, level; f >> a >> b >> midi >> level;)
        {
            ChordNote n;
            n.startSeconds = a; n.endSeconds = b; n.midi = static_cast<float>(midi);
            n.levels.assign(static_cast<size_t>(std::max(1.0, std::ceil((b - a) / 0.01161))), static_cast<float>(level));
            n.levelStepSeconds = (b - a) / static_cast<double>(n.levels.size());
            n.constantLevel = true;
            if (line) { bass.push_back(std::move(n)); continue; }
            notes.push_back(std::move(n));
            onsets.push_back({a, std::log1p(level * level * static_cast<double>(notes.back().levels.size())), std::clamp((72.0 - midi) / 36.0, 0.0, 1.0)}); // (as tempoOnsets)
        }
        }
        if (o.beatSeconds < 0.0)
        {
            const auto e = estimateTempo(onsets);
            o.beatSeconds = e.found ? 60.0 / e.bpm : 0.0;
            o.gridOriginSeconds = e.found ? e.downbeatSeconds : 0.0;
        }
        std::ofstream out(outPath);
        out.precision(9);
        for (const auto& s : detectChords(notes, o, bass))
            out << s.startSeconds << ' ' << s.endSeconds << ' ' << s.chord.root << ' ' << s.chord.bass << ' ' << s.chord.intervals << ' ' << s.margin << ' ' << s.fit << ' ' << s.name << '\n';
    }
}
