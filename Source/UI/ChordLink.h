#pragma once

#include "../Audio/Polyphonic/PolyChords.h"

#include <functional>
#include <string>
#include <vector>

/**
 * One chord track, shared with a host that asks for it (Recorder 8). ARA only brings a host's chords to a plug-in; here the
 * plug-in's come back: what it detects in a polyphonic take, and what the user changes in its chord lane. The host's list is the
 * one both show. Two C functions, found by name in the plug-in's binary (ChordLink.cpp); message thread only; seconds are the
 * host timeline's. Other hosts never connect, and nothing changes for them.
 */
namespace chordlink
{
enum Kind
{
    detected = 0, // the take's chords: for where the host has none, and in place of what this take gave before
    edited = 1,   // the user's: in place of everything between `from` and `to`
    chosen = 2    // as detected, and in place of other takes' too
};

bool isConnected();
/** The host's chords, as last given. */
const std::vector<polyphonic::ChordSpan>& hostChords();
/** To the host. `source` tells one take from another. */
void send(Kind kind, double from, double to, const std::vector<polyphonic::ChordSpan>& chords, const std::string& source);

/** Called when the host's chords changed or it connected, until destroyed. */
class Listener
{
public:
    explicit Listener(std::function<void()> changed);
    ~Listener();
    Listener(const Listener&) = delete;
    Listener& operator=(const Listener&) = delete;
    std::function<void()> changed;
};

/** Chords as a player would write them: a sus chord beside a longer chord on the same root is that chord's ornament (D - Dsus2 - D
 *  is D), and equal neighbours are one. */
std::vector<polyphonic::ChordSpan> withoutOrnaments(std::vector<polyphonic::ChordSpan> chords);

/** Without the guesses: a chord named from one or two different notes with its root not among them (a riff on E and G is no C). */
std::vector<polyphonic::ChordSpan> withoutGuesses(std::vector<polyphonic::ChordSpan> chords, const std::vector<polyphonic::ChordNote>& notes);

/** Keeps the linker from leaving the two functions out of the plug-in. */
void keepExports();
} // namespace chordlink
