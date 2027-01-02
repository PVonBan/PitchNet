# Finish the paperwork and tests of branch real-sets

For an outside agent (Jules / Gemini). Base branch: `real-sets` of PVonBan/PitchNet. Work on `gemini/real-sets-finish`, open a pull request **into `real-sets`**, never `master`.
You have no access to the owner's computers or to the recordings; nothing here needs them.

## Rules
- No change to how anything sounds or is detected. In `Source/` you may only fix what a test below proves wrong, and say so.
- Do not touch generated headers (`Poly*Model.h`), `Resources/models`, or `tools/polyphonic/research/train_notenet.py`.
- Never claim a test passed that you could not build or run: write "not run" and why. Report numbers only from this brief or from your own runs.
- Plain English in the docs, in the style of the text around it. One commit per item.

## Do
1. **Credits**, `THIRD_PARTY_NOTICES.txt`, in the form of the entries there. Look up authors and licence at the source and give the link; do not guess.
   URMP (Li et al. 2018), TinySOL (Cella et al. 2020), MusicNet (Thickstun et al. 2017), Expanded Groove MIDI Dataset (E-GMD), and the drum kits Virtuosity Drums, DRSKit,
   MuldjordKit, Big Rusty Drums, Swirly Drums. Say that they were learned from, and that none of the recordings is in the product. Only measured, never learned from:
   VocalSet, Choral Singing Dataset, Cantoria, FiloBass.
2. **Docs**, `docs/polyphonic-editing.md`, one short section each:
   - drum strokes (`PolyHits.cpp`, `PolyHitModel.h`, `research/learn_hits.py`, `evaluate_hits.py`). Score on a kit the model never heard, before -> now: Virtuosity 98.0 -> 98.4,
     DRS 91.4 -> 97.2, Muldjord 91.1 -> 97.1, Big Rusty 93.3 -> 96.8, Swirly 82.5 -> 90.7
   - scores on other instruments with the detector of 2027-01-01 (`evaluate_real.py`, `evaluate_voices.py`), F1: single orchestral notes 94.2, ensembles and solos (URMP) 83.3,
     concert recordings (MusicNet) 75.6, four singers 82.1, jazz bass 89.6
   - breath between a moved note's partials (`Params::breathHold`, `moved_notes.py`), dB against the real note, before -> now. All notes moved together: -12 st +5.4 -> +2.9,
     +12 st -6.8 -> -3.8. A note moved on its own: -12 st +5.6 -> +2.8, +5 st -18.9 -> -2.5, +12 st -50.8 -> -4.1. Tone, level and attack unchanged.
3. **Tests**, `tests/PolyphonicTests.cpp`, in the style of those there, with made-up sound only:
   - a note of partials plus steady noise moved +12 and -12, by itself and with everything: with `breathHold` 1 the noise between the partials stays within 6 dB of the
     unmoved note's density, with 0 it does not; the partials' levels are the same with both within 0.5 dB
   - `breathHold` changes nothing in a render without a pitch change
   - `findHits(..., true)` on silence and on a steady sine reports nothing, and on ten noise bursts 300 ms apart reports ten, each within 10 ms
4. **Report**, `docs/briefs/real-sets-finish.report.md`: what was done, what was run and its output, what was not run, anything that looked wrong.

## Done when
The tests build and pass on Linux (see `.github/workflows` and `tests/CMakeLists.txt`), and the pull request holds only the files named above.
