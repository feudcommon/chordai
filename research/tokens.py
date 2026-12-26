"""Chord sequences as tokens for the Transformer: BOS, (chord, duration)*, EOS."""
from agent.audio import PITCHES, QUALITIES

PAD, BOS, EOS = 0, 1, 2
CHORDS = [f"{p}:{q}" for p in PITCHES for q in QUALITIES] + ["N"]
FIRST_CHORD = 3
FIRST_DUR = FIRST_CHORD + len(CHORDS)
CHUNK = 512          # CQT frames per model window (about 11.9 s)
STEP = 8             # frames per duration unit
MAX_STEPS = CHUNK // STEP
VOCAB = FIRST_DUR + MAX_STEPS
MAX_LEN = 2 * MAX_STEPS + 2
FRAME_S = 512 / 22050


def encode(frame_labels: list[str]) -> list[int]:
    """One label per CQT frame (up to CHUNK frames) -> token ids."""
    steps = [frame_labels[min(i + STEP // 2, len(frame_labels) - 1)]
             for i in range(0, len(frame_labels), STEP)]
    tokens, i = [BOS], 0
    while i < len(steps):
        j = i
        while j < len(steps) and steps[j] == steps[i]:
            j += 1
        tokens += [FIRST_CHORD + CHORDS.index(steps[i]), FIRST_DUR + j - i - 1]
        i = j
    return tokens + [EOS]


def decode(tokens: list[int]) -> list[tuple[str, int]]:
    """Token ids -> [(chord, frames)]. Malformed output from a weak model is skipped."""
    out, chord = [], None
    for t in tokens:
        if t == EOS:
            break
        if FIRST_CHORD <= t < FIRST_DUR:
            chord = CHORDS[t - FIRST_CHORD]
        elif t >= FIRST_DUR and chord is not None:
            out.append((chord, (t - FIRST_DUR + 1) * STEP))
            chord = None
    return out
