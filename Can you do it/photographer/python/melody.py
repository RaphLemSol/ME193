"""Melodies on the two speakers: built-in songs, your own notes, or one it makes up.

Notes are written like "C4 E4 G4 C5:2":
  letter A-G, optional # (sharp) or b (flat), optional octave (default 4),
  optional :beats (default 1, so C4:2 is twice as long, C4:0.5 half as long).
  R is a rest, e.g. "R:0.5".
Speaker 1 plays the tune, speaker 2 the same note an octave lower (fuller sound).
"""
import random
import re

NOTE_STEPS = {"C": -9, "D": -7, "E": -5, "F": -4, "G": -2, "A": 0, "B": 2}   # semitones from A
NOTE_RE = re.compile(r"\b([A-G]|R)([#b]?)([0-8]?)(?::(\d+(?:\.\d+)?))?(?![\w#])")
SEQ_RE = re.compile(r"(?:\b(?:[A-G][#b]?[0-8]?|R)(?::\d+(?:\.\d+)?)?(?![\w#])[\s,]*){3,}")

# Traditional / public-domain tunes.
SONGS = {
    "twinkle": ("Twinkle Twinkle Little Star",
                "C4 C4 G4 G4 A4 A4 G4:2 F4 F4 E4 E4 D4 D4 C4:2"),
    "ode": ("Ode to Joy",
            "E4 E4 F4 G4 G4 F4 E4 D4 C4 C4 D4 E4 E4:1.5 D4:0.5 D4:2"),
    "mary": ("Mary Had a Little Lamb",
             "E4 D4 C4 D4 E4 E4 E4:2 D4 D4 D4:2 E4 G4 G4:2 E4 D4 C4 D4 E4 E4 E4 E4 D4 D4 E4 D4 C4:2"),
    "birthday": ("Happy Birthday",
                 "G4:0.75 G4:0.25 A4 G4 C5 B4:2 G4:0.75 G4:0.25 A4 G4 D5 C5:2 "
                 "G4:0.75 G4:0.25 G5 E5 C5 B4 A4:2 F5:0.75 F5:0.25 E5 C5 D5 C5:2"),
    "jingle": ("Jingle Bells",
               "E4 E4 E4:2 E4 E4 E4:2 E4 G4 C4:1.5 D4:0.5 E4:4"),
    "scale": ("a C major scale", "C4 D4 E4 F4 G4 A4 B4 C5:2"),
    "robot": ("the robot jingle", "C5:0.5 E5:0.5 G5:0.5 C6:1 R:0.25 G5:0.5 C6:1.5"),
}
SONG_WORDS = {   # words people use -> song key (checked in this order)
    "robot jingle": "robot", "your jingle": "robot", "startup": "robot",
    "twinkle": "twinkle", "star": "twinkle", "ode": "ode", "joy": "ode", "beethoven": "ode",
    "mary": "mary", "lamb": "mary", "birthday": "birthday", "jingle": "jingle", "bells": "jingle",
    "christmas": "jingle", "scale": "scale",
}


def freq(letter, accidental="", octave=4):
    semis = NOTE_STEPS[letter] + {"#": 1, "b": -1}.get(accidental, 0) + 12 * (int(octave) - 4)
    return 440.0 * 2 ** (semis / 12)


def parse(notes):
    """'C4 E4:2 R' -> [(hz or 0 for a rest, beats), ...]"""
    out = []
    for letter, acc, octave, beats in NOTE_RE.findall(str(notes)):
        b = float(beats) if beats else 1.0
        out.append((0.0 if letter == "R" else freq(letter, acc, octave or 4), max(0.1, min(4.0, b))))
    return out


def find_notes(text):
    """The first run of 3+ notes written in a sentence ('play C4 E4 G4 please'), or ''."""
    m = SEQ_RE.search(str(text))
    return m.group(0).strip(" ,") if m else ""


def find_song(text):
    """Song key for a sentence that names one ('play happy birthday'), or ''."""
    t = str(text).lower()
    for word, key in SONG_WORDS.items():
        if re.search(rf"\b{word}\b", t):
            return key
    return ""


def compose(length=12, seed=None):
    """Make up a short, pleasant tune: a random walk on the C major pentatonic scale
    that starts and ends on C, with a few long notes."""
    rnd = random.Random(seed)
    scale = ["C4", "D4", "E4", "G4", "A4", "C5", "D5", "E5"]
    i, notes = 0, []
    for n in range(length - 1):
        i = max(0, min(len(scale) - 1, i + rnd.choice([-2, -1, -1, 1, 1, 2, 0])))
        beats = rnd.choice([0.5, 0.5, 1, 1, 1, 2]) if n % 4 != 3 else 2
        notes.append(scale[i] + ("" if beats == 1 else f":{beats:g}"))
    notes.append(rnd.choice(["C4:2", "C5:2"]))
    return " ".join(notes)
