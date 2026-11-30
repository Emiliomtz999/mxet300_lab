"""
buzzer.py - play beeps and tunes on a buzzer with a Raspberry Pi 5.

WIRING
    Buzzer + -> GPIO16 (pin 36)   (change BUZZER_PIN below if you like)
    Buzzer - -> GND    (pin 34)
    Any free GPIO works (GPIO2/3 are taken by the I2C servo driver).

SETUP
    gpiozero + lgpio come preinstalled on Raspberry Pi OS and work on the Pi 5
    (the old RPi.GPIO library does NOT work on the Pi 5):
        sudo apt install python3-gpiozero python3-lgpio

BUZZER TYPE (set PASSIVE below)
    PASSIVE = True  -> passive buzzer: you choose the pitch (frequency).
    PASSIVE = False -> active buzzer: it has a built-in tone, only on/off.

FUNCTIONS YOU CAN CALL
    beep(duration, freq)         one beep
    beep_times(count, ...)       several beeps in a row
    play_melody(melody, ...)     play a list of (note, seconds)
    play_song(song, beat)        play a list of (note, beats), punchy style
    start_tone(freq) / stop()    manual on/off control
    cleanup()                    release the GPIO pin when your program ends

PREMADE SOUNDS
    TWINKLE, ALERT, SUCCESS      use with play_melody()
    SONG                         the funky delivery tune, use with play_song()

EXAMPLE
    import buzzer
    buzzer.beep()                          # one short beep
    buzzer.play_melody(buzzer.SUCCESS)     # short "done" jingle
    buzzer.play_song(buzzer.SONG)          # funky delivery tune
    buzzer.cleanup()                       # always call this at the end
"""
import time
from gpiozero import PWMOutputDevice, DigitalOutputDevice

# ---- Settings you can change ------------------------------------------------
BUZZER_PIN = 16
PASSIVE = True
DEFAULT_FREQ = 1000   # Hz, used when no frequency is given
VOLUME = 0.5          # 0.0-1.0 duty cycle (passive buzzers only)
# -----------------------------------------------------------------------------

# Note frequencies (Hz). 0 = rest (silence).
NOTES = {
    "REST": 0,
    "G3": 196, "A3": 220, "B3": 247,
    "C4": 262, "D4": 294, "E4": 330, "F4": 349, "G4": 392, "A4": 440, "B4": 494,
    "C5": 523, "D5": 587, "E5": 659, "F5": 698, "G5": 784, "A5": 880, "B5": 988,
    "C6": 1047,
}

# ---- Premade sounds for play_melody(): lists of (note, seconds) -------------
TWINKLE = [
    ("C4", 0.4), ("C4", 0.4), ("G4", 0.4), ("G4", 0.4),
    ("A4", 0.4), ("A4", 0.4), ("G4", 0.8),
    ("F4", 0.4), ("F4", 0.4), ("E4", 0.4), ("E4", 0.4),
    ("D4", 0.4), ("D4", 0.4), ("C4", 0.8),
]
ALERT = [("A5", 0.15), ("REST", 0.05), ("A5", 0.15), ("REST", 0.05), ("A5", 0.3)]
SUCCESS = [("C5", 0.12), ("E5", 0.12), ("G5", 0.25)]

# ---- Funky delivery tune for play_song(): lists of (note, beats) ------------
INTRO = [
    ("C4", .5), ("C4", .5), ("REST", .5), ("C4", .5),
    ("G3", .5), ("A3", .5), ("B3", .5), ("C4", .5),
]

HOOK = [
    ("E4", .5), ("G4", .5), ("A4", 1), ("G4", .5), ("E4", .5), ("D4", 1),
    ("E4", .5), ("G4", .5), ("A4", .5), ("C5", .5), ("B4", 1), ("REST", 1),
]

ANSWER = [
    ("C5", .5), ("B4", .5), ("A4", .5), ("G4", .5), ("A4", 1), ("E4", 1),
    ("D4", .5), ("E4", .5), ("G4", .5), ("A4", .5), ("G4", 2),
]

FINALE = [
    ("C5", .5), ("D5", .5), ("E5", 1), ("D5", .5), ("C5", .5), ("G4", 1),
    ("E5", .5), ("G5", .5), ("E5", .5), ("D5", .5), ("C5", 3),
]

# Short version: one intro, one hook, then the ending
SONG = INTRO + HOOK + FINALE
# Full version: SONG_FULL = INTRO * 2 + HOOK + ANSWER + FINALE
# -----------------------------------------------------------------------------

_device = None  # the GPIO output; created the first time it's needed


def _get():
    """INTERNAL (you don't call this). Creates the buzzer GPIO output the first
    time it's needed and reuses it afterwards. Uses PWM for a passive buzzer
    (so pitch can change) or plain on/off for an active buzzer."""
    global _device
    if _device is None:
        if PASSIVE:
            _device = PWMOutputDevice(BUZZER_PIN, frequency=DEFAULT_FREQ, initial_value=0)
        else:
            _device = DigitalOutputDevice(BUZZER_PIN)
    return _device


def start_tone(freq=None):
    """Start a tone that keeps sounding until you call stop().

    Use this when you want manual control, e.g. play a sound while the rover
    is moving, then stop() when it finishes.

    freq: pitch in Hz (e.g. 440). If left out, DEFAULT_FREQ is used.
          Ignored for active buzzers (they only have one fixed tone).

    Example:
        buzzer.start_tone(880)
        ...do other things...
        buzzer.stop()
    """
    dev = _get()
    if PASSIVE:
        if not freq:
            freq = DEFAULT_FREQ
        dev.frequency = freq
        dev.value = VOLUME
    else:
        dev.on()


def stop():
    """Silence the buzzer immediately. Use after start_tone(), or to cut off
    any sound that's playing."""
    dev = _get()
    if PASSIVE:
        dev.value = 0
    else:
        dev.off()


def beep(duration=0.2, freq=None):
    """Play ONE beep, then stop. Pauses your program while it plays.

    duration: how long the beep lasts, in seconds (default 0.2).
    freq:     pitch in Hz (default DEFAULT_FREQ). Ignored for active buzzers.

    Examples:
        buzzer.beep()            # short default beep
        buzzer.beep(0.5, 880)    # 0.5 s at 880 Hz
    """
    start_tone(freq)
    time.sleep(duration)
    stop()


def beep_times(count=3, duration=0.15, gap=0.1, freq=None):
    """Play several identical beeps in a row (good for simple alerts).

    count:    how many beeps (default 3).
    duration: length of each beep in seconds (default 0.15).
    gap:      silence between beeps in seconds (default 0.1).
    freq:     pitch in Hz (default DEFAULT_FREQ). Ignored for active buzzers.

    Example:
        buzzer.beep_times(2, 0.3, 0.2, 660)   # two longer beeps at 660 Hz
    """
    for _ in range(count):
        beep(duration, freq)
        time.sleep(gap)


def play_melody(melody, tempo=1.0, gap=0.02):
    """Play a tune where each note has a length in SECONDS. Best for short
    jingles (SUCCESS, ALERT, TWINKLE). Pauses your program until it finishes.

    melody: list of (note, seconds). 'note' is a name from NOTES like "C4"
            ("REST" = silence) or a frequency in Hz like 440.
    tempo:  speed multiplier. 1.0 = normal, 1.5 = 50% faster, 0.5 = half speed.
    gap:    tiny silence after each note so repeated notes sound separate.

    Active buzzers can't change pitch, so they just pulse in the rhythm.

    Examples:
        buzzer.play_melody(buzzer.SUCCESS)
        buzzer.play_melody(buzzer.TWINKLE, tempo=1.5)
        buzzer.play_melody([("C4", 0.3), ("E4", 0.3), ("G4", 0.6)])
    """
    for note, length in melody:
        freq = NOTES[note] if isinstance(note, str) else note
        length = length / tempo
        if freq == 0:
            stop()
            time.sleep(length)
        else:
            start_tone(freq)
            time.sleep(length)
            stop()
            time.sleep(gap)


def play_song(song, beat=0.3):
    """Play a tune where each note has a length in BEATS. Best for longer songs
    like SONG, because you can speed up or slow down the whole song with one
    number. Pauses your program until it finishes.

    song: list of (note, beats). 'note' is a name from NOTES like "C4"
          ("REST" = silence) or a frequency in Hz like 440.
    beat: seconds per beat. 0.3 = normal, 0.2 = faster, 0.4 = slower.

    Each note sounds for 85% of its length, followed by a short gap, which
    gives the song a punchy, funky feel.

    Examples:
        buzzer.play_song(buzzer.SONG)              # normal speed
        buzzer.play_song(buzzer.SONG, beat=0.2)    # faster
    """
    for note, beats in song:
        freq = NOTES[note] if isinstance(note, str) else note
        seconds = beats * beat
        if freq == 0:
            stop()
            time.sleep(seconds)
        else:
            start_tone(freq)
            time.sleep(seconds * 0.85)
            stop()
            time.sleep(seconds * 0.15)
    stop()


def cleanup():
    """Release the GPIO pin. Call this ONCE when your program is finished
    (ideally in a try/finally) so the pin is freed and the buzzer is silent.

    Example:
        try:
            buzzer.play_song(buzzer.SONG)
        finally:
            buzzer.cleanup()
    """
    global _device
    if _device is not None:
        stop()
        _device.close()
        _device = None


if __name__ == "__main__":
    # Runs only when you do:  python3 buzzer.py   (a quick test of the song)
    try:
        print("Playing...")
        play_song(SONG)
        print("Done.")
    finally:
        cleanup()