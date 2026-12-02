"""
buzzer.py - music on one buzzer and beeps on a second buzzer (Raspberry Pi 5).

TWO BUZZERS, ONE FILE
    MUSIC buzzer  (GPIO16) -> plays notes, melodies, and songs
    BEEPER buzzer (GPIO25) -> plays beeps, or a sound for a set amount of time

WIRING
    Music buzzer:   + -> GPIO16 (pin 36)    - -> GND (pin 34)
    Beeper buzzer:  + -> GPIO25 (pin 22)    - -> GND (pin 20)
    (GPIO2/3 are taken by the I2C servo driver, so avoid those pins.)

SETUP
    gpiozero + lgpio come preinstalled on Raspberry Pi OS and work on the Pi 5
    (the old RPi.GPIO library does NOT work on the Pi 5):
        sudo apt install python3-gpiozero python3-lgpio

BUZZER TYPES (set in the settings below)
    PASSIVE = True  -> passive buzzer (open bottom): you choose the pitch.
    PASSIVE = False -> active buzzer (sealed bottom): one fixed tone, on/off.
    The music buzzer must be passive to play different notes.

FUNCTIONS FOR THE MUSIC BUZZER (GPIO16)
    play_song(song, beat)        play a list of (note, beats), punchy style
    play_melody(melody, ...)     play a list of (note, seconds)
    start_tone(freq) / stop()    hold a single note on, then off

FUNCTIONS FOR THE BEEPER BUZZER (GPIO25)
    beep(duration)               one beep (pauses your program while it plays)
    beep_times(count, ...)       several beeps in a row (pauses your program)
    sound_for(seconds)           sound for a set time WITHOUT pausing your program
    beeper_on() / beeper_off()   manual on/off control

BOTH
    cleanup()                    release both GPIO pins when your program ends

PREMADE SOUNDS
    TWINKLE, ALERT, SUCCESS      use with play_melody()
    SONG                         the funky delivery tune, use with play_song()

EXAMPLE
    import buzzer
    buzzer.play_song(buzzer.SONG)          # funky tune on the music buzzer
    buzzer.beep()                          # one short beep on the beeper
    buzzer.sound_for(5)                    # beeper sounds for 5 s in the background
    buzzer.cleanup()                       # always call this at the end
"""
import threading
import time
from gpiozero import PWMOutputDevice, DigitalOutputDevice

# ---- Settings you can change ------------------------------------------------
# Music buzzer
MUSIC_PIN = 16
MUSIC_PASSIVE = True
MUSIC_DEFAULT_FREQ = 1000   # Hz, used when no frequency is given
MUSIC_VOLUME = 0.5          # 0.0-1.0 duty cycle (passive buzzers only)

# Beeper buzzer
BEEPER_PIN = 25
BEEPER_PASSIVE = False      # False = active buzzer, True = passive buzzer
BEEPER_DEFAULT_FREQ = 1000  # Hz, only used for a passive beeper
BEEPER_VOLUME = 0.5         # 0.0-1.0 duty cycle (passive beeper only)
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

_music_device = None    # music buzzer GPIO output; created when first needed
_beeper_device = None   # beeper buzzer GPIO output; created when first needed
_beeper_timer = None    # background timer used by sound_for()


# =============================================================================
# MUSIC BUZZER (GPIO16)
# =============================================================================

def _get_music():
    """INTERNAL (you don't call this). Creates the music buzzer GPIO output the
    first time it's needed and reuses it afterwards. Uses PWM for a passive
    buzzer (so pitch can change) or plain on/off for an active buzzer."""
    global _music_device
    if _music_device is None:
        if MUSIC_PASSIVE:
            _music_device = PWMOutputDevice(
                MUSIC_PIN, frequency=MUSIC_DEFAULT_FREQ, initial_value=0)
        else:
            _music_device = DigitalOutputDevice(MUSIC_PIN)
    return _music_device


def start_tone(freq=None):
    """MUSIC buzzer: start a note that keeps sounding until you call stop().

    Use this when you want manual control, e.g. play a note while the rover
    is moving, then stop() when it finishes.

    freq: pitch in Hz (e.g. 440). If left out, MUSIC_DEFAULT_FREQ is used.
          Ignored for active buzzers (they only have one fixed tone).

    Example:
        buzzer.start_tone(880)
        ...do other things...
        buzzer.stop()
    """
    dev = _get_music()
    if MUSIC_PASSIVE:
        if not freq:
            freq = MUSIC_DEFAULT_FREQ
        dev.frequency = freq
        dev.value = MUSIC_VOLUME
    else:
        dev.on()


def stop():
    """MUSIC buzzer: silence it immediately. Use after start_tone(), or to cut
    off any music that's playing."""
    dev = _get_music()
    if MUSIC_PASSIVE:
        dev.value = 0
    else:
        dev.off()


def play_melody(melody, tempo=1.0, gap=0.02):
    """MUSIC buzzer: play a tune where each note has a length in SECONDS. Best
    for short jingles (SUCCESS, ALERT, TWINKLE). Pauses your program until it
    finishes.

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
    """MUSIC buzzer: play a tune where each note has a length in BEATS. Best
    for longer songs like SONG, because you can speed up or slow down the whole
    song with one number. Pauses your program until it finishes.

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


# =============================================================================
# BEEPER BUZZER (GPIO25)
# =============================================================================

def _get_beeper():
    """INTERNAL (you don't call this). Creates the beeper buzzer GPIO output
    the first time it's needed and reuses it afterwards."""
    global _beeper_device
    if _beeper_device is None:
        if BEEPER_PASSIVE:
            _beeper_device = PWMOutputDevice(
                BEEPER_PIN, frequency=BEEPER_DEFAULT_FREQ, initial_value=0)
        else:
            _beeper_device = DigitalOutputDevice(BEEPER_PIN)
    return _beeper_device


def beeper_on(freq=None):
    """BEEPER buzzer: turn it on and leave it on until you call beeper_off().

    freq: pitch in Hz (passive beeper only; ignored for an active beeper).

    Example:
        buzzer.beeper_on()
        ...do other things...
        buzzer.beeper_off()
    """
    dev = _get_beeper()
    if BEEPER_PASSIVE:
        dev.frequency = freq or BEEPER_DEFAULT_FREQ
        dev.value = BEEPER_VOLUME
    else:
        dev.on()


def beeper_off():
    """BEEPER buzzer: turn it off immediately. Also cancels a sound_for() that
    is still running."""
    global _beeper_timer
    if _beeper_timer is not None:
        _beeper_timer.cancel()
        _beeper_timer = None
    dev = _get_beeper()
    if BEEPER_PASSIVE:
        dev.value = 0
    else:
        dev.off()


def beep(duration=0.2, freq=None):
    """BEEPER buzzer: play ONE beep, then stop. Pauses your program while it
    plays.

    duration: how long the beep lasts, in seconds (default 0.2).
    freq:     pitch in Hz (passive beeper only).

    Examples:
        buzzer.beep()        # short default beep
        buzzer.beep(0.5)     # half-second beep
    """
    beeper_on(freq)
    time.sleep(duration)
    beeper_off()


def beep_times(count=3, duration=0.15, gap=0.1, freq=None):
    """BEEPER buzzer: play several identical beeps in a row (good for simple
    alerts). Pauses your program while it plays.

    count:    how many beeps (default 3).
    duration: length of each beep in seconds (default 0.15).
    gap:      silence between beeps in seconds (default 0.1).
    freq:     pitch in Hz (passive beeper only).

    Example:
        buzzer.beep_times(2, 0.3, 0.2)   # two longer beeps
    """
    for _ in range(count):
        beep(duration, freq)
        time.sleep(gap)


def sound_for(seconds, freq=None):
    """BEEPER buzzer: sound for a set number of seconds and return
    IMMEDIATELY, so your code (servo moves, driving, etc.) keeps running while
    it sounds. The beeper shuts itself off when the time is up. Calling
    beeper_off() ends it early.

    seconds: how long the sound lasts.
    freq:    pitch in Hz (passive beeper only).

    Example:
        buzzer.sound_for(5)    # sounds for 5 seconds in the background
    """
    global _beeper_timer
    beeper_off()                       # cancel any sound already running
    beeper_on(freq)
    _beeper_timer = threading.Timer(seconds, beeper_off)
    _beeper_timer.daemon = True
    _beeper_timer.start()


# =============================================================================
# BOTH
# =============================================================================

def cleanup():
    """Release both GPIO pins. Call this ONCE when your program is finished
    (ideally in a try/finally) so the pins are freed and both buzzers are
    silent.

    Example:
        try:
            buzzer.play_song(buzzer.SONG)
        finally:
            buzzer.cleanup()
    """
    global _music_device, _beeper_device
    if _music_device is not None:
        stop()
        _music_device.close()
        _music_device = None
    if _beeper_device is not None:
        beeper_off()
        _beeper_device.close()
        _beeper_device = None


if __name__ == "__main__":
    # Runs only when you do:  python3 buzzer.py   (a quick test of both buzzers)
    try:
        print("Beeper: three beeps...")
        beep_times(3)
        time.sleep(0.5)
        print("Music: playing the song...")
        play_song(SONG)
        print("Beeper: sound for 2 seconds...")
        sound_for(0.5)
        time.sleep(3)
        print("Done.")
    finally:
        cleanup()
