"""
buzzer.py - play beeps and tunes on a buzzer with a Raspberry Pi 5.

Wiring:
    Buzzer + -> GPIO17 (pin 11)   (change BUZZER_PIN below if you like)
    Buzzer - -> GND    (pin 9)
Any free GPIO works (GPIO2/3 are taken by the I2C servo driver).

Setup (gpiozero + lgpio come preinstalled on Raspberry Pi OS and work on the Pi 5;
the old RPi.GPIO library does NOT work on the Pi 5):
    sudo apt install python3-gpiozero python3-lgpio

PASSIVE = True  -> passive buzzer: you choose the pitch (frequency).
PASSIVE = False -> active buzzer: it has a built-in tone, only on/off.

Usage:
    import buzzer
    buzzer.beep()                    # one short beep
    buzzer.beep(0.5, 880)            # 0.5 s at 880 Hz (passive only)
    buzzer.play_melody(buzzer.TWINKLE)
    buzzer.play_song(buzzer.SONG)    # the funky delivery tune
    buzzer.stop()
"""
import time
from gpiozero import PWMOutputDevice, DigitalOutputDevice

# ---- Settings you can change ------------------------------------------------
BUZZER_PIN = 17
PASSIVE = True
DEFAULT_FREQ = 1000   # Hz, used when no frequency is given
VOLUME = 0.5          # 0.0-1.0 duty cycle (passive buzzers only)
# -----------------------------------------------------------------------------

# Note frequencies (Hz). 0 = rest.
NOTES = {
    "REST": 0,
    "G3": 196, "A3": 220, "B3": 247,
    "C4": 262, "D4": 294, "E4": 330, "F4": 349, "G4": 392, "A4": 440, "B4": 494,
    "C5": 523, "D5": 587, "E5": 659, "F5": 698, "G5": 784, "A5": 880, "B5": 988,
    "C6": 1047,
}

# Example melodies: lists of (note, seconds)
TWINKLE = [
    ("C4", 0.4), ("C4", 0.4), ("G4", 0.4), ("G4", 0.4),
    ("A4", 0.4), ("A4", 0.4), ("G4", 0.8),
    ("F4", 0.4), ("F4", 0.4), ("E4", 0.4), ("E4", 0.4),
    ("D4", 0.4), ("D4", 0.4), ("C4", 0.8),
]
ALERT = [("A5", 0.15), ("REST", 0.05), ("A5", 0.15), ("REST", 0.05), ("A5", 0.3)]
SUCCESS = [("C5", 0.12), ("E5", 0.12), ("G5", 0.25)]

# ---- Funky delivery tune (lists of (note, beats); see play_song) -------------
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

_device = None


def _get():
    global _device
    if _device is None:
        if PASSIVE:
            _device = PWMOutputDevice(BUZZER_PIN, frequency=DEFAULT_FREQ, initial_value=0)
        else:
            _device = DigitalOutputDevice(BUZZER_PIN)
    return _device


def start_tone(freq=None):
    """Start sounding continuously (call stop() to end)."""
    dev = _get()
    if PASSIVE:
        if not freq:
            freq = DEFAULT_FREQ
        dev.frequency = freq
        dev.value = VOLUME
    else:
        dev.on()


def stop():
    dev = _get()
    if PASSIVE:
        dev.value = 0
    else:
        dev.off()


def beep(duration=0.2, freq=None):
    """One beep. freq is ignored for active buzzers."""
    start_tone(freq)
    time.sleep(duration)
    stop()


def beep_times(count=3, duration=0.15, gap=0.1, freq=None):
    for _ in range(count):
        beep(duration, freq)
        time.sleep(gap)


def play_melody(melody, tempo=1.0, gap=0.02):
    """Play a list of (note_name_or_Hz, seconds). tempo>1 is faster.
    Active buzzers can't change pitch, so they just pulse in the rhythm."""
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
    """Play a list of (note_name_or_Hz, beats). beat = seconds per beat
    (0.2 is faster, 0.4 is slower). Each note sounds for 85% of its length,
    then a short gap for a punchy feel."""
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
    global _device
    if _device is not None:
        stop()
        _device.close()
        _device = None


if __name__ == "__main__":
    try:
        print("Playing...")
        play_song(SONG)
        print("Done.")
    finally:
        cleanup()