#include "Arduino_RouterBridge.h"

// Two speakers, each with a 150 ohm resistor in series:
//   speaker A: D10 -> 150 ohm -> speaker -> GND
//   speaker B: D11 -> 150 ohm -> speaker -> GND
// The zephyr core gives every pin its own tone timer, so both can play at once.
const int PIN_A = 10;
const int PIN_B = 11;

void setTone(int pin, int freq, int ms) {
    if (freq <= 0) noTone(pin);
    else tone(pin, freq, ms);
}

void setup() {
    pinMode(PIN_A, OUTPUT);
    pinMode(PIN_B, OUTPUT);

    // Power-up check: beep A, beep B, then both together.
    tone(PIN_A, 1000, 150);
    delay(300);
    tone(PIN_B, 1500, 150);
    delay(300);
    tone(PIN_A, 1000, 300);
    tone(PIN_B, 1500, 300);
    delay(400);

    Bridge.begin();
    Bridge.provide("play_tone", play_tone);
    Bridge.provide("play_two", play_two);
    Bridge.provide("stop_tone", stop_tone);
}

void loop() {
}

// Same note on both speakers. Returns right away; stops itself after `ms`.
bool play_tone(int freq, int ms) {
    setTone(PIN_A, freq, ms);
    setTone(PIN_B, freq, ms);
    return true;
}

// Separate notes: freq_a on D10, freq_b on D11 (0 = silent).
bool play_two(int freq_a, int freq_b, int ms) {
    setTone(PIN_A, freq_a, ms);
    setTone(PIN_B, freq_b, ms);
    return true;
}

bool stop_tone() {
    noTone(PIN_A);
    noTone(PIN_B);
    return true;
}
