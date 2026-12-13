// Robot Photographer: microcontroller (STM32) side.
//
// Only fast hardware work happens here; all the smart stuff is in Python.
// Functions Python can call through Bridge:
//   set_motor(speed)    turret motor, -100 (full one way) .. 100 (full other way)
//   stop_motor()        motor off
//   get_yaw()           turret angle in degrees since reset (counter-clockwise from above = +)
//   reset_yaw()         call the current direction 0 ("forward")
//   calibrate_gyro()    re-measure gyro bias (~2 s, turret must be still). Also runs at startup.
//   imu_ok()            true when the MPU6050 answers and calibration is finished
//   get_tilt()          degrees from level (the MPU6050 should lie flat on the turret)
//   get_light()         light sensor, 0 (dark) .. 1023 (bright)
//   get_analog(ch)      raw A0..A3 (ch 0..3), for checking wiring
//   get_button()        true while the button is held
//   button_presses()    number of presses since the last call (so short presses aren't missed)
//   draw(frame)         LED matrix frame from Python (Frame(...).to_board_bytes())
//   set_arm(speed)      arm (flag) motor, -100..100, same watchdog as the turret
//   stop_arm()          arm motor off
//   get_distance()      HC-SR04 in cm (-1 = no echo / out of range, -2 = Echo stuck high)
//   beep(freq, ms)      tone on speaker 1 (D10) (doesn't wait for it to finish)
//   beep2(freq, ms)     tone on speaker 2 (D11)
//
// Safety: the motor stops by itself if set_motor isn't called again within
// MOTOR_TIMEOUT_MS, so a crashed Python program can't leave the turret spinning.
//
// Wiring:
//   Cytron Maker Drive   M1A -> D3, M1B -> D5 (arm), M2A -> D6, M2B -> D9 (turret),
//                        VB+ -> UNO Q 5V, VB- -> GND
//   HC-SR04              VCC -> 5V, Trig -> D7, Echo -> 1k -> D8, 2k from D8 to GND
//   Speaker 1            D10 -> 270 ohm -> speaker -> GND
//   Speaker 2            D11 -> resistor -> speaker -> GND
//   MPU6050              VCC -> 3.3V, GND, SDA, SCL (flat on the turret; chip side down, see MPU_UPSIDE_DOWN)
//   Light (photoresistor) leg 1 -> 3.3V, leg 2 -> A0, 10k from A0 to GND
//   Button               D2 <-> GND (internal pull-up)

#include "Arduino_RouterBridge.h"
#include "Arduino_LED_Matrix.h"
#include <Wire.h>
#include <vector>

// ---------- Pins ----------
// Turret (head) on Cytron M2, arm on Cytron M1 (swapped 2026-12-12).
const int MOTOR_A = 6;
const int MOTOR_B = 9;
const int ARM_A = 3;
const int ARM_B = 5;
const int TRIG_PIN = 7;
const int ECHO_PIN = 8;
const int SPEAKER_PIN = 10;
const int SPEAKER2_PIN = 11;
const int BUTTON_PIN = 2;
const int LIGHT_PIN = A0;

// If set_motor(50) turns the turret clockwise (seen from above), set this to true
// so positive speed and positive yaw agree (both counter-clockwise).
const bool MOTOR_REVERSED = false;

// ---------- MPU6050 ----------
// The MPU6050 is mounted chip side DOWN. Turning it over (180 deg about its X axis)
// flips the Y and Z axes, so this flips them back: yaw stays + counter-clockwise
// (seen from above) and tilt reads ~0 when it lies flat. Set false if you mount it chip up.
const bool MPU_UPSIDE_DOWN = true;
const uint8_t MPU_ADDR = 0x68;
const float GYRO_LSB_PER_DPS = 32.8;   // +-1000 deg/s
const float ACCEL_LSB_PER_G = 4096.0;  // +-8 g
const unsigned long CALIBRATION_MS = 2000;

float gyroBiasZ = 0, yawDeg = 0, tiltDeg = 0;
bool imuOk = false;
unsigned long lastInit = 0, lastImuMicros = 0;
bool calibrating = false;
unsigned long calibrationStart = 0;
float calibrationSum = 0;
long calibrationCount = 0;

// ---------- Motor ----------
const unsigned long MOTOR_TIMEOUT_MS = 400;
unsigned long lastMotorCmd = 0;
bool motorOn = false;
unsigned long lastArmCmd = 0;
bool armOn = false;
const unsigned long ECHO_TIMEOUT_US = 30000;

// ---------- Button ----------
const unsigned long DEBOUNCE_MS = 30;
bool buttonDown = false;
unsigned long buttonChanged = 0;
int pressCount = 0;

// ---------- LED matrix ----------
const int FRAME_SIZE = 8 * 13;
Arduino_LED_Matrix matrix;
uint8_t frame[FRAME_SIZE] = {0};

// =====================================================================
// MPU6050
// =====================================================================

void writeReg(uint8_t reg, uint8_t value) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(reg);
    Wire.write(value);
    Wire.endTransmission();
}

// Runs at startup and again whenever the sensor stops answering (loose wire,
// or a voltage dip when the motor starts).
void initMpu() {
    writeReg(0x6B, 0x00);  // wake up
    writeReg(0x1B, 0x10);  // gyro +-1000 deg/s
    writeReg(0x1C, 0x10);  // accel +-8 g
    writeReg(0x1A, 0x03);  // ~44 Hz low-pass against motor vibration
    lastInit = millis();
}

void startCalibration() {
    calibrating = true;
    calibrationStart = millis();
    calibrationSum = 0;
    calibrationCount = 0;
}

bool readImu(float &ax, float &ay, float &az, float &gz) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(0x3B);
    if (Wire.endTransmission(false) != 0) return false;
    if (Wire.requestFrom(MPU_ADDR, (uint8_t)14) != 14) return false;
    int16_t raw[7];
    for (int i = 0; i < 7; i++) raw[i] = (Wire.read() << 8) | Wire.read();
    if (raw[0] == 0 && raw[1] == 0 && raw[2] == 0) return false;  // asleep
    ax = raw[0] / ACCEL_LSB_PER_G;
    ay = raw[1] / ACCEL_LSB_PER_G;
    az = raw[2] / ACCEL_LSB_PER_G;
    gz = raw[6] / GYRO_LSB_PER_DPS;
    if (MPU_UPSIDE_DOWN) {
        ay = -ay;
        az = -az;
        gz = -gz;
    }
    return true;
}

void updateImu() {
    float ax, ay, az, gz;
    unsigned long nowUs = micros();
    float dt = (nowUs - lastImuMicros) / 1e6;
    lastImuMicros = nowUs;

    if (!readImu(ax, ay, az, gz)) {
        imuOk = false;
        if (millis() - lastInit > 500) initMpu();
        return;
    }
    imuOk = true;

    if (calibrating) {
        calibrationSum += gz;
        calibrationCount++;
        if (millis() - calibrationStart >= CALIBRATION_MS) {
            if (calibrationCount > 0) gyroBiasZ = calibrationSum / calibrationCount;
            calibrating = false;
            yawDeg = 0;
        }
        return;
    }
    if (dt > 0 && dt < 0.1) yawDeg += (gz - gyroBiasZ) * dt;
    tiltDeg = atan2(sqrt(ax * ax + ay * ay), az) * 180.0 / PI;
}

// =====================================================================
// Motor (Cytron Maker Drive: PWM on A = one way, PWM on B = other way)
// =====================================================================

void motorOff() {
    analogWrite(MOTOR_A, 0);
    analogWrite(MOTOR_B, 0);
    motorOn = false;
}

void set_motor(int speed) {
    speed = constrain(speed, -100, 100);
    if (MOTOR_REVERSED) speed = -speed;
    int pwm = map(abs(speed), 0, 100, 0, 255);
    analogWrite(MOTOR_A, speed > 0 ? pwm : 0);
    analogWrite(MOTOR_B, speed < 0 ? pwm : 0);
    motorOn = speed != 0;
    lastMotorCmd = millis();
}

void stop_motor() { motorOff(); }

void armOff() {
    analogWrite(ARM_A, 0);
    analogWrite(ARM_B, 0);
    armOn = false;
}

void set_arm(int speed) {
    speed = constrain(speed, -100, 100);
    int pwm = map(abs(speed), 0, 100, 0, 255);
    analogWrite(ARM_A, speed > 0 ? pwm : 0);
    analogWrite(ARM_B, speed < 0 ? pwm : 0);
    armOn = speed != 0;
    lastArmCmd = millis();
}

void stop_arm() { armOff(); }

// =====================================================================
// HC-SR04 and speaker
// =====================================================================

bool waitForEcho(int level, unsigned long start) {
    while (digitalRead(ECHO_PIN) != level) {
        if (micros() - start > ECHO_TIMEOUT_US) return false;
    }
    return true;
}

float get_distance() {
    if (digitalRead(ECHO_PIN) == HIGH) return -2;
    digitalWrite(TRIG_PIN, LOW);
    delayMicroseconds(2);
    digitalWrite(TRIG_PIN, HIGH);
    delayMicroseconds(10);
    digitalWrite(TRIG_PIN, LOW);
    unsigned long t0 = micros();
    if (!waitForEcho(HIGH, t0)) return -1;
    unsigned long rise = micros();
    if (!waitForEcho(LOW, rise)) return -1;
    return (micros() - rise) / 58.0;  // 58 us of round trip per cm
}

bool beepOn(int pin, int freq, int ms) {
    if (freq <= 0 || ms <= 0) {
        noTone(pin);
        return true;
    }
    tone(pin, constrain(freq, 50, 10000), constrain(ms, 1, 3000));
    return true;
}

bool beep(int freq, int ms) { return beepOn(SPEAKER_PIN, freq, ms); }
bool beep2(int freq, int ms) { return beepOn(SPEAKER2_PIN, freq, ms); }

// =====================================================================
// Sensors and IMU for Python
// =====================================================================

float get_yaw() { return yawDeg; }
bool reset_yaw() { yawDeg = 0; return true; }
float get_tilt() { return tiltDeg; }
bool calibrate_gyro() { motorOff(); startCalibration(); return true; }
bool imu_ok() { return imuOk && !calibrating; }
int get_light() { return analogRead(LIGHT_PIN); }

// Wiring check: raw reading of A0..A3 (A4/A5 are skipped: they may share the I2C pins).
int get_analog(int ch) {
    const int pins[] = {A0, A1, A2, A3};
    if (ch < 0 || ch > 3) return -1;
    return analogRead(pins[ch]);
}
bool get_button() { return buttonDown; }

int button_presses() {
    int n = pressCount;
    pressCount = 0;
    return n;
}

void draw(std::vector<uint8_t> newFrame) {
    size_t len = min(newFrame.size(), (size_t)FRAME_SIZE);
    memcpy(frame, newFrame.data(), len);
    matrix.draw(frame);
}

// =====================================================================

void setup() {
    pinMode(MOTOR_A, OUTPUT);
    pinMode(MOTOR_B, OUTPUT);
    motorOff();
    pinMode(ARM_A, OUTPUT);
    pinMode(ARM_B, OUTPUT);
    armOff();
    pinMode(TRIG_PIN, OUTPUT);
    digitalWrite(TRIG_PIN, LOW);
    pinMode(ECHO_PIN, INPUT);
    pinMode(SPEAKER_PIN, OUTPUT);
    pinMode(SPEAKER2_PIN, OUTPUT);
    pinMode(BUTTON_PIN, INPUT_PULLUP);

    matrix.begin();
    matrix.setGrayscaleBits(3);
    matrix.clear();

    Wire.begin();
    initMpu();
    delay(100);
    lastImuMicros = micros();
    startCalibration();  // keep the turret still for 2 s after the app starts

    Bridge.begin();
    // provide_safe: each call runs between loop() passes, so Python never sees
    // yaw or the button count halfway through an update.
    Bridge.provide_safe("set_motor", set_motor);
    Bridge.provide_safe("stop_motor", stop_motor);
    Bridge.provide_safe("get_yaw", get_yaw);
    Bridge.provide_safe("reset_yaw", reset_yaw);
    Bridge.provide_safe("calibrate_gyro", calibrate_gyro);
    Bridge.provide_safe("imu_ok", imu_ok);
    Bridge.provide_safe("get_tilt", get_tilt);
    Bridge.provide_safe("get_light", get_light);
    Bridge.provide_safe("get_analog", get_analog);
    Bridge.provide_safe("get_button", get_button);
    Bridge.provide_safe("button_presses", button_presses);
    Bridge.provide_safe("draw", draw);
    Bridge.provide_safe("set_arm", set_arm);
    Bridge.provide_safe("stop_arm", stop_arm);
    Bridge.provide_safe("get_distance", get_distance);
    Bridge.provide_safe("beep", beep);
    Bridge.provide_safe("beep2", beep2);
}

void loop() {
    // Debounced button with a press counter
    bool raw = digitalRead(BUTTON_PIN) == LOW;
    if (raw != buttonDown && millis() - buttonChanged > DEBOUNCE_MS) {
        buttonDown = raw;
        buttonChanged = millis();
        if (buttonDown) pressCount++;
    }

    // Motor watchdog
    if (motorOn && millis() - lastMotorCmd > MOTOR_TIMEOUT_MS) motorOff();
    if (armOn && millis() - lastArmCmd > MOTOR_TIMEOUT_MS) armOff();

    updateImu();
    delay(5);  // ~200 Hz
}
