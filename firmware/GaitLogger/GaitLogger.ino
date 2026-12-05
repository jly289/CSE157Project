#include <LSM6DS3.h>
#include <Wire.h>

#define SAMPLE_RATE_HZ 104      
#define DURATION_S     20       
#define ACCEL_RANGE_G  8        
#define NUM_SAMPLES    (SAMPLE_RATE_HZ * DURATION_S)

LSM6DS3 myIMU(I2C_MODE, 0x6A);

static float    ax[NUM_SAMPLES];
static float    ay[NUM_SAMPLES];
static float    az[NUM_SAMPLES];
static uint32_t t_us[NUM_SAMPLES];

void drainSerialInput() {
  while (Serial.available()) {
    Serial.read();
  }
}

void record() {
  Serial.println("START");
  Serial.flush();

  const uint32_t period_us = 1000000UL / SAMPLE_RATE_HZ;
  uint32_t next = micros();

  for (uint16_t i = 0; i < NUM_SAMPLES; i++) {
    while ((int32_t)(micros() - next) < 0) {
      // nothing
    }
    next += period_us;

    t_us[i] = micros();
    ax[i] = myIMU.readFloatAccelX();
    ay[i] = myIMU.readFloatAccelY();
    az[i] = myIMU.readFloatAccelZ();
  }
}

void dump() {
  Serial.println("BEGIN");

  Serial.print("# sample_rate_hz=");  Serial.println(SAMPLE_RATE_HZ);
  Serial.print("# accel_range_g=");   Serial.println(ACCEL_RANGE_G);
  Serial.print("# num_samples=");     Serial.println(NUM_SAMPLES);

  Serial.println("sample,t_us,ax,ay,az");

  for (uint16_t i = 0; i < NUM_SAMPLES; i++) {
    Serial.print(i);                    Serial.print(',');
    Serial.print(t_us[i] - t_us[0]);    Serial.print(',');
    Serial.print(ax[i], 4);             Serial.print(',');
    Serial.print(ay[i], 4);             Serial.print(',');
    Serial.println(az[i], 4);
  }

  Serial.println("END");
}

void setup() {
  Serial.begin(115200);
  delay(500);

  pinMode(PD5, OUTPUT);
  digitalWrite(PD5, HIGH);
  delay(300);

  myIMU.settings.gyroEnabled     = 0;
  myIMU.settings.accelRange      = ACCEL_RANGE_G;
  myIMU.settings.accelSampleRate = SAMPLE_RATE_HZ;
  myIMU.settings.accelBandWidth  = 50;   

  if (myIMU.begin() != 0) {
    Serial.println("IMU initialization failed");
    while (1) {
    }
  }

  Serial.println("IMU initialization done.");
}

void loop() {
  static uint32_t lastReady = 0;

  if (Serial.available()) {
    drainSerialInput();
    record();
    dump();
    drainSerialInput();
    return;
  }

  if (millis() - lastReady > 1000) {
    Serial.println("READY");
    lastReady = millis();
  }
}
