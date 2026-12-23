#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <math.h>

Adafruit_MPU6050 mpu;

const unsigned long SAMPLE_INTERVAL_MS = 50;
const unsigned long BAUD_RATE = 115200;

unsigned long nextSample = 0;
unsigned long sampleIndex = 0;
unsigned long consecutiveFailures = 0;

bool initializeSensor() {
  if (!mpu.begin()) {
    return false;
  }

  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);

  delay(100);
  return true;
}

bool validSensorReading(
  sensors_event_t &a,
  sensors_event_t &g
) {
  float values[6] = {
    a.acceleration.x,
    a.acceleration.y,
    a.acceleration.z,
    g.gyro.x,
    g.gyro.y,
    g.gyro.z
  };

  for (int i = 0; i < 6; i++) {
    if (!isfinite(values[i])) {
      return false;
    }
  }

  if (
    values[0] == 0 &&
    values[1] == 0 &&
    values[2] == 0
  ) {
    return false;
  }

  return true;
}

void setup() {
  Serial.begin(BAUD_RATE);
  Wire.begin();

  while (!initializeSensor()) {
    Serial.println("ERROR,MPU6050_NOT_FOUND");
    delay(1000);
  }

  Serial.println("MPU6050_STREAM_READY_50MS");

  Serial.println(
    "sample,t_ms,ax,ay,az,gx,gy,gz"
  );

  nextSample = millis();
}

void loop() {
  unsigned long now = millis();

  if ((long)(now - nextSample) < 0) {
    return;
  }

  unsigned long late = now - nextSample;

  if (late >= SAMPLE_INTERVAL_MS) {
    unsigned long missed = late / SAMPLE_INTERVAL_MS;
    sampleIndex += missed;
    nextSample += missed * SAMPLE_INTERVAL_MS;
  }

  nextSample += SAMPLE_INTERVAL_MS;

  unsigned long timestamp = millis();
  unsigned long index = sampleIndex++;

  sensors_event_t accel = {};
  sensors_event_t gyro = {};
  sensors_event_t temp = {};

  bool readOK = mpu.getEvent(&accel, &gyro, &temp);

  if (!readOK || !validSensorReading(accel, gyro)) {
    consecutiveFailures++;

    Serial.print("ERROR,INVALID_SENSOR,");
    Serial.print(index);
    Serial.print(",");
    Serial.println(timestamp);

    if (consecutiveFailures >= 3) {
      Serial.println("ERROR,SENSOR_RECOVERY");

      if (initializeSensor()) {
        Serial.println("SENSOR_RECOVERY_OK");
        consecutiveFailures = 0;
      } else {
        Serial.println("ERROR,SENSOR_RECOVERY_FAILED");
      }
    }

    return;
  }

  consecutiveFailures = 0;

  Serial.print(index);
  Serial.print(",");
  Serial.print(timestamp);
  Serial.print(",");

  Serial.print(accel.acceleration.x, 6);
  Serial.print(",");
  Serial.print(accel.acceleration.y, 6);
  Serial.print(",");
  Serial.print(accel.acceleration.z, 6);
  Serial.print(",");

  Serial.print(gyro.gyro.x, 6);
  Serial.print(",");
  Serial.print(gyro.gyro.y, 6);
  Serial.print(",");
  Serial.println(gyro.gyro.z, 6);
}
