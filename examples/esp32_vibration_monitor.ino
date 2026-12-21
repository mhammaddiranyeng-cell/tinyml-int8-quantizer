// Minimal ESP32 / Arduino sketch using the exported int8 model.
// 1. python -m tinyq demo --out out
// 2. copy out/c/tinyq_model.h and out/c/tinyq_model.c next to this sketch
//    (rename tinyq_model.c to tinyq_model.cpp for the Arduino IDE if needed).
// 3. replace read_features() with your accelerometer + feature code
//    (same 16 features as tinyq/data.py: RMS, peak, crest, kurtosis, ... band energies).
#include "tinyq_model.h"

static void read_features(float *features) {
  // Placeholder: a "normal" machine feature vector. Replace with real sensor data.
  static const float demo[TINYQ_N_INPUTS] = {
      0.283f, 0.78f, 2.76f, 2.34f, -0.0281f, 0.237f, 3.45f, 1.77f, 1.71f, 1.99f, 2.17f, 2.27f, 2.23f, 2.26f, 2.16f, 2.17f};
  for (int i = 0; i < TINYQ_N_INPUTS; ++i) features[i] = demo[i];
}

void setup() { Serial.begin(115200); }

void loop() {
  float features[TINYQ_N_INPUTS];
  read_features(features);
  uint32_t t0 = micros();
  int cls = tinyq_predict(features);
  uint32_t dt = micros() - t0;
  Serial.printf("state=%s inference=%luus\n", tinyq_class_names[cls], (unsigned long)dt);
  delay(1000);
}
