#pragma once
// Solid-color helpers. Pure computation (no hardware calls).

#include <stdint.h>

namespace wb {

struct Rgb { uint8_t r, g, b; };

inline uint8_t scale8(uint8_t v, uint8_t s) { return (uint8_t)(((uint16_t)v * s + 127) / 255); }

// Fill the whole strip with one color at the given brightness (0-255).
inline void fill_solid(Rgb c, uint8_t brightness, Rgb* out, int n) {
  Rgb s = {scale8(c.r, brightness), scale8(c.g, brightness), scale8(c.b, brightness)};
  for (int i = 0; i < n; i++) out[i] = s;
}

}  // namespace wb