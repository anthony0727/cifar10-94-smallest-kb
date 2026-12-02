#include <stdint.h>

extern "C" int32_t unpack5(uint64_t word, uint32_t index) {
  uint32_t shift = (index & 7u) * 5u;
  uint32_t raw = (uint32_t)((word >> shift) & 31u);
  return (raw & 16u) ? (int32_t)(raw - 32u) : (int32_t)raw;
}
