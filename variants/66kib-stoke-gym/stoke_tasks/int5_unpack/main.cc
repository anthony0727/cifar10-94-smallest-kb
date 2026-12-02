#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern "C" int32_t unpack5(uint64_t word, uint32_t index);

static uint64_t mix(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

int main(int argc, char** argv) {
  int n = argc > 1 ? atoi(argv[1]) : 1024;
  int64_t acc = 0;
  for (int i = 0; i < n; ++i) {
    uint64_t word = mix((uint64_t)i + 0x12345678ULL);
    uint32_t index = (uint32_t)i & 7u;
    acc += unpack5(word, index);
  }
  printf("%lld\n", (long long)acc);
  return 0;
}
