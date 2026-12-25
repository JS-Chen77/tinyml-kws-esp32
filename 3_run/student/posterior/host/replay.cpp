#include "posterior.h"
#include <cassert>
#include <cstdio>

int replay(unsigned first, unsigned background, unsigned command, unsigned start) {
  PosteriorHandler detector(35, 130, 1000, 10, first);
  int detected_at = -1;
  for (unsigned frame = 0; frame < start + 75; ++frame) {
    uint8_t scores[10] = {};
    scores[frame >= start && frame < start + 25 ? command : background] = 255;
    bool trigger = false;
    size_t top = 0;
    assert(detector.Handle(scores, frame * 20, &top, &trigger) == ESP_OK);
    if (first && trigger) assert(top == command);
    if (trigger && top == command) {
      assert(detected_at == -1);
      detected_at = frame;
    }
  }
  return detected_at;
}

int main() {
  for (unsigned bg = 0; bg < 2; ++bg) {
    for (unsigned command = 2; command < 10; ++command) {
      // Legacy cooldown delays the first case beyond the command and misses the second.
      assert(replay(0, bg, command, 35) == 67);
      assert(replay(0, bg, command, 70) == -1);
      assert(replay(2, bg, command, 35) == 52);
      assert(replay(2, bg, command, 70) == 87);
    }
  }
  puts("32 synthetic streams passed");
}
