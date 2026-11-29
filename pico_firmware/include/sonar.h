#pragma once
#include <stdint.h>
void    sonar_init(void);
void    sonar_tick(void);        // every 60 ms: alternating dedicated L (GP18) / R (GP21) triggers
uint8_t sonar_min_cm(void);      // min of both, 255 = nothing in range
