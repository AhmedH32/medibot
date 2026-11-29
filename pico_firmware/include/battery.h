#pragma once
#include <stdint.h>
void     battery_init(void);
uint16_t battery_read_filtered(void);   // 16-sample non-blocking rolling average
void     battery_update(void);          // call at 10 Hz (1 ADC sample per tick)
uint8_t  battery_percent(void);         // 0..100, linear between code 2470 and 3240
