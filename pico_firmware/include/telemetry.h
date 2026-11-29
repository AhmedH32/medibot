#pragma once
#include <stdbool.h>
void telemetry_send(bool motor_stalled);   // 10-byte 0x55 frame (int16 ticks), call every 100 ms
