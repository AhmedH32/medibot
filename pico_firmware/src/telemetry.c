#include <math.h>
#include "hardware/uart.h"
#include "telemetry.h"
#include "protocol_defs.h"
#include "encoders.h"
#include "imu.h"
#include "sonar.h"
#include "battery.h"

static int32_t last[2];

static int8_t clamp_i8(int32_t v)   { return v > 127 ? 127 : (v < -128 ? -128 : (int8_t)v); }
static int16_t clamp_i16(int32_t v) { return v > 32767 ? 32767 : (v < -32768 ? -32768 : (int16_t)v); }
static int8_t angle_i8(float a)     { return clamp_i8((int32_t)lroundf(a > 90.0f ? 90.0f : (a < -90.0f ? -90.0f : a))); }

void telemetry_send(bool motor_stalled) {
    int32_t l, r;
    encoders_total(&l, &r);
    int32_t dl = l - last[0];
    int32_t dr = r - last[1];
    last[0] = l;
    last[1] = r;

    uint16_t dl_u = (uint16_t)clamp_i16(dl);
    uint16_t dr_u = (uint16_t)clamp_i16(dr);

    uint8_t f[TEL_PACKET_SIZE];
    f[0] = TEL_SENTINEL;
    f[1] = (uint8_t)angle_i8(imu_pitch_deg());
    f[2] = (uint8_t)angle_i8(imu_roll_deg());
    f[3] = (uint8_t)(dl_u >> 8);
    f[4] = (uint8_t)(dl_u & 0xFFu);
    f[5] = (uint8_t)(dr_u >> 8);
    f[6] = (uint8_t)(dr_u & 0xFFu);
    f[7] = sonar_min_cm();
    f[8] = (battery_percent() & TEL_BATTERY_MASK) | (motor_stalled ? TEL_STALL_FLAG_BIT : 0);

    uint8_t sum = 0;
    for (int i = 1; i <= 8; i++) sum += f[i];
    f[9] = sum;
    uart_write_blocking(uart0, f, TEL_PACKET_SIZE);
}
