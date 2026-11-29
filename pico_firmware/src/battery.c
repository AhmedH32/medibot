#include "pico/stdlib.h"
#include "hardware/adc.h"
#include "battery.h"
#include "robot_config.h"

#define BATT_RING_LEN 16

static uint16_t ring[BATT_RING_LEN];
static uint32_t ring_sum = 0;
static uint8_t  ring_idx = 0;
static uint8_t  pct = 0;

static void recompute_pct(uint16_t code) {
    if (code <= BATT_CODE_EMPTY)      pct = 0;
    else if (code >= BATT_CODE_FULL)  pct = 100;
    else pct = (uint8_t)(((uint32_t)(code - BATT_CODE_EMPTY) * 100u + (BATT_CODE_FULL - BATT_CODE_EMPTY) / 2)
                         / (BATT_CODE_FULL - BATT_CODE_EMPTY));
}

uint16_t battery_read_filtered(void) {
    return (uint16_t)(ring_sum >> 4);
}

void battery_update(void) {
    uint16_t s = adc_read();
    ring_sum -= ring[ring_idx];
    ring[ring_idx] = s;
    ring_sum += s;
    ring_idx = (uint8_t)((ring_idx + 1u) & (BATT_RING_LEN - 1u));
    recompute_pct(battery_read_filtered());
}

void battery_init(void) {
    adc_init();
    adc_gpio_init(PIN_BATT_ADC);
    adc_select_input(0);
    ring_sum = 0;
    ring_idx = 0;
    for (int i = 0; i < BATT_RING_LEN; i++) {
        ring[i] = adc_read();
        ring_sum += ring[i];
    }
    recompute_pct(battery_read_filtered());
}

uint8_t battery_percent(void) { return pct; }
