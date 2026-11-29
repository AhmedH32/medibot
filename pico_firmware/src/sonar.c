#include "pico/stdlib.h"
#include "sonar.h"
#include "robot_config.h"

static const uint8_t TRIG[2] = {PIN_SONAR_L_TRIG, PIN_SONAR_R_TRIG};
static const uint8_t ECHO[2] = {PIN_SONAR_L_ECHO, PIN_SONAR_R_ECHO};
static volatile uint8_t  dist[2] = {255, 255};
static volatile bool     got[2];
static volatile bool     waiting_for_fall[2];
static volatile uint32_t t_rise[2];
static volatile int      active = 0;

static void echo_cb(uint gpio, uint32_t events) {
    int i = (gpio == ECHO[0]) ? 0 : 1;
    if (i != active) return;
    if (events & GPIO_IRQ_EDGE_RISE) {
        t_rise[i] = time_us_32();
        waiting_for_fall[i] = true;
    } else if ((events & GPIO_IRQ_EDGE_FALL) && waiting_for_fall[i]) {
        waiting_for_fall[i] = false;
        uint32_t cm = (time_us_32() - t_rise[i]) / 58u;
        dist[i] = cm > 255u ? 255u : (uint8_t)cm;
        got[i] = true;
    }
}

void sonar_init(void) {
    for (int i = 0; i < 2; i++) {
        dist[i] = 255;
        got[i] = false;
        waiting_for_fall[i] = false;
        gpio_init(TRIG[i]); gpio_set_dir(TRIG[i], GPIO_OUT); gpio_put(TRIG[i], 0);
        gpio_init(ECHO[i]); gpio_set_dir(ECHO[i], GPIO_IN);
    }
    gpio_set_irq_enabled_with_callback(ECHO[0], GPIO_IRQ_EDGE_RISE | GPIO_IRQ_EDGE_FALL, true, &echo_cb);
    gpio_set_irq_enabled(ECHO[1], GPIO_IRQ_EDGE_RISE | GPIO_IRQ_EDGE_FALL, true);
}

void sonar_tick(void) {
    if (!got[active]) dist[active] = 255;
    waiting_for_fall[active] = false;
    active ^= 1;
    got[active] = false;
    waiting_for_fall[active] = false;
    gpio_put(TRIG[active], 1);
    busy_wait_us_32(10);
    gpio_put(TRIG[active], 0);
}

uint8_t sonar_min_cm(void) { return dist[0] < dist[1] ? dist[0] : dist[1]; }
