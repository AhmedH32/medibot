#include <string.h>
#include "pico/stdlib.h"
#include "hardware/uart.h"
#include "uart_fsm.h"
#include "robot_config.h"

#define PI_UART uart0

static uint8_t  rx_buf[CMD_PACKET_SIZE];
static uint8_t  rx_len = 0;
static cmd_t    cmd;
static uint32_t errors = 0;
volatile uint64_t last_valid_packet_us = 0;

void uart_fsm_init(void) {
    rx_len = 0;
    errors = 0;
    memset(&cmd, 0, sizeof(cmd));
    uart_init(PI_UART, UART_BAUD);
    gpio_set_function(PIN_UART_TX, GPIO_FUNC_UART);
    gpio_set_function(PIN_UART_RX, GPIO_FUNC_UART);
    uart_set_format(PI_UART, 8, 1, UART_PARITY_NONE);
    uart_set_fifo_enabled(PI_UART, true);
}

static void resync_buffer(void) {
    // Shift past the rejected sentinel and keep any subsequent 0xAA already buffered
    for (uint8_t i = 1; i < rx_len; i++) {
        if (rx_buf[i] == CMD_SENTINEL) {
            uint8_t rem = (uint8_t)(rx_len - i);
            memmove(rx_buf, rx_buf + i, rem);
            rx_len = rem;
            return;
        }
    }
    rx_len = 0;
}

void uart_fsm_poll(void) {
    while (uart_is_readable(PI_UART)) {
        uint8_t b = uart_getc(PI_UART);
        if (rx_len == 0 && b != CMD_SENTINEL) {
            continue;
        }
        rx_buf[rx_len++] = b;

        if (rx_len == CMD_PACKET_SIZE) {
            uint8_t expected_cs = (uint8_t)(rx_buf[1] + rx_buf[2] + rx_buf[3]);
            if (rx_buf[4] == expected_cs) {
                cmd.vx_cms = (int8_t)rx_buf[1];
                cmd.wz_dps = (int8_t)rx_buf[2];
                cmd.flags  = rx_buf[3];
                last_valid_packet_us = time_us_64();
                rx_len = 0;
            } else {
                errors++;
                resync_buffer();
            }
        }
    }
}

void uart_fsm_get_cmd(cmd_t *out) { *out = cmd; }
uint32_t uart_fsm_error_count(void) { return errors; }
