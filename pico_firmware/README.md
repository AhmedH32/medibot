# MediBot RP2040 Motor & Sensor Firmware

Implements `docs/contracts/uart_protocol_contract.md` (5-byte 50 Hz `0xAA` command ingress, 10-byte 10 Hz `0x55` telemetry egress with `int16` raw encoder ticks, 200 ms comm watchdog, smooth slew-limited stop on `FLAG_DIALOGUE_ACTIVE`, active short-brake on `FLAG_EMERGENCY_FALL`, non-blocking rolling ADC battery filter, and dual-trigger alternating HC-SR04 sonar).

## Build (Pico SDK)
1. Copy `pico_sdk_import.cmake` from `<pico-sdk>/external/` into `pico_firmware/`.
2. Build:
```bash
cmake -B build -S . -DPICO_SDK_PATH=/path/to/pico-sdk
cmake --build build -j
```
3. Flash `build/medibot_pico.uf2` to the RP2040 or run Wokwi (`wokwi.toml` exposes UART0 on `rfc2217://localhost:4000`).
