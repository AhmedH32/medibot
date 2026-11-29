# Subsystem B: Binary UART Protocol Specification

- **Bus:** 3.3V UART (RP2040 GP0/GP1 <-> Pi 5 GPIO 14/15)
- **Baudrate:** 115200 bps (8N1)
- **Host Laptop Emulation:** TCP Socket `127.0.0.1:5555` (`socket://localhost:5555`) or Wokwi `rfc2217://localhost:4000`

---

## 1. Downstream Command Packet (Pi 5 -> Pico)
- **Transmission Rate:** 50 Hz (every 20 ms)
- **Frame Size:** Exactly 5 Bytes
- **Watchdog Rule:** The Pico cuts all motor PWM to 0 and pulls STBY LOW if no valid frame arrives within 200 ms.

| Byte | Field | Type | Range / Units | Description |
| :--- | :--- | :--- | :--- | :--- |
| **0** | Start Sentinel | `uint8` | `0xAA` | Frame sync sentinel |
| **1** | $V_x$ | `int8` | -100 to +100 cm/s | Forward linear velocity demand |
| **2** | $W_z$ | `int8` | -128 to +127 deg/s | Rotational velocity demand (+ = CCW) |
| **3** | Control Flags | `uint8` | Bitmask | Bit 0 (`0x01`): Motor Enable (1=Active, 0=Standby)<br>Bit 1 (`0x02`): Emergency Fall State (1=Active Short-Brake Hard Lock)<br>Bit 2 (`0x04`): Audio Dialogue Active (1=Smooth Slew-Limited Stop to 0, 0) |
| **4** | Checksum | `uint8` | 0x00 to 0xFF | `(uint8_t)(Vx + Wz + Flags) & 0xFF` |

---

## 2. Upstream Telemetry Packet (Pico -> Pi 5)
- **Transmission Rate:** 10 Hz (every 100 ms)
- **Frame Size:** Exactly 10 Bytes (Big-Endian)

| Byte | Field | Type | Range / Units | Description |
| :--- | :--- | :--- | :--- | :--- |
| **0** | Start Sentinel | `uint8` | `0x55` | Frame sync sentinel |
| **1** | Pitch Angle | `int8` | -90 to +90 deg | Pitch from MPU-6050 IMU |
| **2** | Roll Angle | `int8` | -90 to +90 deg | Roll from MPU-6050 IMU |
| **3–4** | Delta Ticks Left | `int16` (BE) | -32768 to +32767 | Raw 4x left encoder ticks over the last 100 ms |
| **5–6** | Delta Ticks Right | `int16` (BE) | -32768 to +32767 | Raw 4x right encoder ticks over the last 100 ms |
| **7** | Sonar Distance | `uint8` | 0 to 255 cm | Minimum distance from left/right HC-SR04 sensors |
| **8** | Battery & Stall | `uint8` | Packed Byte | **Bits 0–6 (`0x7F`):** Battery 0–100% (9.6V to 12.6V)<br>**Bit 7 (`0x80`):** Motor Stall Flag (1=Stalled, 0=OK) |
| **9** | Checksum | `uint8` | 0x00 to 0xFF | `(sum(Bytes[1..8])) & 0xFF` |

---

## 3. C Definition Reference (For RP2040 Firmware)
```c
#define CMD_PACKET_SIZE       5
#define CMD_SENTINEL          0xAA
#define FLAG_MOTOR_ENABLE     0x01
#define FLAG_EMERGENCY_FALL   0x02
#define FLAG_DIALOGUE_ACTIVE  0x04

#define TEL_PACKET_SIZE       10
#define TEL_SENTINEL          0x55
#define TEL_BATTERY_MASK      0x7F
#define TEL_STALL_FLAG_BIT    0x80
```
