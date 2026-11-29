"""
Automated validation of Phase 1 Simulation Acceptance Gates.
Matches Section 2.3 of Alaa's technical specification.
"""

import time
import pytest
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.protocol import CommandPacket, TelemetryPacket, TelemetryStreamParser, FLAG_MOTOR_ENABLE, FLAG_DIALOGUE_ACTIVE
from core.uart_daemon import UARTDaemon
from hal.serial_link import SerialLink
from tests.mock_pico import MockPicoServer


@pytest.fixture(scope="module")
def mock_pico():
    server = MockPicoServer(host="127.0.0.1", port=5555)
    server.start()
    time.sleep(0.05)  # Allow socket bind
    yield server
    server.stop()


def test_50hz_command_and_telemetry_flow(mock_pico):
    """Gate 1: Verify sustained 50Hz command loop and 10Hz telemetry ingress."""
    parser = TelemetryStreamParser()
    cmd = CommandPacket(vx=15, wz=0, flags=FLAG_MOTOR_ENABLE)
    received_packets = []

    with SerialLink("socket://127.0.0.1:5555") as link:
        next_tick = time.perf_counter()
        for _ in range(52):
            link.write(cmd.pack())

            raw = link.read(64)
            if raw:
                received_packets.extend(parser.feed(raw))

            next_tick += 0.020
            sleep_time = next_tick - time.perf_counter()
            if sleep_time > 0:
                time.sleep(sleep_time)

        time.sleep(0.02)
        raw = link.read(64)
        if raw:
            received_packets.extend(parser.feed(raw))

    assert not mock_pico.watchdog_triggered, "Watchdog tripped during 50Hz transmission"
    assert len(received_packets) >= 9, f"Expected ~10 telemetry frames, got {len(received_packets)}"
    assert received_packets[-1].delta_ticks_left > 0, "Motors did not report positive tick displacement"


def test_watchdog_timeout_cutoff(mock_pico):
    """Gate 2: Stop sending commands and verify watchdog triggers within <= 205 ms."""
    cmd = CommandPacket(vx=20, wz=0, flags=FLAG_MOTOR_ENABLE)

    with SerialLink("socket://127.0.0.1:5555") as link:
        for _ in range(5):
            link.write(cmd.pack())
            time.sleep(0.02)

        assert not mock_pico.watchdog_triggered

        # Halt transmissions abruptly and sleep 210 ms
        time.sleep(0.210)
        assert mock_pico.watchdog_triggered, "Mock Pico failed to trigger watchdog cutoff after 210ms silence"


def test_checksum_corruption_rejection(mock_pico):
    """Gate 3: Inject single-byte corrupted frames and verify they are rejected."""
    valid_packet = CommandPacket(vx=40, wz=10, flags=FLAG_MOTOR_ENABLE).pack()
    corrupted_packet = valid_packet[:4] + bytes([(valid_packet[4] ^ 0xFF)])

    with SerialLink("socket://127.0.0.1:5555") as link:
        mock_pico.watchdog_triggered = True
        link.write(corrupted_packet)
        time.sleep(0.03)
        assert mock_pico.watchdog_triggered, "Corrupted packet was erroneously accepted by the server"


def test_uart_daemon_odometry_and_safety_reflexes(mock_pico):
    """Gate 4: Verify UARTDaemon background 50Hz worker, odometry, sonar stop, and stall reflex."""
    mock_pico.sim_sonar_cm = 150
    mock_pico.sim_is_stalled = False

    daemon = UARTDaemon(port_url="socket://127.0.0.1:5555", tx_hz=50, sonar_stop_cm=20)
    try:
        daemon.start()

        # 1. Command forward motion (25 cm/s) for 0.5 seconds
        daemon.set_command(vx=25, wz=0, flags=FLAG_MOTOR_ENABLE)
        time.sleep(0.55)

        pose = daemon.get_pose()
        assert pose.x_cm > 5.0, f"Expected forward odometry displacement, got {pose.x_cm:.2f} cm"
        assert not mock_pico.watchdog_triggered

        # 2. Inject a sudden wall obstacle at 15 cm (< 20 cm threshold)
        mock_pico.sim_sonar_cm = 15
        time.sleep(0.25)
        assert mock_pico.current_cmd.vx == 0, "Daemon failed to block forward Vx when sonar < 20cm"

        # 3. Clear obstacle, then inject a carpet motor stall (Byte 6 Bit 7)
        mock_pico.sim_sonar_cm = 150
        mock_pico.sim_is_stalled = True
        time.sleep(0.20)
        assert mock_pico.current_cmd.flags == 0, "Daemon failed to drop motor enable flag on stall alert"
    finally:
        mock_pico.sim_is_stalled = False
        daemon.stop()

def test_int16_high_speed_ticks_and_dialogue_hold(mock_pico):
    """Gate 5: Verify 10-byte int16 raw ticks (>127/100ms) match C firmware wire layout & dialogue stops motion."""
    # Exact 10-byte wire frame emitted by pico_firmware/src/telemetry.c
    c_payload = bytes([0xF4, 0x08, 0x01, 0x5E, 0xFE, 0xDE, 15, 100 | 0x80])
    c_frame = bytes([0x55]) + c_payload + bytes([sum(c_payload) & 0xFF])
    parsed = TelemetryPacket.unpack(c_frame)
    assert parsed is not None
    assert parsed.pitch == -12 and parsed.roll == 8
    assert parsed.delta_ticks_left == 350 and parsed.delta_ticks_right == -290
    assert parsed.sonar_dist_cm == 15 and parsed.battery_pct == 100 and parsed.is_stalled is True

    mock_pico.sim_sonar_cm = 150
    mock_pico.sim_is_stalled = False
    daemon = UARTDaemon(port_url="socket://127.0.0.1:5555", tx_hz=50, sonar_stop_cm=20)
    try:
        daemon.start()
        daemon.set_command(vx=50, wz=0, flags=FLAG_MOTOR_ENABLE)
        time.sleep(0.30)
        tel_fast = daemon.get_telemetry()
        assert tel_fast is not None and tel_fast.delta_ticks_left > 250, f"int16 ticks saturated: {tel_fast}"

        daemon.set_command(vx=50, wz=20, flags=FLAG_MOTOR_ENABLE | FLAG_DIALOGUE_ACTIVE)
        time.sleep(0.25)
        tel_dlg = daemon.get_telemetry()
        assert tel_dlg is not None and tel_dlg.delta_ticks_left == 0 and tel_dlg.delta_ticks_right == 0
    finally:
        daemon.stop()
