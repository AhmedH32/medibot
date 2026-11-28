# Subsystem C: Firebase, Mobile App Pairing & Dynamic Profile Contract

*Firebase & Companion Data Invariant: Zero raw camera frames, audio recordings, or personal visual media are ever written to Firestore or transmitted via FCM. For Stage-2 cloud fall arbitration privacy guarantees and documented DPIA residual risks, see Section 6.*

---

## 1. Out-of-Box QR Wi-Fi Provisioning & Multi-User Pairing
To connect the robot to home Wi-Fi without brittle Bluetooth pairing, the React Native app displays a Setup QR Code scanned by the robot's 1.0m mast camera (`cv2.QRCodeDetector`):

```json
{
  "type": "MEDIBOT_PROVISION_V1",
  "ssid": "Home_WiFi_5G",
  "psk": "secret_wifi_password",
  "robot_id": "medibot_alex_01",
  "pair_pin": "739204"
}
```

### Multi-User Family Access (`robots/{robot_id}`)
Additional family members pair with the robot by scanning the permanent sticker on the rear chassis (or entering `robot_id` + 6-digit `pair_pin`). All reads/writes require a matching SHA-256 `pair_pin_hash`.

---

## 2. Dynamic Elder Profile (`robots/{robot_id}/config/user_profile`)
Written and edited by family members in the mobile app; mirrored locally by the Pi 5 to `main_board/data/core_profile.json`. Any update triggers a background KV-cache re-warm on local `Gemma 4 E2B`.

```json
{
  "updated_epoch": 1763480000,
  "user_name": "Grandpa Hassan",
  "age": 78,
  "blood_type": "O+",
  "takes_blood_thinners": true,
  "known_conditions": ["Hypertension", "Mild Osteoarthritis (Left Knee)"],
  "allergies": ["Penicillin"],
  "first_aid_kit_location": "the top drawer of the hallway cabinet",
  "primary_family_contact": "Sara (Daughter)",
  "daily_digest_note": "Feeling well this week; Sara is visiting on Friday afternoon."
}
```

---

## 3. Robot Heartbeat Document (`robots/{robot_id}/status/robot_state`)
- **Write Frequency:** Updated by Pi 5 every 300 seconds (5 minutes) and upon state transitions.
- **Dead-Man Switch Rule:** The mobile client fires an offline alert if `current_time - last_ping_epoch > 360` seconds.

```json
{
  "last_ping_epoch": 1763480400,
  "battery_pct": 84,
  "motor_stalled": false,
  "current_mode": "SAFE_FOLLOWING",
  "user_visible": true,
  "sonar_min_cm": 140
}
```

---

## 4. Event Notifications & Logs (`robots/{robot_id}/events_log/` + FCM Push)
Dispatched for every conversation turn, medical triage query, medication verification, closed-door check, or emergency.

### Severity Tiers:
- `INFO`: Normal conversation summaries, routine status check, medication verified on time, or auto-rescind when user returns from bathroom.
- `ADVISORY`: Minor medical situations handled locally via First-Aid RAG (e.g., paper cut/bandaid, minor tea scald, mild dizziness), user unaccounted behind closed door, battery <= 20%.
- `CRITICAL`: Confirmed fall, acute red-flag symptom reported (chest pain, stroke signs, severe breathlessness, hypoglycemia), distressed cries behind closed door, medication missed timeout.

```json
{
  "event_id": "evt_20261118_161022",
  "timestamp_epoch": 1763481022,
  "severity": "ADVISORY",
  "category": "FIRST_AID_ASSIST",
  "title": "Minor Kitchen Cut Assisted",
  "summary": "Grandpa Hassan reported a small finger cut while slicing vegetables. Guided through cool-water rinse, 5-minute pressure, and applying a bandaid from the hallway cabinet.",
  "rescindable": false,
  "metadata": {
    "matched_protocol": "COND_MINOR_HOUSEHOLD_CUT",
    "battery_pct": 82
  }
}
```

---

## 5. Medication Alarm Schedules (`robots/{robot_id}/schedules/medications`)
Written by the family mobile application; polled and synced by the Pi 5 state engine into `main_board/data/med_schedules.json`.

```json
{
  "schedules": [
    {
      "schedule_id": "med_01",
      "medication_name": "Concor 5mg (Blood Pressure)",
      "dosage_instructions": "1 tablet with a full glass of water after breakfast",
      "scheduled_time_24h": "09:00",
      "enabled": true,
      "verification_timeout_sec": 180
    },
    {
      "schedule_id": "med_02",
      "medication_name": "Amlodipine 5mg",
      "dosage_instructions": "1 tablet in the evening",
      "scheduled_time_24h": "20:00",
      "enabled": true,
      "verification_timeout_sec": 180
    }
  ]
}
```

---

## 6. Stage-2 Cloud Vision Privacy Architecture & Documented Residual Risk (DPIA)
While Firebase/FCM receives strictly structured JSON telemetry and text summaries (zero images), Stage-2 cloud fall arbitration transmits event-triggered `<= 512px` frames to stateless Modal GPU workers (`Qwen3-VL-30B-A3B-Instruct-AWQ`) under a layered defense-in-depth privacy model:

1. **Default Pipeline (Stage-1 Detected Person):** Before leaving the Raspberry Pi 5, on-demand instance segmentation (`YOLO26n-seg`, COCO class 0, dilated mask) repaints all human pixels as an opaque solid slate-blue silhouette (with optional pose-skeleton overlay) while preserving surrounding furniture and floor planes in natural RGB—stripping facial identity, skin, and clothing PII while maximizing sofa-vs.-floor classification accuracy.
2. **P1 Occlusion Fail-Safe (`UNACCOUNTED` Panorama Scan):** When the elder vanishes behind furniture (`Stage-1` pose returns 0 detections) and fails an audio safety check, the Pi 5 executes an aggressive masking pass combining low-confidence instance segmentation (`conf=0.08`) with 4-orientation `YuNet` face detection (`0° / 90° / 180° / 270°`) to redact sideways or partially visible heads before transmission.
3. **Documented Residual Risk & Compensating Controls:** In the rare double-miss edge case where extreme physical occlusion prevents both low-confidence segmentation and 4-orientation face detection from flagging a partial head/limb (`residual_unmasked_risk=True`), a partially visible body region may remain unmasked during an active unaccounted-elder emergency. Compensating controls enforce:
   - **Emergency-Only Activation:** P1 scans execute exclusively after the elder disappears from view and fails vocal triage—never during continuous monitoring.
   - **Transport Security:** All payloads transmit exclusively over HTTPS / TLS 1.3.
   - **Stateless Zero-Retention Compute:** Cloud verification executes strictly inside volatile GPU memory on ephemeral Modal containers with zero persistent disk writes, zero image logging, and zero third-party training retention.