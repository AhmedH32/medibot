# MediBot — Hybrid Edge-to-Cloud AI Backend & Assistive Robotics Stack

MediBot is a privacy-preserving assistive AI backend designed to run real-time pose tracking, local clinical RAG, and streaming voice inference inside an **8 GB Raspberry Pi 5** envelope, escalating strictly event-triggered, privacy-masked frames to a **serverless GPU-snapshotted vLLM service on Modal (NVIDIA L40S)** with fail-closed offline fallback.

> **Verification Status:** All LLM/VLM serving pipelines, serverless GPU benchmarks, clinical RAG evaluations, Firebase/FCM services, and 50 Hz virtual-controller hardware-in-the-loop (HIL) tests are implemented and verified (**27/27** offline `pytest` suite passing on Windows 11 + live Modal L40S E2E). Physical Raspberry Pi 5 and RP2040 bench bring-up is the active next phase while the modular 3D-printed chassis completes fabrication.

---

## Key Engineering Outcomes

| Subsystem | Verified Metric | Engineering Approach |
| :--- | :--- | :--- |
| **Serverless VLM Fall Verification** | **100.0% recall (48/48)**, **98.2% specificity (56/57)** | `Qwen3.6-35B-A3B-FP8` validated across 3 seeds on 35-image stratified Le2i + URFD benchmark; fail-closed gate suppresses alerts only on explicit `SAFE` at `conf >= 0.85`. |
| **vLLM Cold-Start & Throughput** | **2.94 s** snapshot restore (~44 s cold), **~139–180 tok/s**, **6.52 s** median warm E2E | Single-container Modal L40S worker (`vLLM 0.34.0`), native MTP (`K=2`) speculative decoding, GPU memory snapshots + vLLM Sleep Mode, clamped CUDA graphs, and post-`</think>` XGrammar JSON (~130 ms / 26–32 tok). |
| **Edge Clinical Triage & RAG** | **-52.0% clinical error cost** (`356 → 171`), **100% schema adherence**, **+0 MB extra RAM** | Replaced a +241 MB NLI cross-encoder with a pure-NumPy Stage-1 gate (`0.9919` CV AUC, `0.9712` OOD AUC) + ChromaDB parent-document RAG + single-pass GBNF-constrained Gemma 4 E2B. |
| **Streaming Voice & Preemption** | **~5–8 tok** triage interception, **0** duplicate embeddings, **ms-level** emergency abort | Slot-0 KV-cache prefix pinning in `llama-server`, order-aware clause splitting into an async Piper TTS queue, and direct HTTP socket teardown on fall preemption. |
| **Reliability & Testing** | **27/27** offline integration/HIL tests, **4/4** live Modal E2E | Virtual RP2040 TCP simulator (`50 Hz` binary UART + `200 ms` watchdog), recursive zero-media Firebase guard, atomic `fsync` + `os.replace()` persistence. |

---

## System Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                       Edge Host Runtime (main_board/)                        │
│                                                                              │
│  [30 FPS Camera Ring Buffer] ─► YOLO26n-pose ─► Fall Detector & Follower     │
│         │                                                                    │
│         │ (On Candidate Floor Posture: Async GET /health pre-warms GPU)      │
│         ▼                                                                    │
│  Privacy Masker (YOLO26n-seg Grayscale Contour + 4-Orientation YuNet Head)   │
│         │                                                                    │
│         ├─► HTTPS (<=512px JPEG) ─► Modal L40S ASGI Worker (vLLM 0.34)       │
│         │                           Qwen3.6-35B-A3B-FP8 (MTP K=2)            │
│         │                           <think> CoT ─► XGrammar 5-Class JSON     │
│         │                                                                    │
│         └─► Offline Failover (preempts voice) ─► Local Gemma 4 E2B (384px)   │
│                                                                              │
│  [Half-Duplex Mic VAD] ─► faster-whisper (tiny.en) ─► Hallucination Filter   │
│         │                                                                    │
│         ▼                                                                    │
│  Stage-1 Pure-NumPy Medical Gate (Clause-Max, shared ONNXMiniLM_L6_V2)       │
│         ├─► Routine Chat Fast Bypass (<2 ms) ──────────────────┐             │
│         └─► Medical ─► ChromaDB Parent-Doc RAG (Top-3) ────────┤             │
│                        (Late Fusion w/ Tier-1 Risk Modifiers)  ▼             │
│  Single-Pass Gemma 4 E2B (Pinned Slot-0 KV Prefix + GBNF [TAG] Stream)       │
│         ├─► Early [TAG] Interception (~5–8 tok) + Severity Floor Lock        │
│         └─► Clause Splitter ─► Async Producer-Consumer Piper TTS Queue       │
│                                                                              │
│  Master FSM Arbiter ◄──► 50 Hz Binary UART Daemon ◄──► RP2040 (pico_firmware)│
│         └─► Non-Blocking Firestore/FCM Bridge (Zero-Media Privacy Invariant) │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## Benchmarks & Engineering Tradeoffs

### 1. Serverless VLM Selection & Privacy-Masking Ablations (`main_board/cloud/`)

To prevent raw human video from leaving the home while still distinguishing real falls from horizontal sofa/bed resting, we benchmarked **5 FP8 VLM architectures** (`Qwen3-VL-30B-A3B-Thinking`, `Gemma-4-31B-IT`, `Qwen3.8-27B`, `Gemma-4-26B-A4B-IT`, `Qwen3.6-35B-A3B`) across **3 privacy-masking modes** (`face_only`, `shading_full`, `mosaic_full`) on a **35-image stratified benchmark** built from Le2i falls/ADLs, URFD bed/sofa hard negatives, and indoor test fixtures.

* **Masking Tradeoff:** Solid silhouettes and coarse mosaics degraded spatial reasoning on sofa-sleeping hard negatives (triggering out-of-distribution hallucinations). Switching to **`shading_full`**—normalized desaturated grayscale blur inside the `YOLO26n-seg` person mask paired with a 4-orientation (`0°/90°/180°/270°`) `YuNet` opaque head oval—stripped biometric/clothing PII while preserving 3D shading and furniture-contact cues.
* **Serving Optimization (`deploy_modal.py`, `schemas.py`):**
  * **Minimal-Entropy Constrained Decoding:** Unconstrained Chain-of-Thought executes natively inside `<think>...</think>`, while XGrammar constrains strictly the 2-field Pydantic v2 `FallSceneVerdict` JSON (`~26–32` tokens, `~130 ms` post-`</think>` decode) across 5 mutually exclusive physical-support classes.
  * **Latency & Cold-Start Engineering:** Deployed `Qwen/Qwen3.6-35B-A3B-FP8` on a Modal `L40S` with native MTP (`K=2`) speculative decoding (`~139–180 tok/s` vs. `138.8 tok/s` baseline), clamped CUDA graph capture (`<=16`), and GPU Memory Snapshots paired with vLLM Sleep Mode (`2.94 s` warm snapshot restore vs. `~44 s` uncached cold start).
  * **Speculative Pre-Warming & Fail-Closed Client (`modal_verifier.py`):** Uses a persistent `requests.Session()` for TLS/Keep-Alive reuse, dispatches a non-blocking `GET /health` wake-up during Stage-1 fall dwell to hide restore latency, and fails over to local `gemma-4-E2B-it-qat-Q4` (or fail-closed `FALL_CONFIRMED`) on network outage.

| Validation Metric | Measured Result | Conditions |
| :--- | :--- | :--- |
| Fall Recall (3 Seeds: `42, 123, 777`) | **100.0% (48/48)** | `Qwen3.6-35B-A3B-FP8` + `shading_full` |
| Safe-Posture Specificity (3 Seeds) | **98.2% (56/57)** | Fail-closed threshold `conf >= 0.85` |
| Median Warm E2E Latency | **6.52 s** | Includes `493.6 ms` measured client↔Modal RTT |
| Decode Throughput | **~139–180 tok/s** | 1× L40S, FP8, native MTP (`K=2`) |
| GPU Snapshot Restore | **2.94 s** | Modal GPU snapshot + vLLM Sleep Mode Level 1 |
| Live Deployed E2E Suite | **4/4 (100%)** | `tests/test_live_modal_e2e.py` |

---

### 2. Clinical Triage & Hybrid RAG Bake-Off (`main_board/ai/`, `main_board/scripts/`)

Running a standalone clinical router model on an 8 GB edge device alongside pose estimation, ASR, TTS, and a 2B LLM breaks the RAM budget. We built a **150-document geriatric knowledge base** (`145` clinical protocols: `30` `CRITICAL`, `115` `ADVISORY`, plus `5` `INFO` files; `1,655` training utterances including `725` 1-to-1 hard negatives) and evaluated four triage architectures on a **sealed 120-sentence out-of-distribution holdout** (`40` `INFO`, `40` `ADVISORY`, `40` `CRITICAL`) using an asymmetric clinical cost matrix (`CRITICAL → INFO = 100`, `CRITICAL → ADVISORY = 25`, `INFO → CRITICAL = 10`).

| Triage Architecture | Extra RAM | OOD Accuracy | CRITICAL Recall | ADVISORY Exact | Format Adherence | Total Clinical Cost ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense Retrieval + Linear Gate | 0.0 MB | 83.3% | 80.0% | 82.5% | — | 356.0 |
| INT8 NLI Cross-Encoder | +241.2 MB | 83.3% | 75.0% | 95.0% | — | 299.0 |
| Unconstrained Local 2B LLM (Gemma 4 E2B) | 0.0 MB | 90.0% | 92.5% | 90.0% | 54.0% | 172.0 |
| **GBNF-Constrained Local 2B LLM (Locked)** | **0.0 MB** | **90.8%** | **90.0%** | **95.0%** | **100.0%** | **171.0 (-52.0%)** |

* **Zero-Dependency Stage-1 Binary Gate (`medical_rag.py`):** Compiled the winning linear + local-neighborhood classifier to a pure-NumPy `.npz` artifact (zero `scikit-learn` runtime dependency) sharing the already-resident `ONNXMiniLM_L6_V2` embedder (**0.9919 CV AUC** with `0/150` `CRITICAL → INFO` misses on known-condition new phrasings; **0.9768 CV AUC** on unseen condition groups; **0.9712** sealed OOD AUC).
* **Production Retrieval Hardening:**
  * **Clause-Max Gating:** Splits multi-clause speech on coordinating boundaries before scoring so casual preamble cannot dilute a medical complaint via mean-pooling, while fast-bypassing obvious everyday chat in `<2 ms`.
  * **Parent-Document Max-Pooling & Late Fusion:** Queries top-20 child symptom cues in ChromaDB, max-pools by parent protocol (preventing high-cohesion `ADVISORY` docs from crowding out `CRITICAL` siblings), and applies raw-anchored late fusion with Tier-1 patient risk modifiers (e.g., anticoagulants).
  * **Deterministic Severity Floor Lock:** Even when the LLM selects a candidate protocol, a post-parse guard prevents downgrading any selected `CRITICAL` protocol to `ADVISORY`.

*(Reproducible artifacts: `main_board/data/triage_router_report.json` and `main_board/data/arbiter_bakeoff_report.json`.)*

---

## Production Backend & Runtime Design

### Single-Pass Streaming Voice LLM & Memory (`main_board/ai/`)
* **Zero-KV-Busting Prefix Pinning (`llm_engine.py`):** Static companion instructions and the Tier-1 Elder Profile stay permanently pinned in `llama-server` Slot 0 (`cache_prompt: True`, `enable_thinking: False`). Dynamic timestamps, episodic memories, and Top-3 compact protocols inject strictly in the user turn so the system KV prefix stays hot across turns.
* **Early Triage Interception & Pipelined TTS (`llm_engine.py`, `voice_loop.py`):** A single GBNF-constrained pass emits `[TAG] <spoken reply>`, triggering clinical escalation callbacks within `~5–8` tokens before the first sentence finishes. An order-aware, decimal/abbreviation-safe `ClauseStreamSplitter` feeds an async producer-consumer queue so Piper TTS plays Clause 1 while `llama-server` decodes Clause 2.
* **Crash-Safe Two-Tier Memory (`memory_manager.py`, `memory_compressor.py`):** Reuses Stage-1 query embeddings across clinical RAG and Tier-2 ChromaDB episodic lookup (zero double-embedding). Tier-1 JSON state (`core_profile.json`, `med_schedules.json`) uses temp-file + `fsync` + atomic `os.replace()` writes. Idle writes run deterministic Whisper-hallucination filtering, `cosine >= 0.90` deduplication, and a bounded 500-record FIFO cap, with opt-in docked `id_slot: 1` extractive compaction guarded by a deterministic numeric/clinical hallucination check (`verify_summary_grounded`).
* **Hard Safety Preemption & Closed-Door Triage (`voice_loop.py`, `llm_voice_pipeline.py`):** On an active fall lock, `abort_active_stream()` immediately closes the underlying `llama-server` HTTP socket and stops TTS playback. Closed-door bathroom/bedroom checks use 1-token GBNF classification (`OK | DISTRESS | UNCLEAR`) with `-18 dBFS` acoustic distress fallback.

### Event Bridge, Deterministic Control & HIL Testing (`main_board/core/`, `main_board/cloud/fcm_bridge.py`)
* **Zero-Media Firebase/FCM Bridge (`fcm_bridge.py`):** Enforces a recursive payload validator rejecting raw image bytes or `ndarray` objects before serialization. Dispatches severity-tiered alerts via FCM multicast (with automatic stale-token pruning), supports constant-time SHA-256 `pair_pin_hash` caregiver auth (`hmac.compare_digest`), and mirrors exact contract JSON locally for offline CI.
* **Deterministic Motion Daemon & Virtual HIL (`uart_daemon.py`, `tests/mock_pico.py`):** Runs a `50 Hz` TX / `10 Hz` RX binary UART bridge (`5-byte` command / `10-byte` telemetry frames with checksum validation, `20 cm` sonar stop, and stale-command dead-man guard) validated end-to-end against an in-process TCP socket `MockPicoServer`.

---

## Repository Structure & Ownership

| Directory | Owner | Scope |
| :--- | :--- | :--- |
| **`main_board/`** | Ahmed Hassan | AI/ML backend, Modal vLLM deployment & benchmarks, clinical RAG & triage router, streaming voice/memory engine, YOLO26n pose & privacy masker, Master FSM, 50 Hz UART daemon, Firebase/FCM bridge, and `pytest` HIL suite. |
| **`mobile_app/`** | Ahmed Hassan | React Native (Expo) caregiver app — QR Wi-Fi/PIN provisioning, Firestore elder profile & medication scheduling, heartbeat monitoring, and severity-tiered FCM alerts. |
| **`hardware/cad/`** | Ahmed Hassan | Parametric `manifold3d` CAD generator (`generate_medibot_chassis.py`) producing 9 watertight, 0%-support modular STLs (`<= 200 × 200 mm`) + orthographic clearance diagram. |
| **`docs/contracts/`** | Ahmed Hassan | Cross-subsystem binary UART and Firebase/FCM payload contracts. |
| **`pico_firmware/`** | Alaa | RP2040 C/C++ real-time motor firmware — non-blocking UART FSM, 150 ms PWM slew-rate limiter, PIO quadrature encoders, 200 ms hardware watchdog, MPU-6050 IMU, and HC-SR04 obstacle stop. |

---

## Running Locally & Reproducing Verification

### 1. Offline Unit & HIL Test Suite (`27/27` Passing)
Tests the Master FSM, 50 Hz virtual RP2040 UART/watchdog/checksum reflexes, vision geometry & `shading_full` privacy masking, clinical RAG/triage, write-ahead memory hygiene, and async TTS preemption with zero cloud credentials required:

```bash
cd main_board
pip install -r requirements.txt
pytest -v --ignore=tests/test_live_modal_e2e.py
```

### 2. Headless Runtime Smoke Test (In-Process Virtual Pico + Offline Firebase Mirror)
```bash
python main_board/main.py --mock-pico --no-camera --no-audio --offline-firebase --smoke-seconds 10
```

### 3. Deploy & Verify Serverless Modal L40S Worker
```bash
modal deploy main_board/cloud/deploy_modal.py
cd main_board && pytest -v tests/test_live_modal_e2e.py
```

### 4. Regenerate Parametric Chassis STLs
```bash
pip install manifold3d
python hardware/cad/generate_medibot_chassis.py
```

---

## Active Hardware Integration Roadmap
1. **Physical Chassis & Pi 5 Bench Profiling:** Assemble the 9-part PLA+ chassis, calibrate physical wheel track, encoder ticks/rev, and motor RPM limits across `pico_firmware/` and `main_board/`, and profile live on-device Raspberry Pi 5 latency.
2. **Autonomous ArUco Charging Dock:** Add a passive self-centering V-funnel dock, Schottky-protected front contact pads, and a 3-stage `DOCK_SEARCH → DOCK_ALIGN → DOCK_CREEP` visual-servoing loop built on `PortalTagDetector` (`DICT_4X4_50`).