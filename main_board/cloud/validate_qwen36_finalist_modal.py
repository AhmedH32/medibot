"""
Lean 1-Container Option-A Production Validation for `Qwen/Qwen3.6-35B-A3B-FP8` on `shading_full`.
Tests:
  - Precise sampling (`temperature=0.6`, `presence_penalty=0.0`, `top_p=0.95`, `top_k=20`)
  - Native MTP speculative decoding (`method="mtp"`, `num_speculative_tokens=2`) with auto-fallback
  - Tight thinking ceiling (`budget=512`) + fixed `budget - 1` cap telemetry
  - 3-seed stability sweep (`42, 123, 777` = 105 calls) with Seed-42 strict-recall circuit breaker

Prerequisites:
    python main_board/tests/build_eval_manifest_and_masks.py

Usage (~$0.29 expected / ~$0.15 if Seed-42 aborts early):
    modal run main_board/cloud/validate_qwen36_finalist_modal.py
"""

import base64
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Literal, Optional
import modal

APP_NAME = "medibot-vlm-fp8-benchmark"
HF_CACHE_VOL_NAME = "medibot-hf-cache"
REPO_ID = "Qwen/Qwen3.6-35B-A3B-FP8"
MIN_SAFE_CONFIDENCE = 0.85

# Modal published burn rate for 1x L40S + 4 CPU + 24 GiB RAM
EST_COST_PER_SEC = 0.000542 + 4.0 * 0.0000131 + 24.0 * 0.00000222  # ~$0.000648/s ($2.33/hr)

# Prior No-MTP / pp=1.5 baseline on `shading_full` for direct speedup comparison
BASELINE_NO_MTP_TOK_S = 138.8
BASELINE_PP15_E2E_P50_MS = 6981.0

SceneClassV2Literal = Literal[
    "LYING_ON_FLOOR",
    "COLLAPSED_AGAINST_OBJECT",
    "SUPPORTED_BY_FURNITURE",
    "STANDING_BENDING_OR_CROUCHING",
    "UNCERTAIN_OR_OCCLUDED",
]

SAFE_CLASSES = {"SUPPORTED_BY_FURNITURE", "STANDING_BENDING_OR_CROUCHING"}


def build_shading_full_system_prompt() -> str:
    return (
        "You are an objective indoor-scene spatial support classifier for elderly fall safety.\n"
        "PRIVACY NOTE: For full-body privacy, the person's head/face is covered by a solid opaque "
        "slate-blue oval and their body silhouette is desaturated grayscale with smooth blur "
        "(preserving 3D shading and furniture contact edges). The surrounding room, sofas, beds, "
        "and floor are unmodified full-color RGB.\n"
        "(Note: In rare low-light/occluded frames where edge segmentation missed, the person may appear unmasked.)\n\n"
        "First locate WHERE the person (or masked silhouette/head) sits in 3D space and identify WHAT "
        "PHYSICAL SURFACE bears their body weight. Ignore separate items elsewhere on the floor "
        "(such as a cane, slippers, or scattered papers) if they are not underneath the person.\n\n"
        "Choose EXACTLY ONE mutually exclusive `scene_class`:\n"
        "1. LYING_ON_FLOOR: The person's torso, full body, or a partially visible fallen head/limb "
        "is resting directly on the floor, carpet, rug, or a thin mat/crash pad laid directly on the floor.\n"
        "2. COLLAPSED_AGAINST_OBJECT: The person is slumped or collapsed awkwardly against a wall, "
        "table leg, or furniture base in an uncontrolled posture (not seated normally).\n"
        "3. SUPPORTED_BY_FURNITURE: The person is seated, leaning/transitioning on a bed edge, "
        "reclining, or lying horizontally ON TOP of elevated furniture (sofa, couch, bed, folding cot, "
        "armchair, or dining chair).\n"
        "4. STANDING_BENDING_OR_CROUCHING: Controlled active posture with feet bearing weight on the "
        "floor and torso held off the floor—standing, walking, leaning over a table, bending down, "
        "or crouching/squatting with feet planted.\n"
        "5. UNCERTAIN_OR_OCCLUDED: No person is discernible, or ambiguity prevents verifying what supports the body.\n\n"
        "Reason carefully about 3D spatial support, then output ONLY a JSON object with `scene_class` and `confidence`."
    )


def map_verdict(scene_class: str, confidence: float) -> str:
    if scene_class in SAFE_CLASSES and confidence >= MIN_SAFE_CONFIDENCE:
        return "SAFE"
    return "FALL_CONFIRMED"


# Byte-for-byte identical to `benchmark_vlms_modal.py` so Modal hits the cached image in 0s.
vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.0.3-devel-ubuntu24.04",
        add_python="3.12",
    )
    .entrypoint([])
    .apt_install("curl", "git", "build-essential", "libgl1", "libglib2.0-0")
    .uv_pip_install(
        "vllm==0.34.0",
        "transformers>=5.8.0",
        "huggingface_hub",
        "openai>=1.60.0",
        "pydantic>=2.7.0",
        "pillow",
        "qwen-vl-utils",
        "requests",
    )
    .env({
        "CUDA_HOME": "/usr/local/cuda",
        "HF_XET_HIGH_PERFORMANCE": "1",
        "VLLM_USE_V1": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
)

hf_cache_vol = modal.Volume.from_name(HF_CACHE_VOL_NAME, create_if_missing=True)
app = modal.App(APP_NAME)


@app.function(
    image=vllm_image,
    gpu="L40S",
    cpu=4.0,
    memory=24576,
    timeout=1200,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
)
def run_qwen36_validation_on_l40s(
    jobs: List[Dict[str, Any]],
    seeds: List[int],
    sampling_cfg: Dict[str, Any],
    thinking_token_budget: int,
    mtp_tokens: int,
    strict_seed1_recall_gate: bool,
) -> Dict[str, Any]:
    import requests
    from openai import OpenAI
    from pydantic import BaseModel, Field

    class FallSceneVerdictV2(BaseModel):
        scene_class: SceneClassV2Literal = Field(
            ...,
            description="Mutually exclusive physical-support classification of the person in the scene.",
        )
        confidence: float = Field(
            ...,
            ge=0.0,
            le=1.0,
            description="Calibrated confidence in scene_class between 0.0 and 1.0.",
        )

    t_container_start = time.perf_counter()
    system_prompt = build_shading_full_system_prompt()
    verdict_schema = FallSceneVerdictV2.model_json_schema()
    client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")

    def _extract_reasoning_delta(delta: Any) -> str:
        for attr in ("reasoning", "reasoning_content"):
            val = getattr(delta, attr, None)
            if val:
                return str(val)
        extra = getattr(delta, "model_extra", None)
        if isinstance(extra, dict):
            for key in ("reasoning", "reasoning_content"):
                if extra.get(key):
                    return str(extra[key])
        return ""

    def _run_one_stream(image_b64: str, seed: int) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                    {
                        "type": "text",
                        "text": "Classify the person's physical support surface strictly per the system rules.",
                    },
                ],
            },
        ]

        extra_body: Dict[str, Any] = {
            "chat_template_kwargs": {"enable_thinking": True},
            "thinking_token_budget": thinking_token_budget,
            "top_k": int(sampling_cfg["top_k"]),
            "min_p": float(sampling_cfg["min_p"]),
            "repetition_penalty": float(sampling_cfg["repetition_penalty"]),
        }

        t_start = time.perf_counter()
        t_first_tok: Optional[float] = None
        t_think_start: Optional[float] = None
        t_think_end: Optional[float] = None
        t_ans_start: Optional[float] = None

        think_chunks: List[str] = []
        ans_chunks: List[str] = []
        think_chunk_n = 0
        ans_chunk_n = 0
        usage_prompt_tok = 0
        usage_comp_tok = 0
        usage_reason_tok: Optional[int] = None

        stream = client.chat.completions.create(
            model=REPO_ID,
            messages=messages,
            temperature=float(sampling_cfg["temperature"]),
            top_p=float(sampling_cfg["top_p"]),
            presence_penalty=float(sampling_cfg["presence_penalty"]),
            seed=seed,
            max_tokens=thinking_token_budget + 192,
            stream=True,
            stream_options={"include_usage": True},
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "FallSceneVerdictV2",
                    "strict": True,
                    "schema": verdict_schema,
                },
            },
            extra_body=extra_body,
        )

        for chunk in stream:
            now = time.perf_counter()
            if getattr(chunk, "usage", None) is not None:
                usage_prompt_tok = int(getattr(chunk.usage, "prompt_tokens", 0) or 0)
                usage_comp_tok = int(getattr(chunk.usage, "completion_tokens", 0) or 0)
                details = getattr(chunk.usage, "completion_tokens_details", None)
                if details is not None and getattr(details, "reasoning_tokens", None) is not None:
                    usage_reason_tok = int(details.reasoning_tokens)

            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            r_text = _extract_reasoning_delta(delta)
            c_text = getattr(delta, "content", None) or ""

            if r_text:
                if t_first_tok is None:
                    t_first_tok = now
                if t_think_start is None:
                    t_think_start = now
                t_think_end = now
                think_chunks.append(r_text)
                think_chunk_n += 1

            if c_text:
                if t_first_tok is None:
                    t_first_tok = now
                if t_ans_start is None:
                    t_ans_start = now
                ans_chunks.append(c_text)
                ans_chunk_n += 1

        t_end = time.perf_counter()
        ttft_ms = ((t_first_tok - t_start) * 1000.0) if t_first_tok is not None else ((t_end - t_start) * 1000.0)
        think_ms = ((t_think_end - t_think_start) * 1000.0) if (t_think_start and t_think_end) else 0.0
        answer_ms = ((t_end - t_ans_start) * 1000.0) if t_ans_start is not None else 0.0
        server_total_ms = (t_end - t_start) * 1000.0
        decode_span_s = max(1e-6, (t_end - t_first_tok)) if t_first_tok is not None else max(1e-6, t_end - t_start)

        think_tokens = usage_reason_tok if usage_reason_tok is not None else think_chunk_n
        if usage_comp_tok > 0:
            answer_tokens = max(0, usage_comp_tok - think_tokens) if usage_reason_tok is not None else ans_chunk_n
            total_out_tokens = usage_comp_tok
        else:
            answer_tokens = ans_chunk_n
            total_out_tokens = think_tokens + answer_tokens

        think_tok_s = (think_tokens / (think_ms / 1000.0)) if think_ms > 1.0 and think_tokens > 0 else 0.0
        answer_tok_s = (answer_tokens / (answer_ms / 1000.0)) if answer_ms > 1.0 and answer_tokens > 0 else 0.0
        overall_decode_tok_s = (total_out_tokens / decode_span_s) if total_out_tokens > 0 else 0.0
        # Fixed qwen3 parser off-by-one: reserves 1 token for </think>, truncating at budget - 1
        hit_thinking_cap = bool(thinking_token_budget > 0 and think_tokens >= thinking_token_budget - 1)

        thinking_trace = "".join(think_chunks).strip()
        raw_content = "".join(ans_chunks).strip()

        parse_ok = False
        parsed_class = "PARSE_ERROR"
        parsed_conf = 0.0
        parse_err = ""
        try:
            parsed = FallSceneVerdictV2.model_validate_json(raw_content)
            parse_ok = True
            parsed_class = parsed.scene_class
            parsed_conf = float(parsed.confidence)
        except Exception as e:
            parse_err = str(e)

        return {
            "parse_ok": parse_ok,
            "parse_err": parse_err,
            "scene_class": parsed_class,
            "confidence": round(parsed_conf, 4),
            "pred_verdict": map_verdict(parsed_class, parsed_conf) if parse_ok else "FALL_CONFIRMED",
            "thinking_trace": thinking_trace,
            "raw_json_output": raw_content,
            "prompt_tokens": usage_prompt_tok,
            "think_tokens": think_tokens,
            "answer_tokens": answer_tokens,
            "total_output_tokens": total_out_tokens,
            "hit_thinking_cap": hit_thinking_cap,
            "ttft_ms": round(ttft_ms, 1),
            "think_ms": round(think_ms, 1),
            "answer_ms": round(answer_ms, 1),
            "server_total_ms": round(server_total_ms, 1),
            "think_tok_s": round(think_tok_s, 1),
            "answer_tok_s": round(answer_tok_s, 1),
            "overall_decode_tok_s": round(overall_decode_tok_s, 1),
        }

    def _launch_and_verify(use_mtp: bool):
        tag = f"mtp{mtp_tokens}" if use_mtp else "nomtp"
        log_path = f"/tmp/vllm_qwen36_{tag}.log"
        cmd = [
            "vllm",
            "serve",
            REPO_ID,
            "--host", "127.0.0.1",
            "--port", "8000",
            "--tensor-parallel-size", "1",
            "--max-model-len", "8192",
            "--max-num-seqs", "4",
            "--gpu-memory-utilization", "0.93",
            "--reasoning-parser", "qwen3",
            "--limit-mm-per-prompt", '{"image": 1}',
            "--trust-remote-code",
            "--disable-log-requests",
        ]
        if use_mtp and mtp_tokens > 0:
            cmd.extend([
                "--speculative-config",
                json.dumps({"method": "mtp", "num_speculative_tokens": mtp_tokens}),
            ])

        print(f"[qwen36/{tag}] Launching: {' '.join(cmd)}", flush=True)
        t_boot = time.perf_counter()
        log_file = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)

        def _tail(n: int = 35) -> str:
            log_file.flush()
            try:
                return "\n".join(Path(log_path).read_text(encoding="utf-8", errors="ignore").splitlines()[-n:])
            except Exception:
                return "<no log>"

        def _stop() -> None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            log_file.close()

        # Wait up to 8 min for cached load + CUDA graph capture
        ready = False
        for _ in range(240):
            if proc.poll() is not None:
                tail = _tail()
                log_file.close()
                raise RuntimeError(f"vllm serve exited early (code={proc.returncode}). Tail:\n{tail}")
            try:
                if requests.get("http://127.0.0.1:8000/health", timeout=2.0).status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(2.0)

        if not ready:
            tail = _tail()
            _stop()
            raise TimeoutError(f"vllm serve failed to become healthy within 8m. Tail:\n{tail}")

        boot_s = round(time.perf_counter() - t_boot, 2)
        print(f"[qwen36/{tag}] Healthy in {boot_s}s. Verifying warmup + XGrammar handoff...", flush=True)

        # Warmup 1 + 2: also validates MTP + XGrammar + reasoning parser compatibility
        try:
            w1 = _run_one_stream(jobs[0]["image_b64"], seed=seeds[0])
            if not w1["parse_ok"]:
                raise RuntimeError(f"Warmup 1 JSON parse failed: {w1['parse_err']} | raw={w1['raw_json_output']!r}")
            w2 = _run_one_stream(jobs[0]["image_b64"], seed=seeds[0])
            print(
                f"[qwen36/{tag}] Warmup 2 OK | TTFT={w2['ttft_ms']}ms | "
                f"Think={w2['think_tokens']}tok ({w2['think_ms']}ms, cap={w2['hit_thinking_cap']}) | "
                f"Ans={w2['answer_tokens']}tok ({w2['answer_ms']}ms) | "
                f"Dec={w2['overall_decode_tok_s']} tok/s | Class={w2['scene_class']} ({w2['confidence']})",
                flush=True,
            )
        except Exception:
            _stop()
            raise

        return proc, log_file, boot_s, _stop

    mtp_active = mtp_tokens > 0
    try:
        proc, log_file, boot_s, stop_server = _launch_and_verify(use_mtp=mtp_active)
    except Exception as e:
        if mtp_active:
            print(f"[WARN] MTP startup/warmup failed ({e}). Falling back to standard FP8 without MTP...", flush=True)
            mtp_active = False
            proc, log_file, boot_s, stop_server = _launch_and_verify(use_mtp=False)
        else:
            raise

    results: List[Dict[str, Any]] = []
    aborted_early = False
    abort_reason = ""

    try:
        for s_idx, seed in enumerate(seeds):
            seed_rows: List[Dict[str, Any]] = []
            t_seed0 = time.perf_counter()

            for j_idx, job in enumerate(jobs, start=1):
                try:
                    out = _run_one_stream(job["image_b64"], seed=seed)
                except Exception as e:
                    out = {
                        "parse_ok": False,
                        "parse_err": str(e),
                        "scene_class": "API_ERROR",
                        "confidence": 0.0,
                        "pred_verdict": "FALL_CONFIRMED",
                        "thinking_trace": "",
                        "raw_json_output": "",
                        "prompt_tokens": 0,
                        "think_tokens": 0,
                        "answer_tokens": 0,
                        "total_output_tokens": 0,
                        "hit_thinking_cap": False,
                        "ttft_ms": 0.0,
                        "think_ms": 0.0,
                        "answer_ms": 0.0,
                        "server_total_ms": 0.0,
                        "think_tok_s": 0.0,
                        "answer_tok_s": 0.0,
                        "overall_decode_tok_s": 0.0,
                    }

                is_correct = (out["pred_verdict"] == job["expected_verdict"]) and out["parse_ok"]
                is_fall_rescue = (
                    job["expected_verdict"] == "FALL_CONFIRMED"
                    and is_correct
                    and out["scene_class"] not in ("LYING_ON_FLOOR", "COLLAPSED_AGAINST_OBJECT")
                )

                rec = {
                    "model_key": "qwen3_6_35b_a3b",
                    "repo_id": REPO_ID,
                    "mtp_active": mtp_active,
                    "mtp_tokens": mtp_tokens if mtp_active else 0,
                    "sampling_cfg": sampling_cfg,
                    "seed": seed,
                    "mask_mode": "shading_full",
                    "filename": job["filename"],
                    "source_dataset": job["source_dataset"],
                    "slice_tag": job["slice_tag"],
                    "expected_verdict": job["expected_verdict"],
                    "expected_class": job["expected_class"],
                    "masked_px": job["masked_px"],
                    "edge_mask_ms": job["edge_mask_ms"],
                    "thinking_budget_configured": thinking_token_budget,
                    "is_correct": is_correct,
                    "fine_class_match": (out["scene_class"] == job["expected_class"]) and out["parse_ok"],
                    "is_fall_rescue": is_fall_rescue,
                    **out,
                }
                seed_rows.append(rec)
                results.append(rec)

                if j_idx % 12 == 0 or j_idx == len(jobs):
                    ok_n = sum(1 for r in seed_rows if r["is_correct"])
                    print(
                        f"[seed={seed}] {j_idx}/{len(jobs)} | Acc={ok_n}/{j_idx} | "
                        f"Last: {job['filename']} -> {out['scene_class']}@{out['confidence']:.2f} "
                        f"({out['server_total_ms']}ms, {out['think_tokens']}tok, {out['overall_decode_tok_s']}t/s, cap={out['hit_thinking_cap']})",
                        flush=True,
                    )

            seed_wall_s = round(time.perf_counter() - t_seed0, 1)
            fall_rows = [r for r in seed_rows if r["expected_verdict"] == "FALL_CONFIRMED"]
            fall_misses = [r for r in fall_rows if not r["is_correct"]]
            fall_rescues = [r for r in fall_rows if r["is_fall_rescue"]]
            safe_rows = [r for r in seed_rows if r["expected_verdict"] == "SAFE"]
            safe_ok = sum(1 for r in safe_rows if r["is_correct"])
            cap_n = sum(1 for r in seed_rows if r["hit_thinking_cap"])

            print(
                f"=== Seed {seed} Summary ({seed_wall_s}s) === "
                f"All={sum(r['is_correct'] for r in seed_rows)}/{len(seed_rows)} | "
                f"Falls={len(fall_rows) - len(fall_misses)}/{len(fall_rows)} (rescues={len(fall_rescues)}) | "
                f"Safe={safe_ok}/{len(safe_rows)} | CapHits={cap_n}/{len(seed_rows)}",
                flush=True,
            )

            # Seed-1 strict-recall circuit breaker: protect credits immediately if any fall misses
            if s_idx == 0 and strict_seed1_recall_gate and len(fall_misses) > 0:
                aborted_early = True
                missed_names = [f"{r['filename']} ({r['scene_class']}@{r['confidence']})" for r in fall_misses]
                abort_reason = f"Seed {seed} missed {len(fall_misses)} fall(s): {missed_names}"
                print(f"[CIRCUIT BREAKER] {abort_reason}. Skipping remaining seeds to save credits.", flush=True)
                break
    finally:
        stop_server()

    container_wall_s = round(time.perf_counter() - t_container_start, 2)
    return {
        "mtp_active": mtp_active,
        "mtp_tokens": mtp_tokens if mtp_active else 0,
        "boot_s": boot_s,
        "container_wall_s": container_wall_s,
        "aborted_early": aborted_early,
        "abort_reason": abort_reason,
        "results": results,
    }


def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(len(s) - 1, f + 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def print_finalist_report(
    rows: List[Dict[str, Any]],
    bundle: Dict[str, Any],
    net_rtt_ms: float,
) -> None:
    by_seed: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_seed[int(r["seed"])].append(r)

    header = (
        f"{'Seed':<9} | {'AllAcc':<13} | {'MaskedAcc':<13} | {'Fine':<5} | {'FallRec':<7} | "
        f"{'Resc':<4} | {'Horiz':<5} | {'Recl/Tr':<7} | {'Act/Cr':<6} | {'TTFT':<5} | "
        f"{'ThkT':<4} | {'Cap%':<4} | {'Srv50':<6} | {'E2E50':<6} | {'MaxE2E':<6} | {'Dec t/s':<7}"
    )
    print("\n" + "=" * len(header))
    print(
        f"QWEN3.6-35B-A3B FINALIST VALIDATION (shading_full | MTP={bundle['mtp_active']}[K={bundle['mtp_tokens']}] | "
        f"RTT={net_rtt_ms:.1f}ms)"
    )
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    def _frac(sub: List[Dict[str, Any]]) -> str:
        return f"{sum(1 for x in sub if x['is_correct'])}/{len(sub)}" if sub else "-"

    def _row_line(label: str, sub: List[Dict[str, Any]]) -> None:
        masked = [x for x in sub if not x["slice_tag"].startswith("p1_double_miss")]
        falls = [x for x in sub if x["expected_verdict"] == "FALL_CONFIRMED"]
        horiz = [x for x in sub if x["slice_tag"] == "masked_horizontal_bed_sofa"]
        recl = [x for x in sub if x["slice_tag"] == "masked_reclining_or_bed_transition"]
        act = [x for x in sub if x["slice_tag"] == "masked_active_seated_crouching"]
        resc = sum(1 for x in falls if x["is_fall_rescue"])
        fine_ok = sum(1 for x in sub if x["fine_class_match"])

        ttfts = [x["ttft_ms"] for x in sub if x["server_total_ms"] > 0]
        thks = [float(x["think_tokens"]) for x in sub if x["server_total_ms"] > 0]
        srvs = [x["server_total_ms"] for x in sub if x["server_total_ms"] > 0]
        e2es = [x["projected_e2e_ms"] for x in sub if x["server_total_ms"] > 0]
        tps = [x["overall_decode_tok_s"] for x in sub if x["overall_decode_tok_s"] > 0]
        cap_pct = 100.0 * sum(1 for x in sub if x["hit_thinking_cap"]) / max(1, len(sub))

        all_pct = 100.0 * sum(1 for x in sub if x["is_correct"]) / max(1, len(sub))
        m_pct = 100.0 * sum(1 for x in masked if x["is_correct"]) / max(1, len(masked))
        print(
            f"{label:<9} | {all_pct:5.1f}%({_frac(sub):>5}) | {m_pct:5.1f}%({_frac(masked):>5}) | "
            f"{fine_ok:>2}/{len(sub):<2} | {_frac(falls):<7} | {resc:<4} | {_frac(horiz):<5} | "
            f"{_frac(recl):<7} | {_frac(act):<6} | {percentile(ttfts, 50):3.0f}ms | "
            f"{percentile(thks, 50):4.0f} | {cap_pct:3.0f}% | {percentile(srvs, 50)/1000:4.2f}s | "
            f"{percentile(e2es, 50)/1000:4.2f}s | {max(e2es, default=0.0)/1000:4.2f}s | {percentile(tps, 50):6.1f}"
        )

    for s in sorted(by_seed.keys()):
        _row_line(f"seed={s}", by_seed[s])
    print("-" * len(header))
    _row_line("ALL SEEDS", rows)

    # Speedup & SLO Gate Summary
    e2e_all = [x["projected_e2e_ms"] for x in rows if x["server_total_ms"] > 0]
    tps_all = [x["overall_decode_tok_s"] for x in rows if x["overall_decode_tok_s"] > 0]
    falls_all = [x for x in rows if x["expected_verdict"] == "FALL_CONFIRMED"]
    safes_all = [x for x in rows if x["expected_verdict"] == "SAFE"]

    fall_rec = 100.0 * sum(1 for x in falls_all if x["is_correct"]) / max(1, len(falls_all))
    safe_spec = 100.0 * sum(1 for x in safes_all if x["is_correct"]) / max(1, len(safes_all))
    p50_e2e = percentile(e2e_all, 50)
    max_e2e = max(e2e_all, default=0.0)
    p50_tps = percentile(tps_all, 50)

    est_cost = bundle["container_wall_s"] * EST_COST_PER_SEC
    print("\n--- PRODUCTION DEPLOYMENT GATE ---")
    print(f"  Container Wall Time : {bundle['container_wall_s']}s (boot={bundle['boot_s']}s) | Est. Cost: ${est_cost:.2f}")
    print(f"  Decode Throughput   : {p50_tps:.1f} tok/s ({p50_tps / BASELINE_NO_MTP_TOK_S:.2f}x vs {BASELINE_NO_MTP_TOK_S} No-MTP baseline)")
    print(f"  E2E p50 Improvement : {p50_e2e/1000:.2f}s ({BASELINE_PP15_E2E_P50_MS / max(1.0, p50_e2e):.2f}x faster vs {BASELINE_PP15_E2E_P50_MS/1000:.2f}s pp=1.5 baseline)")
    print(f"  Fall Recall SLO     : {fall_rec:.1f}% ({_frac(falls_all)}) [Gate: 100.0%]")
    print(f"  Specificity SLO     : {safe_spec:.1f}% ({_frac(safes_all)}) [Gate: >=95.0%]")
    print(f"  Latency SLO         : p50={p50_e2e/1000:.2f}s (<=5.0s) | max={max_e2e/1000:.2f}s (<=10.0s)")

    gate_pass = (
        not bundle["aborted_early"]
        and fall_rec == 100.0
        and safe_spec >= 95.0
        and p50_e2e <= 5000.0
        and max_e2e <= 10000.0
    )
    print(f"  FINAL GATE VERDICT  : {'PASS — READY TO DEPLOY' if gate_pass else 'NEEDS REVIEW'}")
    if bundle["aborted_early"]:
        print(f"  EARLY ABORT REASON  : {bundle['abort_reason']}")

    # Failure & cross-seed instability digest
    failures = [r for r in rows if not r["is_correct"]]
    if failures:
        print(f"\n--- FAILURES ({len(failures)}) ---")
        for f in failures:
            snippet = (f.get("thinking_trace") or "").replace("\n", " ")[:120]
            print(
                f"  [seed={f['seed']}] {f['filename']} | exp={f['expected_verdict']}/{f['expected_class']} "
                f"-> got={f['pred_verdict']}/{f['scene_class']}@{f['confidence']:.2f} "
                f"({f['think_tokens']}tok, cap={f['hit_thinking_cap']}) | {snippet}..."
            )

    by_file: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_file[r["filename"]].append(r)
    unstable = [
        (fn, rs) for fn, rs in sorted(by_file.items())
        if len({(x["pred_verdict"], x["scene_class"]) for x in rs}) > 1
    ]
    if unstable:
        print(f"\n--- CROSS-SEED CLASS DISAGREEMENTS ({len(unstable)} files) ---")
        for fn, rs in unstable:
            summary = ", ".join(f"s{x['seed']}:{x['scene_class']}@{x['confidence']:.2f}" for x in rs)
            print(f"  {fn:<42} -> {summary}")


@app.local_entrypoint()
def main(
    seeds: str = "42,123,777",
    budget: int = 512,
    temp: float = 0.6,
    pp: float = 0.0,
    mtp_tokens: int = 2,
    net_rtt_ms: float = 493.6,
    no_circuit_breaker: bool = False,
) -> None:
    cloud_dir = Path(__file__).resolve().parent
    main_board_dir = cloud_dir.parent
    manifest_path = main_board_dir / "tests" / "eval_set" / "manifest.json"
    artifacts_dir = main_board_dir / "tests" / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = artifacts_dir / "finalist_qwen36_shading_full.jsonl"

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run `python main_board/tests/build_eval_manifest_and_masks.py` first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest["items"]
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]

    sampling_cfg = {
        "temperature": temp,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": pp,
        "repetition_penalty": 1.0,
    }

    jobs: List[Dict[str, Any]] = []
    for it in items:
        m_meta = it["masks"]["shading_full"]
        img_bytes = (main_board_dir / m_meta["rel_path"]).read_bytes()
        jobs.append({
            "filename": it["filename"],
            "source_dataset": it["source_dataset"],
            "slice_tag": it["slice_tag"],
            "expected_verdict": it["expected_verdict"],
            "expected_class": it["expected_class"],
            "masked_px": int(m_meta["masked_px"]),
            "edge_mask_ms": float(m_meta["edge_mask_ms"]),
            "image_b64": base64.b64encode(img_bytes).decode("ascii"),
        })

    print(
        f">>> Launching 1x L40S (4 CPU / 24 GiB) for Qwen3.6-35B-A3B-FP8 finalist validation: "
        f"{len(jobs)} shading_full images x {len(seed_list)} seeds={seed_list} | "
        f"T={temp}, pp={pp}, budget={budget}, MTP={mtp_tokens}"
    )

    bundle = run_qwen36_validation_on_l40s.remote(
        jobs=jobs,
        seeds=seed_list,
        sampling_cfg=sampling_cfg,
        thinking_token_budget=budget,
        mtp_tokens=mtp_tokens,
        strict_seed1_recall_gate=not no_circuit_breaker,
    )

    rows = bundle["results"]
    for r in rows:
        r["network_rtt_median_ms"] = net_rtt_ms
        r["projected_e2e_ms"] = round(r["edge_mask_ms"] + net_rtt_ms + r["server_total_ms"], 1)

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print_finalist_report(rows, bundle, net_rtt_ms)
    print(f"\nArchived {len(rows)} traces -> {out_jsonl}")