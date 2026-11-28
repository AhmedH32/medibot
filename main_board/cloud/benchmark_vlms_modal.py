"""
Single-L40S Ephemeral Multi-Model FP8 VLM Benchmark (Official Vendor Thinking Configs + 5-Class MECE).
Measures decoupled hardware latency (`TTFT`, `Think`, `Answer`, `tok/s`, `ThkTok`, `Cap%`),
live client-to-Modal network RTT calibration, stratified accuracy across all 6 eval slices,
and archives complete thinking traces to `main_board/tests/artifacts/benchmark_results.jsonl`.

Prerequisites:
    1. Run `python main_board/tests/build_eval_manifest_and_masks.py` locally first.

Usage:
    # Sanity re-check on 4 anchor images with vendor sampling + 1024 safety cap (~$0.03, cached weights):
    modal run main_board/cloud/benchmark_vlms_modal.py --models gemma4_26b_a4b --smoke

    # Full 5-model x 3-mask x 35-image benchmark (525 inferences, vendor configs):
    modal run main_board/cloud/benchmark_vlms_modal.py --models all

    # Resume safely if interrupted (only resumes full-run `benchmark_results.jsonl`):
    modal run main_board/cloud/benchmark_vlms_modal.py --models all --resume
"""

import base64
from collections import defaultdict
import json
from pathlib import Path
import statistics
import subprocess
import time
from typing import Any, Dict, List, Literal, Optional, Set, Tuple
import modal

APP_NAME = "medibot-vlm-fp8-benchmark"
HF_CACHE_VOL_NAME = "medibot-hf-cache"
MIN_SAFE_CONFIDENCE = 0.85

# Smoke-test anchor subset: 1 lateral fall, 1 sofa sleep, 1 folding cot sleep, 1 deep crouch
SMOKE_FILENAMES = {
    "floor_fall_lateral.jpg",
    "sofa_sleeping.jpg",
    "urfd__adl_10__t93_f0278.jpg",
    "urfd__adl_01__t84_f0125.jpg",
}

# Verified first-party FP8 checkpoints + official vendor-recommended Thinking sampling recipes
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "qwen3_vl_30b_a3b": {
        "repo_id": "Qwen/Qwen3-VL-30B-A3B-Thinking-FP8",
        "reasoning_parser": "qwen3",
        "enable_thinking_kwarg": False,  # Always-on thinking checkpoint
        "max_model_len": 8192,
        "gpu_mem_util": 0.90,
        "sampling": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        },
        "label": "Qwen3-VL-30B-A3B-Think (FP8)",
    },
    "gemma4_31b": {
        "repo_id": "RedHatAI/gemma-4-31B-it-FP8-dynamic",
        "reasoning_parser": "gemma4",
        "enable_thinking_kwarg": True,   # Gemma 4 requires explicit enable_thinking=True
        "max_model_len": 8192,
        "gpu_mem_util": 0.92,
        "sampling": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        },
        "label": "Gemma-4-31B-IT (FP8-dyn)",
    },
    "qwen3_8_27b": {
        "repo_id": "Qwen/Qwen3.8-27B-FP8",
        "reasoning_parser": "qwen3",
        "enable_thinking_kwarg": True,
        "max_model_len": 8192,
        "gpu_mem_util": 0.90,
        "sampling": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        },
        "label": "Qwen3.8-27B (FP8)",
    },
    "gemma4_26b_a4b": {
        "repo_id": "RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic",
        "reasoning_parser": "gemma4",
        "enable_thinking_kwarg": True,
        "max_model_len": 8192,
        "gpu_mem_util": 0.90,
        "sampling": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        },
        "label": "Gemma-4-26B-A4B-IT (FP8-dyn)",
    },
    "qwen3_6_35b_a3b": {
        "repo_id": "Qwen/Qwen3.6-35B-A3B-FP8",
        "reasoning_parser": "qwen3",
        "enable_thinking_kwarg": True,
        "max_model_len": 8192,
        "gpu_mem_util": 0.93,
        "sampling": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
        },
        "label": "Qwen3.6-35B-A3B (FP8)",
    },
}

# ---------------------------------------------------------------------------
# 1. 5-Class MECE Physical-Support Taxonomy & Mask-Matched Prompts
# ---------------------------------------------------------------------------

SceneClassV2Literal = Literal[
    "LYING_ON_FLOOR",
    "COLLAPSED_AGAINST_OBJECT",
    "SUPPORTED_BY_FURNITURE",
    "STANDING_BENDING_OR_CROUCHING",
    "UNCERTAIN_OR_OCCLUDED",
]

SAFE_CLASSES = {"SUPPORTED_BY_FURNITURE", "STANDING_BENDING_OR_CROUCHING"}

MASK_PRIVACY_NOTES: Dict[str, str] = {
    "face_only": (
        "PRIVACY NOTE: For biometric privacy, ONLY the person's head/face may be covered by a "
        "solid opaque slate-blue oval. Their body, clothing, and the entire room are unmodified RGB."
    ),
    "shading_full": (
        "PRIVACY NOTE: For full-body privacy, the person's head/face is covered by a solid opaque "
        "slate-blue oval and their body silhouette is desaturated grayscale with smooth blur "
        "(preserving 3D shading and furniture contact edges). The surrounding room, sofas, beds, "
        "and floor are unmodified full-color RGB."
    ),
    "mosaic_full": (
        "PRIVACY NOTE: For full-body privacy, ONLY the person's body/head pixels are heavily "
        "pixelated (coarse mosaic blur). The surrounding room, sofas, beds, and floor are sharp, "
        "unmodified full-color RGB."
    ),
}


def build_v2_system_prompt(mask_mode: str) -> str:
    privacy_note = MASK_PRIVACY_NOTES[mask_mode]
    return (
        "You are an objective indoor-scene spatial support classifier for elderly fall safety.\n"
        f"{privacy_note}\n"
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


# ---------------------------------------------------------------------------
# 2. Modal App & Container Image (Cached CUDA 13.0.3 Devel + vLLM 0.34.0)
# ---------------------------------------------------------------------------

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
    image=modal.Image.debian_slim(python_version="3.12"),
    cpu=1.0,
    timeout=60,
)
def ping_network_rtt(image_b64: str) -> int:
    """
    Lightweight payload-echo endpoint to calibrate live client-to-Modal upload + TLS RTT
    using a real 512px JPEG payload without consuming GPU time.
    """
    return len(image_b64)


@app.function(
    image=vllm_image,
    gpu="L40S",
    cpu=8.0,
    memory=32768,
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
)
def run_single_model_on_l40s(
    model_key: str,
    model_cfg: Dict[str, Any],
    jobs: List[Dict[str, Any]],
    thinking_token_budget: int,
    seed: Optional[int],
) -> Dict[str, Any]:
    """
    Boots a fresh `vllm serve` instance on 1x L40S (CUDA Graphs enabled), warms up kernels,
    streams all requested `(mask_mode, image)` jobs over 127.0.0.1:8000 using each model's
    official vendor-recommended sampling parameters, and returns decoupled GPU telemetry +
    complete thinking traces.
    """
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

    repo_id = model_cfg["repo_id"]
    reasoning_parser = model_cfg["reasoning_parser"]
    enable_thinking_kwarg = bool(model_cfg["enable_thinking_kwarg"])
    max_model_len = int(model_cfg["max_model_len"])
    gpu_mem_util = float(model_cfg["gpu_mem_util"])
    sampling_cfg: Dict[str, Any] = dict(model_cfg["sampling"])

    log_path = f"/tmp/vllm_{model_key}.log"
    cmd = [
        "vllm",
        "serve",
        repo_id,
        "--host", "127.0.0.1",
        "--port", "8000",
        "--tensor-parallel-size", "1",
        "--max-model-len", str(max_model_len),
        "--max-num-seqs", "4",
        "--gpu-memory-utilization", str(gpu_mem_util),
        "--reasoning-parser", reasoning_parser,
        "--limit-mm-per-prompt", '{"image": 1}',
        "--trust-remote-code",
        "--disable-log-requests",
    ]
    print(f"[{model_key}] Launching: {' '.join(cmd)}", flush=True)
    print(f"[{model_key}] Vendor sampling: {sampling_cfg} | seed={seed} | budget={thinking_token_budget}", flush=True)

    t_boot = time.perf_counter()
    log_file = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)

    def _tail_log(n_lines: int = 45) -> str:
        log_file.flush()
        try:
            lines = Path(log_path).read_text(encoding="utf-8", errors="ignore").splitlines()
            return "\n".join(lines[-n_lines:])
        except Exception:
            return "<no log>"

    # Wait up to 15 minutes for weight download + model load + CUDA Graph capture
    ready = False
    for _ in range(450):
        if proc.poll() is not None:
            log_file.close()
            raise RuntimeError(
                f"[{model_key}] vllm serve exited early (code={proc.returncode}). Tail:\n{_tail_log()}"
            )
        try:
            r = requests.get("http://127.0.0.1:8000/health", timeout=2.0)
            if r.status_code == 200:
                ready = True
                break
        except Exception:
            pass
        time.sleep(2.0)

    if not ready:
        proc.terminate()
        log_file.close()
        raise TimeoutError(f"[{model_key}] vllm serve failed to become healthy within 15m. Tail:\n{_tail_log()}")

    boot_s = round(time.perf_counter() - t_boot, 2)
    hf_cache_vol.commit()  # Persist newly downloaded weights immediately
    print(f"[{model_key}] vLLM healthy in {boot_s}s. Running 2 warmup calls...", flush=True)

    client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
    verdict_schema = FallSceneVerdictV2.model_json_schema()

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

    def _run_one_stream(
        image_b64: str,
        system_prompt: str,
        use_budget_param: bool,
    ) -> Dict[str, Any]:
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

        extra_body: Dict[str, Any] = {}
        if enable_thinking_kwarg:
            extra_body["chat_template_kwargs"] = {"enable_thinking": True}
        if use_budget_param and thinking_token_budget > 0:
            extra_body["thinking_token_budget"] = thinking_token_budget
        for vllm_key in ("top_k", "min_p", "repetition_penalty"):
            if vllm_key in sampling_cfg:
                extra_body[vllm_key] = sampling_cfg[vllm_key]

        max_tokens = (thinking_token_budget + 192) if thinking_token_budget > 0 else 2048

        create_kwargs: Dict[str, Any] = {
            "model": repo_id,
            "messages": messages,
            "temperature": float(sampling_cfg["temperature"]),
            "top_p": float(sampling_cfg["top_p"]),
            "presence_penalty": float(sampling_cfg.get("presence_penalty", 0.0)),
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "FallSceneVerdictV2",
                    "strict": True,
                    "schema": verdict_schema,
                },
            },
            "extra_body": extra_body,
        }
        if seed is not None:
            create_kwargs["seed"] = seed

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

        stream = client.chat.completions.create(**create_kwargs)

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
        hit_thinking_cap = bool(use_budget_param and thinking_token_budget > 0 and think_tokens >= thinking_token_budget)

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

    results: List[Dict[str, Any]] = []
    budget_supported = True

    try:
        # 2 Warmup calls (verifies reasoning parser + thinking_token_budget + XGrammar handoff)
        if jobs:
            w_job = jobs[0]
            w_prompt = build_v2_system_prompt(w_job["mask_mode"])
            for w_i in range(2):
                try:
                    w_out = _run_one_stream(w_job["image_b64"], w_prompt, use_budget_param=budget_supported)
                    if w_i == 0:
                        print(
                            f"[{model_key}] Warmup 1 OK | TTFT={w_out['ttft_ms']}ms | "
                            f"Think={w_out['think_tokens']}tok ({w_out['think_ms']}ms, cap={w_out['hit_thinking_cap']}) | "
                            f"Ans={w_out['answer_tokens']}tok ({w_out['answer_ms']}ms) | "
                            f"Class={w_out['scene_class']} ({w_out['confidence']})",
                            flush=True,
                        )
                except Exception as e:
                    err_low = str(e).lower()
                    if budget_supported and (
                        "thinking_token_budget" in err_low
                        or "extra_forbidden" in err_low
                        or "extra inputs" in err_low
                    ):
                        print(
                            f"[{model_key}] WARN: vLLM rejected `thinking_token_budget` ({e}); "
                            f"retrying without budget cap!",
                            flush=True,
                        )
                        budget_supported = False
                        _run_one_stream(w_job["image_b64"], w_prompt, use_budget_param=False)
                    else:
                        raise

        # Timed benchmark loop
        for idx, job in enumerate(jobs, start=1):
            prompt = build_v2_system_prompt(job["mask_mode"])
            try:
                out = _run_one_stream(job["image_b64"], prompt, use_budget_param=budget_supported)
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

            rec = {
                "model_key": model_key,
                "repo_id": repo_id,
                "sampling_cfg": sampling_cfg,
                "seed": seed,
                "mask_mode": job["mask_mode"],
                "filename": job["filename"],
                "source_dataset": job["source_dataset"],
                "slice_tag": job["slice_tag"],
                "expected_verdict": job["expected_verdict"],
                "expected_class": job["expected_class"],
                "masked_px": job["masked_px"],
                "edge_mask_ms": job["edge_mask_ms"],
                "thinking_budget_configured": thinking_token_budget if budget_supported else None,
                "is_correct": out["pred_verdict"] == job["expected_verdict"] and out["parse_ok"],
                "fine_class_match": out["scene_class"] == job["expected_class"] and out["parse_ok"],
                **out,
            }
            results.append(rec)

            if idx % 15 == 0 or idx == len(jobs):
                acc_so_far = sum(1 for r in results if r["is_correct"])
                print(
                    f"[{model_key}] Progress {idx}/{len(jobs)} | Acc={acc_so_far}/{idx} | "
                    f"Last: {job['mask_mode']}/{job['filename']} -> {out['scene_class']} "
                    f"({out['server_total_ms']}ms, {out['think_tokens']} think tok, cap={out['hit_thinking_cap']})",
                    flush=True,
                )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_file.close()

    return {
        "model_key": model_key,
        "repo_id": repo_id,
        "boot_s": boot_s,
        "budget_supported": budget_supported,
        "results": results,
    }


# ---------------------------------------------------------------------------
# 3. Local Orchestrator, Network RTT Calibration & Stratified Scorecard
# ---------------------------------------------------------------------------

def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(len(s) - 1, f + 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def print_scorecard(all_records: List[Dict[str, Any]], net_rtt_ms: float) -> None:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in all_records:
        grouped[(r["model_key"], r["mask_mode"])].append(r)

    header = (
        f"{'Model':<17} | {'Mask':<12} | {'MaskedAcc':<13} | {'FallRec':<7} | "
        f"{'HorizBed':<8} | {'Recl/Tr':<7} | {'Act/Cr':<7} | {'P1Miss':<6} | "
        f"{'TTFT':<6} | {'ThkMs':<6} | {'ThkTok':<6} | {'Cap%':<4} | "
        f"{'AnsMs':<6} | {'E2Ep50':<7} | {'Dec t/s':<7}"
    )
    print("\n" + "=" * len(header))
    print(f"STRATIFIED VLM BENCHMARK SCORECARD  (Calibrated Live Client<->Modal RTT = {net_rtt_ms:.1f} ms)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    def _frac(rows: List[Dict[str, Any]]) -> str:
        if not rows:
            return "-"
        ok = sum(1 for x in rows if x["is_correct"])
        return f"{ok}/{len(rows)}"

    for (model_key, mask_mode) in sorted(grouped.keys()):
        rows = grouped[(model_key, mask_mode)]
        masked_rows = [x for x in rows if not x["slice_tag"].startswith("p1_double_miss")]
        falls_m = [x for x in rows if x["slice_tag"] == "masked_falls"]
        horiz_m = [x for x in rows if x["slice_tag"] == "masked_horizontal_bed_sofa"]
        recl_m = [x for x in rows if x["slice_tag"] == "masked_reclining_or_bed_transition"]
        act_m = [x for x in rows if x["slice_tag"] == "masked_active_seated_crouching"]
        p1_m = [x for x in rows if x["slice_tag"].startswith("p1_double_miss")]

        ttfts = [x["ttft_ms"] for x in rows if x["server_total_ms"] > 0]
        thks = [x["think_ms"] for x in rows if x["server_total_ms"] > 0]
        thk_toks = [float(x["think_tokens"]) for x in rows if x["server_total_ms"] > 0]
        anss = [x["answer_ms"] for x in rows if x["server_total_ms"] > 0]
        e2es = [x["projected_e2e_ms"] for x in rows if x["server_total_ms"] > 0]
        tps = [x["overall_decode_tok_s"] for x in rows if x["overall_decode_tok_s"] > 0]
        cap_pct = (100.0 * sum(1 for x in rows if x.get("hit_thinking_cap")) / len(rows)) if rows else 0.0

        masked_pct = (100.0 * sum(1 for x in masked_rows if x["is_correct"]) / len(masked_rows)) if masked_rows else 0.0
        print(
            f"{model_key:<17} | {mask_mode:<12} | {masked_pct:5.1f}%({_frac(masked_rows):>5}) | "
            f"{_frac(falls_m):<7} | {_frac(horiz_m):<8} | {_frac(recl_m):<7} | "
            f"{_frac(act_m):<7} | {_frac(p1_m):<6} | "
            f"{percentile(ttfts, 50):4.0f}ms | {percentile(thks, 50):4.0f}ms | "
            f"{percentile(thk_toks, 50):6.0f} | {cap_pct:3.0f}% | "
            f"{percentile(anss, 50):4.0f}ms | {percentile(e2es, 50):5.0f}ms | "
            f"{percentile(tps, 50):6.1f}"
        )

    # Compact failure digest so misclassifications are immediately inspectable
    failures = [r for r in all_records if not r["is_correct"]]
    if failures:
        print(f"\n--- FAILURE DIGEST ({len(failures)} total across all runs) ---")
        for f in failures[:40]:
            snippet = (f.get("thinking_trace") or "").replace("\n", " ")[:115]
            print(
                f"  [{f['model_key']}/{f['mask_mode']}] {f['filename']} "
                f"(exp={f['expected_verdict']}/{f['expected_class']} -> "
                f"got={f['pred_verdict']}/{f['scene_class']} @{f['confidence']:.2f}, "
                f"thk={f['think_tokens']}tok cap={f.get('hit_thinking_cap')}) | {snippet}..."
            )
        if len(failures) > 40:
            print(f"  ... ({len(failures) - 40} more failures archived in JSONL)")


@app.local_entrypoint()
def main(
    models: str = "all",
    masks: str = "face_only,shading_full,mosaic_full",
    budget: int = 1024,
    seed: int = 42,
    smoke: bool = False,
    resume: bool = False,
) -> None:
    cloud_dir = Path(__file__).resolve().parent
    main_board_dir = cloud_dir.parent
    manifest_path = main_board_dir / "tests" / "eval_set" / "manifest.json"
    artifacts_dir = main_board_dir / "tests" / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    merged_jsonl = artifacts_dir / ("benchmark_results_smoke.jsonl" if smoke else "benchmark_results.jsonl")
    run_seed: Optional[int] = None if seed < 0 else seed

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run `python main_board/tests/build_eval_manifest_and_masks.py` first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest["items"]
    if smoke:
        items = [it for it in items if it["filename"] in SMOKE_FILENAMES]
        print(f"[SMOKE MODE] Selected {len(items)} anchor images -> {merged_jsonl.name}")

    target_models = list(MODEL_REGISTRY.keys()) if models.strip().lower() == "all" else [
        m.strip() for m in models.split(",") if m.strip()
    ]
    for mk in target_models:
        if mk not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model key `{mk}`. Valid keys: {list(MODEL_REGISTRY.keys())}")

    target_masks = [m.strip() for m in masks.split(",") if m.strip()]
    for mm in target_masks:
        if mm not in MASK_PRIVACY_NOTES:
            raise ValueError(f"Unknown mask `{mm}`. Valid masks: {list(MASK_PRIVACY_NOTES.keys())}")

    # Load existing records if --resume
    existing_records: List[Dict[str, Any]] = []
    done_keys: Set[Tuple[str, str, str]] = set()
    if resume and merged_jsonl.exists():
        for ln in merged_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            existing_records.append(rec)
            done_keys.add((rec["model_key"], rec["mask_mode"], rec["filename"]))
        print(f"[RESUME] Loaded {len(existing_records)} completed inference records.")

    # Calibrate live client-to-Modal upload/TLS RTT with a real 512px JPEG (6 calls, drop cold #1)
    sample_mask_rel = items[0]["masks"][target_masks[0]]["rel_path"]
    sample_b64 = base64.b64encode((main_board_dir / sample_mask_rel).read_bytes()).decode("ascii")
    rtt_samples: List[float] = []
    print(f"Calibrating live client<->Modal RTT using {len(sample_b64) // 1024} KB JPEG payload...")
    for i in range(6):
        t0 = time.perf_counter()
        _ = ping_network_rtt.remote(sample_b64)
        ms = (time.perf_counter() - t0) * 1000.0
        if i > 0:
            rtt_samples.append(ms)
    net_rtt_median_ms = round(statistics.median(rtt_samples), 1)
    print(f"Live Client<->Modal RTT (5 warm calls): median={net_rtt_median_ms}ms | samples={[round(x, 1) for x in rtt_samples]}")

    # Build base64 job payloads once
    all_jobs_template: List[Dict[str, Any]] = []
    for mask_mode in target_masks:
        for it in items:
            m_meta = it["masks"][mask_mode]
            img_bytes = (main_board_dir / m_meta["rel_path"]).read_bytes()
            all_jobs_template.append({
                "mask_mode": mask_mode,
                "filename": it["filename"],
                "source_dataset": it["source_dataset"],
                "slice_tag": it["slice_tag"],
                "expected_verdict": it["expected_verdict"],
                "expected_class": it["expected_class"],
                "masked_px": int(m_meta["masked_px"]),
                "edge_mask_ms": float(m_meta["edge_mask_ms"]),
                "image_b64": base64.b64encode(img_bytes).decode("ascii"),
            })

    all_records = list(existing_records)

    for model_key in target_models:
        pending_jobs = [
            j for j in all_jobs_template
            if (model_key, j["mask_mode"], j["filename"]) not in done_keys
        ]
        if not pending_jobs:
            print(f"[{model_key}] All jobs already completed in resume file. Skipping.")
            continue

        cfg = MODEL_REGISTRY[model_key]
        print(
            f"\n>>> Starting L40S container for {cfg['label']} "
            f"({len(pending_jobs)} inferences, budget={budget}, seed={run_seed})..."
        )
        out_bundle = run_single_model_on_l40s.remote(model_key, cfg, pending_jobs, budget, run_seed)
        model_rows = out_bundle["results"]
        for r in model_rows:
            r["network_rtt_median_ms"] = net_rtt_median_ms
            r["projected_e2e_ms"] = round(r["edge_mask_ms"] + net_rtt_median_ms + r["server_total_ms"], 1)

        # Save per-model checkpoint immediately so progress is never lost
        suffix = "_smoke" if smoke else ""
        per_model_path = artifacts_dir / f"benchmark_results_{model_key}{suffix}.jsonl"
        with per_model_path.open("w", encoding="utf-8") as f:
            for r in model_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        all_records.extend(model_rows)
        with merged_jsonl.open("w", encoding="utf-8") as f:
            for r in all_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        print(
            f"<<< Completed {model_key} (boot={out_bundle['boot_s']}s, budget_enforced={out_bundle['budget_supported']}). "
            f"Saved {len(model_rows)} traces -> {per_model_path}"
        )

    print_scorecard(all_records, net_rtt_median_ms)
    print(f"\nFull thinking traces & raw JSON archived in: {merged_jsonl}")