"""
Modal Serverless GPU-Snapshotted Deployment for MediBot Stage-2 Fall & Scene Verification.
Hosts `Qwen/Qwen3.6-35B-A3B-FP8` with native MTP (K=2) speculative decoding,
`qwen3` reasoning parser, and strict XGrammar 5-class MECE JSON handoff directly on
a single GPU-snapshotted `L40S` container (zero router double-hop, zero A100 double-billing):
- `nvidia/cuda:13.0.3-devel-ubuntu24.04` + Python 3.12 + `vllm==0.34.0` (cached base image)
- Reuses `medibot-hf-cache` Volume (zero 36GB weight re-download); local NVMe `/tmp` for JIT
- Modal CPU+GPU Memory Snapshot (`enable_gpu_snapshot=True`) + vLLM Sleep Mode Level 1
  (`/sleep?level=1` before snapshot -> `/wake_up` on restore) with 64 GiB host RAM
- Clamps CUDA graph capture via `{"max_cudagraph_capture_size": 16}` (covers B=1..4 x K+1=3 MTP)
- Exposes `GET /health`, `POST /`, and `POST /verify` directly on `VerifierL40S`

Deploy via CLI:
    modal deploy main_board/cloud/deploy_modal.py
"""

import asyncio
import base64
import io
import json
import logging
import os
import re
import subprocess
import time
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

try:
    from cloud.schemas import (
        FallSceneVerdict,
        build_fall_verifier_system_prompt,
        get_verdict_json_schema,
    )
except ImportError:
    from schemas import (
        FallSceneVerdict,
        build_fall_verifier_system_prompt,
        get_verdict_json_schema,
    )

logger = logging.getLogger("MediBot.Modal.Server")

APP_NAME = "medibot-qwen36-verifier"
MODEL_REPO_ID = "Qwen/Qwen3.6-35B-A3B-FP8"
HF_CACHE_VOLUME_NAME = "medibot-hf-cache"
HF_CACHE_MOUNT_DIR = "/root/.cache/huggingface"
VLLM_PORT = 8000

# Locked Alibaba vendor thinking recipe validated across 3 seeds (48/48 recall, 56/57 spec)
VENDOR_SAMPLING: Dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
}
THINKING_TOKEN_BUDGET = 1024
MTP_SPECULATIVE_TOKENS = 2
MAX_CUDAGRAPH_CAPTURE_SIZE = 16  # >= max_num_seqs(4) * (MTP K+1 = 3) = 12


class AsyncSceneWorker(Protocol):
    async def __call__(self, payload: Dict[str, Any]) -> Dict[str, Any]: ...


async def execute_multi_gpu_dispatch(
    payload: Dict[str, Any],
    primary_worker: Tuple[str, AsyncSceneWorker],
    backup_workers: Sequence[Tuple[str, AsyncSceneWorker]],
    dispatch_mode: str = "hedged",
    hedge_delay_s: float = 18.0,
) -> Dict[str, Any]:
    """Retained for offline router unit-test compatibility."""
    tasks: List[asyncio.Task] = []

    async def _run_tier(tier_name: str, worker: AsyncSceneWorker) -> Dict[str, Any]:
        result = await worker(payload)
        return {**result, "served_by_gpu": tier_name}

    try:
        primary_name, primary_fn = primary_worker
        t_primary = asyncio.create_task(_run_tier(primary_name, primary_fn))
        tasks.append(t_primary)

        if dispatch_mode == "parallel_race":
            for b_name, b_fn in backup_workers:
                tasks.append(asyncio.create_task(_run_tier(b_name, b_fn)))
        else:
            done, _ = await asyncio.wait(
                [t_primary], timeout=hedge_delay_s, return_when=asyncio.FIRST_COMPLETED
            )
            if t_primary in done:
                if not t_primary.cancelled() and t_primary.exception() is None:
                    return t_primary.result()
                logger.warning("Primary %s worker failed early: %r", primary_name, t_primary.exception())
                tasks.remove(t_primary)

            for b_name, b_fn in backup_workers:
                tasks.append(asyncio.create_task(_run_tier(b_name, b_fn)))

        while tasks:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for finished in done:
                if not finished.cancelled() and finished.exception() is None:
                    winner = finished.result()
                    for slower in pending:
                        slower.cancel()
                    return winner
                if not finished.cancelled():
                    logger.warning("GPU worker failed: %r", finished.exception())
                tasks.remove(finished)

        return {
            "spatial_reasoning": "All cloud GPU workers failed; failing closed to uncertain.",
            "scene_class": "UNCERTAIN_OR_OCCLUDED",
            "confidence": 0.0,
            "served_by_gpu": "FALLBACK",
            "mtp_active": False,
            "ttft_ms": 0.0,
            "server_total_ms": 0.0,
            "think_tokens": 0,
            "decode_tok_s": 0.0,
            "hit_thinking_cap": False,
        }
    finally:
        pending_tasks = [t for t in tasks if not t.done()]
        for task in pending_tasks:
            task.cancel()
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)


try:
    import modal

    app = modal.App(APP_NAME)
    hf_cache_volume = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)
    _LOCAL_SCHEMAS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schemas.py")

    # Base layers are byte-for-byte identical to cached image `im-9OgQg85wNhVA7ecHejWSCd` ($0 rebuild).
    # Only the lightweight sleep/snapshot env vars + schemas.py file sit at the tail.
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
        .env({
            "VLLM_SERVER_DEV_MODE": "1",
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
        })
        .add_local_file(_LOCAL_SCHEMAS_PATH, remote_path="/root/schemas.py")
    )

    @app.cls(
        gpu="L40S",
        image=vllm_image,
        cpu=4.0,
        # 64 GiB host RAM safely holds ~36GB offloaded FP8 weights during /sleep?level=1
        memory=65536,
        volumes={HF_CACHE_MOUNT_DIR: hf_cache_volume},
        scaledown_window=90,
        max_containers=1,
        retries=0,
        timeout=120,
        startup_timeout=480,
        enable_memory_snapshot=True,
        experimental_options={"enable_gpu_snapshot": True},
    )
    @modal.concurrent(max_inputs=4)
    class VerifierL40S:
        @staticmethod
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

        @staticmethod
        def _normalize_single_image_b64(payload: Dict[str, Any]) -> str:
            from PIL import Image

            b64_str = payload.get("image_b64") or ""
            if not b64_str:
                imgs = payload.get("images_b64") or []
                b64_str = imgs[-1] if imgs else ""
            if not b64_str:
                return ""

            raw_bytes = base64.b64decode(b64_str)
            img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            if max(img.width, img.height) > 512:
                img.thumbnail((512, 512))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=92)
                return base64.b64encode(buf.getvalue()).decode("ascii")
            return b64_str

        def _wait_health(self, max_wait_s: float = 360.0) -> None:
            import requests

            deadline = time.perf_counter() + max_wait_s
            while time.perf_counter() < deadline:
                if self._proc is None or self._proc.poll() is not None:
                    rc = None if self._proc is None else self._proc.returncode
                    raise RuntimeError(f"vllm serve exited unexpectedly (rc={rc})")
                try:
                    r = requests.get(
                        f"http://127.0.0.1:{VLLM_PORT}/health",
                        headers={"Connection": "close"},
                        timeout=2.0,
                    )
                    if r.status_code == 200:
                        return
                except Exception:
                    pass
                time.sleep(1.0)
            raise TimeoutError(f"vllm serve failed /health check within {max_wait_s:.0f}s")

        def _stop_vllm_server(self) -> None:
            proc = getattr(self, "_proc", None)
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                self._proc = None

        def _launch_vllm_server(self, use_mtp: bool) -> None:
            cmd = [
                "vllm",
                "serve",
                MODEL_REPO_ID,
                "--host", "127.0.0.1",
                "--port", str(VLLM_PORT),
                "--tensor-parallel-size", "1",
                "--max-model-len", "8192",
                "--max-num-seqs", "4",
                "--gpu-memory-utilization", "0.92",
                "--reasoning-parser", "qwen3",
                "--limit-mm-per-prompt", '{"image": 1}',
                "--compilation-config", json.dumps({
                    "max_cudagraph_capture_size": MAX_CUDAGRAPH_CAPTURE_SIZE,
                }),
                "--enable-sleep-mode",
                "--trust-remote-code",
                "--disable-log-requests",
            ]
            if use_mtp and MTP_SPECULATIVE_TOKENS > 0:
                cmd.extend([
                    "--speculative-config",
                    json.dumps({"method": "mtp", "num_speculative_tokens": MTP_SPECULATIVE_TOKENS}),
                ])

            tag = f"mtp{MTP_SPECULATIVE_TOKENS}" if use_mtp else "nomtp"
            print(f"[qwen36/l40s/{tag}] Launching vllm serve (direct stdout, sleep-mode=on)...", flush=True)
            t_boot = time.perf_counter()
            # Stream directly to Modal stdout/stderr: live visibility + zero dangling /tmp file descriptors for CRIU
            self._proc = subprocess.Popen(cmd)
            try:
                self._wait_health(max_wait_s=360.0)
            except Exception:
                self._stop_vllm_server()
                raise
            print(f"[qwen36/l40s/{tag}] vllm healthy in {time.perf_counter() - t_boot:.1f}s", flush=True)

        def _infer_single(
            self,
            client: Any,
            image_b64: str,
            system_prompt: str,
            thinking_budget: int = THINKING_TOKEN_BUDGET,
        ) -> Dict[str, Any]:
            t_start = time.perf_counter()
            t_first_tok: Optional[float] = None
            think_chunks: List[str] = []
            ans_chunks: List[str] = []
            think_chunk_n = 0
            ans_chunk_n = 0
            usage_comp_tok = 0
            usage_reason_tok: Optional[int] = None

            stream = client.chat.completions.create(
                model=MODEL_REPO_ID,
                messages=[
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
                ],
                temperature=float(VENDOR_SAMPLING["temperature"]),
                top_p=float(VENDOR_SAMPLING["top_p"]),
                presence_penalty=float(VENDOR_SAMPLING["presence_penalty"]),
                max_tokens=thinking_budget + 192,
                stream=True,
                stream_options={"include_usage": True},
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "FallSceneVerdict",
                        "strict": True,
                        "schema": self._verdict_schema,
                    },
                },
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": True},
                    "thinking_token_budget": thinking_budget,
                    "top_k": int(VENDOR_SAMPLING["top_k"]),
                    "min_p": float(VENDOR_SAMPLING["min_p"]),
                    "repetition_penalty": float(VENDOR_SAMPLING["repetition_penalty"]),
                },
            )

            for chunk in stream:
                now = time.perf_counter()
                if getattr(chunk, "usage", None) is not None:
                    usage_comp_tok = int(getattr(chunk.usage, "completion_tokens", 0) or 0)
                    details = getattr(chunk.usage, "completion_tokens_details", None)
                    if details is not None and getattr(details, "reasoning_tokens", None) is not None:
                        usage_reason_tok = int(details.reasoning_tokens)

                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                r_text = self._extract_reasoning_delta(delta)
                c_text = getattr(delta, "content", None) or ""

                if r_text:
                    if t_first_tok is None:
                        t_first_tok = now
                    think_chunks.append(r_text)
                    think_chunk_n += 1
                if c_text:
                    if t_first_tok is None:
                        t_first_tok = now
                    ans_chunks.append(c_text)
                    ans_chunk_n += 1

            t_end = time.perf_counter()
            ttft_ms = round(((t_first_tok - t_start) * 1000.0) if t_first_tok else (t_end - t_start) * 1000.0, 1)
            server_total_ms = round((t_end - t_start) * 1000.0, 1)
            decode_span_s = max(1e-6, (t_end - t_first_tok)) if t_first_tok else max(1e-6, t_end - t_start)

            think_tokens = usage_reason_tok if usage_reason_tok is not None else think_chunk_n
            total_out_tokens = usage_comp_tok if usage_comp_tok > 0 else (think_tokens + ans_chunk_n)
            decode_tok_s = round(total_out_tokens / decode_span_s, 1)
            hit_cap = bool(thinking_budget > 0 and think_tokens >= thinking_budget - 1)

            raw_json = "".join(ans_chunks).strip()
            full_trace = "".join(think_chunks).strip()
            reasoning_excerpt = full_trace[-280:].replace("\n", " ").strip() if full_trace else ""

            telemetry = {
                "spatial_reasoning": reasoning_excerpt,
                "served_by_gpu": "L40S",
                "mtp_active": self._mtp_active,
                "ttft_ms": ttft_ms,
                "server_total_ms": server_total_ms,
                "think_tokens": think_tokens,
                "decode_tok_s": decode_tok_s,
                "hit_thinking_cap": hit_cap,
            }

            try:
                validated = FallSceneVerdict.model_validate_json(raw_json)
                return {**validated.model_dump(), **telemetry}
            except Exception:
                match = re.search(r"\{.*\}", raw_json, re.DOTALL)
                if match:
                    try:
                        validated = FallSceneVerdict.model_validate_json(match.group(0))
                        return {**validated.model_dump(), **telemetry}
                    except Exception:
                        pass
                return {
                    "scene_class": "UNCERTAIN_OR_OCCLUDED",
                    "confidence": 0.0,
                    **telemetry,
                    "spatial_reasoning": reasoning_excerpt or "Malformed JSON from VLM; failing closed.",
                }

        @modal.enter(snap=True)
        def load_and_snapshot(self) -> None:
            import requests
            from openai import OpenAI
            from PIL import Image

            t_snap = time.perf_counter()
            self._proc = None
            self._client = None
            self._is_sleeping = False
            self._verdict_schema = get_verdict_json_schema()
            self._default_prompt = build_fall_verifier_system_prompt()

            self._mtp_active = True
            try:
                self._launch_vllm_server(use_mtp=True)
            except Exception as e:
                print(f"[qwen36/l40s] MTP startup failed ({e!r}); falling back to standard FP8.", flush=True)
                self._mtp_active = False
                self._launch_vllm_server(use_mtp=False)

            # Warmup ViT, MTP draft/verify kernels, and XGrammar FSM using a temporary client
            # that is closed BEFORE /sleep?level=1 so no open httpx sockets enter the CRIU snapshot.
            t_warm = time.perf_counter()
            dummy = Image.new("RGB", (512, 288), color=(0, 0, 0))
            buf = io.BytesIO()
            dummy.save(buf, format="JPEG", quality=85)
            dummy_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

            warmup_client = OpenAI(base_url=f"http://127.0.0.1:{VLLM_PORT}/v1", api_key="EMPTY")
            try:
                _ = self._infer_single(warmup_client, dummy_b64, self._default_prompt, thinking_budget=32)
            finally:
                warmup_client.close()
            print(f"[qwen36/l40s] Warmup done in {time.perf_counter() - t_warm:.1f}s", flush=True)

            # Level 1 sleep offloads ~36GB FP8 weights to host RAM and discards empty KV cache
            # (NEVER use level=2 with MTP due to draft-weight reload regression).
            t_sleep = time.perf_counter()
            r = requests.post(
                f"http://127.0.0.1:{VLLM_PORT}/sleep?level=1",
                headers={"Connection": "close"},
                timeout=120.0,
            )
            r.raise_for_status()
            self._is_sleeping = True
            self._snap_build_s = round(time.perf_counter() - t_snap, 1)
            print(
                f"[qwen36/l40s] Sleep(level=1) done in {time.perf_counter() - t_sleep:.1f}s "
                f"(total snap build={self._snap_build_s}s, mtp={self._mtp_active}). Ready to snapshot.",
                flush=True,
            )

        @modal.enter(snap=False)
        def wake_after_restore(self) -> None:
            import requests
            from openai import OpenAI

            t_wake = time.perf_counter()
            if getattr(self, "_is_sleeping", False):
                r = requests.post(
                    f"http://127.0.0.1:{VLLM_PORT}/wake_up",
                    headers={"Connection": "close"},
                    timeout=120.0,
                )
                r.raise_for_status()
                self._wait_health(max_wait_s=60.0)
                self._is_sleeping = False

            self._client = OpenAI(base_url=f"http://127.0.0.1:{VLLM_PORT}/v1", api_key="EMPTY")
            self._wake_s = round(time.perf_counter() - t_wake, 2)
            print(
                f"[qwen36/l40s] Wakeup complete in {self._wake_s}s (mtp={self._mtp_active})",
                flush=True,
            )

        @modal.exit()
        def shutdown(self) -> None:
            client = getattr(self, "_client", None)
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
                self._client = None
            self._stop_vllm_server()

        def _handle_evaluate(self, payload: Dict[str, Any]) -> Dict[str, Any]:
            image_b64 = self._normalize_single_image_b64(payload)
            if not image_b64:
                return {
                    "scene_class": "UNCERTAIN_OR_OCCLUDED",
                    "confidence": 0.0,
                    "spatial_reasoning": "Empty image payload; failing closed.",
                    "served_by_gpu": "L40S",
                    "mtp_active": self._mtp_active,
                    "ttft_ms": 0.0,
                    "server_total_ms": 0.0,
                    "think_tokens": 0,
                    "decode_tok_s": 0.0,
                    "hit_thinking_cap": False,
                }
            system_prompt = payload.get("system_prompt") or self._default_prompt
            budget = int(payload.get("thinking_token_budget", THINKING_TOKEN_BUDGET))
            return self._infer_single(self._client, image_b64, system_prompt, thinking_budget=budget)

        @modal.asgi_app(label="medibot-qwen36-verifier")
        def web_app(self):
            from fastapi import FastAPI

            api = FastAPI(title="MediBot Qwen3.6-35B-A3B Direct L40S Verifier")

            @api.get("/health")
            async def health() -> Dict[str, Any]:
                alive = self._proc is not None and self._proc.poll() is None
                return {
                    "status": "ok" if alive else "degraded",
                    "gpu_tier": "L40S",
                    "model": MODEL_REPO_ID,
                    "mtp_active": self._mtp_active,
                    "mtp_tokens": MTP_SPECULATIVE_TOKENS,
                    "snap_build_s": getattr(self, "_snap_build_s", None),
                    "wake_s": getattr(self, "_wake_s", None),
                }

            @api.post("/")
            async def verify_root(payload: Dict[str, Any]) -> Dict[str, Any]:
                return await asyncio.to_thread(self._handle_evaluate, payload)

            @api.post("/verify")
            async def verify_endpoint(payload: Dict[str, Any]) -> Dict[str, Any]:
                return await asyncio.to_thread(self._handle_evaluate, payload)

            return api

except ImportError:
    pass