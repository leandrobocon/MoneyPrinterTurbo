import json
import mimetypes
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import quote_plus

import requests
from loguru import logger

from app.config import config
from app.models.schema import MaterialInfo, VideoAspect


DEFAULT_BASE_URL = "http://127.0.0.1:8188"
DEFAULT_WAN_MODEL = "wan2.1_t2v_1.3B_bf16.safetensors"
DEFAULT_CLIP_NAME = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
DEFAULT_VAE_NAME = "wan_2.1_vae.safetensors"
DEFAULT_MINIMAX_RESOLUTION = "768x448"
DEFAULT_STEPS = 12
DEFAULT_CFG = 4.0
DEFAULT_FPS = 16
DEFAULT_SAMPLER = "euler"
DEFAULT_SCHEDULER = "simple"
DEFAULT_PROMPT_TEMPLATE = (
    "{term}, animated notebook doodle style, cute colorful marker sketch on spiral lined notebook paper, clean wooden desk background, vibrant educational illustration, high resolution"
)
DEFAULT_NEGATIVE_PROMPT = (
    "photorealistic, real life photo, realistic animals, wildlife documentary, cgi, 3d render, "
    "plastic, fake, low quality, worst quality, blurry, distorted, deformation, static, artifacts"
)
DEFAULT_POLL_INTERVAL_SECONDS = 3.0
DEFAULT_RUN_TIMEOUT_SECONDS = 14400.0


class ComfyUIError(RuntimeError):
    """ComfyUI request or execution error."""

    def __init__(self, message: str, prompt_id: str = ""):
        super().__init__(message)
        self.prompt_id = prompt_id


def is_enabled(settings: Mapping[str, Any] | None = None) -> bool:
    """Check if ComfyUI service is configured and enabled."""
    settings = config.app if settings is None else settings
    base_url = str(settings.get("comfyui_base_url", DEFAULT_BASE_URL) or "").strip()
    return bool(base_url)


def _base_url() -> str:
    return str(
        config.app.get("comfyui_base_url", DEFAULT_BASE_URL) or DEFAULT_BASE_URL
    ).rstrip("/")


def _wan_model() -> str:
    return str(
        config.app.get("comfyui_wan_model", DEFAULT_WAN_MODEL) or DEFAULT_WAN_MODEL
    ).strip()


def _clip_name() -> str:
    return str(
        config.app.get("comfyui_clip_name", DEFAULT_CLIP_NAME) or DEFAULT_CLIP_NAME
    ).strip()


def _vae_name() -> str:
    return str(
        config.app.get("comfyui_vae_name", DEFAULT_VAE_NAME) or DEFAULT_VAE_NAME
    ).strip()


def _steps() -> int:
    try:
        val = int(config.app.get("comfyui_steps", DEFAULT_STEPS))
        return max(1, min(val, 100))
    except (TypeError, ValueError):
        return DEFAULT_STEPS


def _cfg() -> float:
    try:
        val = float(config.app.get("comfyui_cfg", DEFAULT_CFG))
        return max(1.0, min(val, 20.0))
    except (TypeError, ValueError):
        return DEFAULT_CFG


def _fps() -> int:
    try:
        val = int(config.app.get("comfyui_fps", DEFAULT_FPS))
        return max(8, min(val, 60))
    except (TypeError, ValueError):
        return DEFAULT_FPS


def _sampler() -> str:
    return str(
        config.app.get("comfyui_sampler", DEFAULT_SAMPLER) or DEFAULT_SAMPLER
    ).strip()


def _scheduler() -> str:
    return str(
        config.app.get("comfyui_scheduler", DEFAULT_SCHEDULER) or DEFAULT_SCHEDULER
    ).strip()


def _prompt_template() -> str:
    return str(
        config.app.get("comfyui_prompt_template", DEFAULT_PROMPT_TEMPLATE)
        or DEFAULT_PROMPT_TEMPLATE
    ).strip()


def _negative_prompt() -> str:
    return str(
        config.app.get("comfyui_negative_prompt", DEFAULT_NEGATIVE_PROMPT)
        or DEFAULT_NEGATIVE_PROMPT
    ).strip()


def _format_prompt(term: str, template_override: str | None = None) -> str:
    if template_override is not None:
        template = str(template_override).strip()
    else:
        template = _prompt_template()
    if "{term}" in template:
        return template.replace("{term}", term)
    return f"{term}, {template}" if template else term


def _upload_image_to_comfyui(base_url: str, image_path: str) -> str:
    """Upload a local keyframe image to ComfyUI and return the saved filename."""
    path = Path(image_path)
    if not path.is_file():
        raise ComfyUIError(f"Keyframe image not found: {image_path}")

    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    upload_url = f"{base_url.rstrip('/')}/upload/image"
    try:
        with open(path, "rb") as image_file:
            resp = requests.post(
                upload_url,
                files={"image": (path.name, image_file, mime_type)},
                data={"overwrite": "true"},
                timeout=60,
            )
        resp.raise_for_status()
        payload = resp.json()
    except ComfyUIError:
        raise
    except Exception as e:
        logger.error(f"Failed to upload image to ComfyUI ({upload_url}): {e}")
        raise ComfyUIError(f"Failed to upload image to ComfyUI: {e}")

    uploaded_name = str(payload.get("name") or "").strip()
    if not uploaded_name:
        raise ComfyUIError(f"ComfyUI image upload did not return a filename: {payload}")
    subfolder = str(payload.get("subfolder") or "").strip()
    return f"{subfolder}/{uploaded_name}" if subfolder else uploaded_name


def _resolution_for_aspect(aspect: VideoAspect) -> tuple[int, int]:
    """Return width, height for Wan 2.1 depending on aspect ratio."""
    if aspect == VideoAspect.landscape:
        return 832, 480
    elif aspect == VideoAspect.portrait:
        return 480, 832
    elif aspect == VideoAspect.square:
        return 512, 512
    return 480, 832


def _calculate_wan_frame_count(duration_seconds: int, fps: int = DEFAULT_FPS) -> int:
    """
    Wan 2.1 uses 4*k + 1 frames.
    For example: 17 frames (~1s), 33 frames (~2s), 49 frames (~3s), 65 frames (~4s), 81 frames (~5s).
    """
    target_frames = max(1, duration_seconds) * fps
    k = max(1, round((target_frames - 1) / 4))
    return int(4 * k + 1)


def build_wan_workflow(
    positive_prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    frame_count: int,
    steps: int,
    cfg: float,
    seed: int,
    fps: int,
) -> dict[str, Any]:
    """Constructs the prompt graph for ComfyUI Wan 2.1 Text-to-Video."""
    return {
        "10": {
            "inputs": {
                "unet_name": _wan_model(),
                "weight_dtype": "default",
            },
            "class_type": "UNETLoader",
        },
        "11": {
            "inputs": {
                "clip_name": _clip_name(),
                "type": "wan",
            },
            "class_type": "CLIPLoader",
        },
        "12": {
            "inputs": {
                "vae_name": _vae_name(),
            },
            "class_type": "VAELoader",
        },
        "13": {
            "inputs": {
                "shift": 8.0,
                "model": ["10", 0],
            },
            "class_type": "ModelSamplingSD3",
        },
        "14": {
            "inputs": {
                "text": positive_prompt,
                "clip": ["11", 0],
            },
            "class_type": "CLIPTextEncode",
        },
        "15": {
            "inputs": {
                "text": negative_prompt,
                "clip": ["11", 0],
            },
            "class_type": "CLIPTextEncode",
        },
        "16": {
            "inputs": {
                "width": width,
                "height": height,
                "length": frame_count,
                "batch_size": 1,
            },
            "class_type": "EmptyHunyuanLatentVideo",
        },
        "17": {
            "inputs": {
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": _sampler(),
                "scheduler": _scheduler(),
                "denoise": 1.0,
                "model": ["13", 0],
                "positive": ["14", 0],
                "negative": ["15", 0],
                "latent_image": ["16", 0],
            },
            "class_type": "KSampler",
        },
        "18": {
            "inputs": {
                "samples": ["17", 0],
                "vae": ["12", 0],
            },
            "class_type": "VAEDecode",
        },
        "19": {
            "inputs": {
                "fps": float(fps),
                "images": ["18", 0],
            },
            "class_type": "CreateVideo",
        },
        "20": {
            "inputs": {
                "filename_prefix": "video/MPT_Wan",
                "format": "auto",
                "video": ["19", 0],
            },
            "class_type": "SaveVideo",
        },
    }


def build_minimax_workflow(
    positive_prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    frame_count: int,
    steps: int = 8,
    cfg: float = 1.0,
    seed: int = 42,
    fps: int = 24,
) -> dict[str, Any]:
    """Constructs the prompt graph for ComfyUI MiniMax H3 Local Video Generation."""
    return {
        "1": {
            "inputs": {
                "unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "weight_dtype": "default",
            },
            "class_type": "UNETLoader",
        },
        "2": {
            "inputs": {
                "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                "type": "minimax",
                "device": "cpu",
            },
            "class_type": "CLIPLoader",
        },
        "3": {
            "inputs": {
                "vae_name": "minimax_h3_video_vae_int8_convrot.safetensors",
            },
            "class_type": "VAELoader",
        },
        "4": {
            "inputs": {
                "model": ["1", 0],
                "shift_video": 12.0,
                "shift_audio": 3.0,
            },
            "class_type": "MiniMaxH3SigmaShift",
        },
        "5": {
            "inputs": {
                "model": ["4", 0],
                "lora_name": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
                "strength_model": 1.0,
            },
            "class_type": "LoraLoaderModelOnly",
        },
        "6": {
            "inputs": {
                "text": positive_prompt,
                "clip": ["2", 0],
            },
            "class_type": "CLIPTextEncode",
        },
        "7": {
            "inputs": {
                "text": negative_prompt,
                "clip": ["2", 0],
            },
            "class_type": "CLIPTextEncode",
        },
        "8": {
            "inputs": {
                "width": width,
                "height": height,
                "length": max(5, frame_count),
            },
            "class_type": "EmptyMiniMaxH3LatentAV",
        },
        "9": {
            "inputs": {
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["5", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["8", 0],
            },
            "class_type": "KSampler",
        },
        "10": {
            "inputs": {
                "samples": ["9", 0],
                "vae": ["3", 0],
            },
            "class_type": "VAEDecode",
        },
        "11": {
            "inputs": {
                "fps": float(fps),
                "images": ["10", 0],
            },
            "class_type": "CreateVideo",
        },
        "12": {
            "inputs": {
                "filename_prefix": "video/MPT_MiniMax",
                "format": "auto",
                "video": ["11", 0],
            },
            "class_type": "SaveVideo",
        },
    }


def build_minimax_i2v_workflow(
    positive_prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    frame_count: int,
    uploaded_image_name: str,
    steps: int = 8,
    cfg: float = 1.0,
    seed: int = 42,
    fps: int = 24,
) -> dict[str, Any]:
    """Constructs the prompt graph for ComfyUI MiniMax H3 Image-to-Video."""
    workflow = build_minimax_workflow(
        positive_prompt=positive_prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        frame_count=frame_count,
        steps=steps,
        cfg=cfg,
        seed=seed,
        fps=fps,
    )
    workflow.pop("8", None)
    workflow["13"] = {
        "inputs": {
            "image": uploaded_image_name,
        },
        "class_type": "LoadImage",
    }
    workflow["6"] = {
        "inputs": {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "prompt": positive_prompt,
            "width": width,
            "height": height,
            "length": max(5, frame_count),
            "first_frame": ["13", 0],
        },
        "class_type": "MiniMaxH3ImageToVideo",
    }
    workflow["9"]["inputs"]["positive"] = ["6", 0]
    workflow["9"]["inputs"]["latent_image"] = ["6", 1]
    return workflow


def build_qwen_image_workflow(
    positive_prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    cfg: float,
    seed: int,
) -> dict[str, Any]:
    """Constructs the prompt graph for ComfyUI Qwen Image 2.1 / Z-Image Text-to-Image."""
    return {
        "1": {
            "inputs": {
                "unet_name": str(config.app.get("comfyui_qwen_model", "qwen_image_2.1_int8_convrot.safetensors") or "qwen_image_2.1_int8_convrot.safetensors").strip(),
                "weight_dtype": "default",
            },
            "class_type": "UNETLoader",
        },
        "2": {
            "inputs": {
                "clip_name": str(config.app.get("comfyui_qwen_clip", "qwen3vl_8b_int8_convrot.safetensors") or "qwen3vl_8b_int8_convrot.safetensors").strip(),
                "type": "qwen_image",
            },
            "class_type": "CLIPLoader",
        },
        "3": {
            "inputs": {
                "vae_name": str(config.app.get("comfyui_qwen_vae", "qwen_image_2.1_vae_bf16.safetensors") or "qwen_image_2.1_vae_bf16.safetensors").strip(),
            },
            "class_type": "VAELoader",
        },
        "4": {
            "inputs": {
                "clip": ["2", 0],
                "text": positive_prompt,
            },
            "class_type": "CLIPTextEncode",
        },
        "5": {
            "inputs": {
                "clip": ["2", 0],
                "text": negative_prompt,
            },
            "class_type": "CLIPTextEncode",
        },
        "6": {
            "inputs": {
                "width": width,
                "height": height,
                "batch_size": 1,
            },
            "class_type": "EmptyLatentImage",
        },
        "7": {
            "inputs": {
                "model": ["1", 0],
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["6", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": _sampler(),
                "scheduler": _scheduler(),
                "denoise": 1.0,
            },
            "class_type": "KSampler",
        },
        "8": {
            "inputs": {
                "samples": ["7", 0],
                "vae": ["3", 0],
            },
            "class_type": "VAEDecode",
        },
        "9": {
            "inputs": {
                "filename_prefix": "MPT_QWEN_IMG",
                "images": ["8", 0],
            },
            "class_type": "SaveImage",
        },
    }


def _minimax_resolution_for_aspect(aspect: VideoAspect) -> tuple[int, int]:
    """
    Return dimensions for MiniMax H3.
    Defaults to 768x448 (um pouco maior e bem mais nítido que 576x320, mantendo boa velocidade no Mac MPS).
    """
    res_setting = str(
        config.app.get("comfyui_minimax_resolution", DEFAULT_MINIMAX_RESOLUTION)
        or DEFAULT_MINIMAX_RESOLUTION
    ).strip().lower()

    if res_setting in ("832x480", "480p"):
        w, h = 832, 480
    elif res_setting in ("576x320", "320p"):
        w, h = 576, 320
    elif "x" in res_setting:
        try:
            parts = res_setting.split("x")
            rw, rh = int(parts[0].strip()), int(parts[1].strip())
            w = max(32, (rw // 32) * 32)
            h = max(32, (rh // 32) * 32)
        except Exception:
            w, h = 768, 448
    else:
        w, h = 768, 448

    if aspect == VideoAspect.landscape:
        return max(w, h), min(w, h)
    elif aspect == VideoAspect.portrait:
        return min(w, h), max(w, h)
    elif aspect == VideoAspect.square:
        side = min(max(w, h), 512)
        side = max(32, (side // 32) * 32)
        return side, side
    return max(w, h), min(w, h)


def _calculate_minimax_frame_count(duration_seconds: int, fps: int = 24) -> int:
    """
    MiniMax H3 uses 17*k + 5 frames at 24 fps.
    For example: 22 (~0.9s), 56 (~2.3s), 90 (~3.8s), 124 (~5.2s), 141 (~5.9s ~6s).
    """
    target = max(1, duration_seconds) * fps
    k = max(1, round((target - 5) / 17))
    return int(17 * k + 5)


def generate_video(
    search_term: str,
    video_aspect: VideoAspect,
    duration: int,
    save_dir: str,
    seed: int | None = None,
    first_frame_path: str | None = None,
    prompt_template_override: str | None = None,
    negative_prompt_override: str | None = None,
) -> tuple[str | None, int]:
    """
    Submits a Wan 2.1 or MiniMax H3 video generation request to ComfyUI, waits for completion,
    and returns (saved_local_path, actual_duration_seconds).
    """
    base_url = _base_url()
    steps = _steps()
    cfg = _cfg()
    fps = _fps()
    positive_prompt = _format_prompt(
        search_term,
        template_override=prompt_template_override,
    )
    negative_prompt = (
        str(negative_prompt_override).strip()
        if negative_prompt_override is not None
        else _negative_prompt()
    )
    width, height = _resolution_for_aspect(video_aspect)
    frame_count = _calculate_wan_frame_count(duration, fps)
    actual_duration = max(1, round(frame_count / fps))
    actual_seed = random.randint(1, 10**14) if seed is None else seed

    current_model = _wan_model()
    is_minimax = "minimax" in current_model.lower()

    import sys
    if sys.platform == "darwin" and ("fp8" in current_model.lower() or "14b" in current_model.lower()):
        raise ComfyUIError(
            f"O modelo '{current_model}' (Float8/FP8) não é suportado pelo PyTorch no Apple Silicon / Metal (MPS backend). "
            f"No macOS, utilize o modelo 'MiniMax H3 Local' (int8 turbo) ou 'Wan 2.1 1.3B' (bf16)."
        )

    if is_minimax:
        mm_fps = 24
        mm_width, mm_height = _minimax_resolution_for_aspect(video_aspect)
        mm_frame_count = _calculate_minimax_frame_count(duration, mm_fps)
        actual_duration = max(1, round(mm_frame_count / mm_fps))
        mm_steps = 4  # Ultra-otimizado com Turbo LoRA para melhor desempenho no Mac MPS
        if first_frame_path and os.path.isfile(first_frame_path):
            uploaded_image_name = _upload_image_to_comfyui(base_url, first_frame_path)
            logger.info(
                f"ComfyUI MiniMax H3 I2V video request: term={search_term!r}, "
                f"first_frame={first_frame_path!r} -> {uploaded_image_name!r}, "
                f"prompt={positive_prompt!r}, resolution={mm_width}x{mm_height}, "
                f"frames={mm_frame_count} (~{actual_duration}s), steps={mm_steps} (turbo)"
            )
            workflow = build_minimax_i2v_workflow(
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                width=mm_width,
                height=mm_height,
                frame_count=mm_frame_count,
                uploaded_image_name=uploaded_image_name,
                steps=mm_steps,
                cfg=1.0,
                seed=actual_seed,
                fps=mm_fps,
            )
        else:
            logger.info(
                f"ComfyUI MiniMax H3 fast video request: term={search_term!r}, prompt={positive_prompt!r}, "
                f"resolution={mm_width}x{mm_height}, frames={mm_frame_count} (~{actual_duration}s), steps={mm_steps} (turbo)"
            )
            workflow = build_minimax_workflow(
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                width=mm_width,
                height=mm_height,
                frame_count=mm_frame_count,
                steps=mm_steps,
                cfg=1.0,
                seed=actual_seed,
                fps=mm_fps,
            )
    else:
        logger.info(
            f"ComfyUI Wan 2.1 video request: term={search_term!r}, prompt={positive_prompt!r}, "
            f"resolution={width}x{height}, frames={frame_count}, steps={steps}, fps={fps}"
        )
        workflow = build_wan_workflow(
            positive_prompt=positive_prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            frame_count=frame_count,
            steps=steps,
            cfg=cfg,
            seed=actual_seed,
            fps=fps,
        )

    try:
        resp = requests.post(
            f"{base_url}/prompt",
            json={"prompt": workflow},
            timeout=30,
        )
        resp.raise_for_status()
        res_data = resp.json()
        prompt_id = res_data.get("prompt_id")
        if not prompt_id:
            raise ComfyUIError(f"No prompt_id returned by ComfyUI: {res_data}")
    except Exception as e:
        logger.error(f"Failed to submit prompt to ComfyUI: {e}")
        raise ComfyUIError(f"Failed to submit prompt to ComfyUI: {e}")

    logger.info(f"ComfyUI prompt submitted: prompt_id={prompt_id}. Waiting for generation...")

    start_time = time.time()
    poll_interval = float(
        config.app.get("comfyui_poll_interval_seconds", DEFAULT_POLL_INTERVAL_SECONDS)
        or DEFAULT_POLL_INTERVAL_SECONDS
    )
    timeout = float(
        config.app.get("comfyui_timeout_seconds", DEFAULT_RUN_TIMEOUT_SECONDS)
        or DEFAULT_RUN_TIMEOUT_SECONDS
    )

    output_files: list[dict[str, Any]] = []
    last_log_time = start_time
    last_active_time = start_time
    max_inactivity_seconds = 1800.0  # 30 minutes without being in queue or history before timing out

    while True:
        time.sleep(poll_interval)
        elapsed = time.time() - start_time
        
        # Check history first
        try:
            h_resp = requests.get(f"{base_url}/history/{prompt_id}", timeout=15)
            if h_resp.status_code == 200:
                h_data = h_resp.json()
                if prompt_id in h_data:
                    prompt_info = h_data[prompt_id]
                    status_info = prompt_info.get("status", {})
                    if status_info.get("status_str") == "error":
                        messages = status_info.get("messages", [])
                        raise ComfyUIError(f"ComfyUI execution error: {messages}", prompt_id=prompt_id)

                    outputs = prompt_info.get("outputs", {})
                    for node_id, node_output in outputs.items():
                        if "images" in node_output:
                            output_files.extend(node_output["images"])
                        if "videos" in node_output:
                            output_files.extend(node_output["videos"])
                        if "gifs" in node_output:
                            output_files.extend(node_output["gifs"])

                    if output_files or "outputs" in prompt_info:
                        logger.info(f"ComfyUI generation completed for prompt_id={prompt_id} in {int(elapsed)}s")
                        break
        except ComfyUIError:
            raise
        except Exception as e:
            logger.warning(f"Error checking ComfyUI history for {prompt_id}: {e}")

        # Check queue status if not yet in history
        is_in_queue = False
        queue_state = "waiting"
        try:
            q_resp = requests.get(f"{base_url}/queue", timeout=15)
            if q_resp.status_code == 200:
                q_data = q_resp.json()
                running_ids = [item[1] for item in q_data.get("queue_running", []) if len(item) > 1]
                pending_ids = [item[1] for item in q_data.get("queue_pending", []) if len(item) > 1]
                if prompt_id in running_ids:
                    is_in_queue = True
                    queue_state = "running (generating frames)"
                    last_active_time = time.time()
                elif prompt_id in pending_ids:
                    is_in_queue = True
                    queue_state = f"pending in queue (position {pending_ids.index(prompt_id) + 1}/{len(pending_ids)})"
                    last_active_time = time.time()
        except Exception as q_err:
            logger.debug(f"Error checking ComfyUI queue: {q_err}")

        if is_in_queue:
            last_active_time = time.time()

        if elapsed - (last_log_time - start_time) >= 30.0:
            last_log_time = time.time()
            logger.info(
                f"ComfyUI Wan 2.1 video: prompt_id={prompt_id}, state={queue_state}, "
                f"elapsed={int(elapsed)}s"
            )

        # Timeout only if prompt has disappeared from both queue and history for too long
        if not is_in_queue and (time.time() - last_active_time > max_inactivity_seconds):
            logger.error(
                f"ComfyUI prompt {prompt_id} disappeared from queue and did not appear in history for {int(max_inactivity_seconds)}s"
            )
            break

    target_dir = Path(save_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / f"comfyui_wan_{prompt_id}.mp4"

    if output_files:
        file_meta = output_files[0]
        filename = file_meta.get("filename", "")
        subfolder = file_meta.get("subfolder", "")
        file_type = file_meta.get("type", "output")

        view_url = f"{base_url}/view?filename={quote_plus(filename)}&subfolder={quote_plus(subfolder)}&type={quote_plus(file_type)}"
        logger.info(f"Fetching generated video from ComfyUI: {view_url}")
        try:
            v_resp = requests.get(view_url, timeout=120)
            v_resp.raise_for_status()
            with open(target_file, "wb") as f:
                f.write(v_resp.content)
            logger.info(f"Saved ComfyUI video to {target_file}")
            return str(target_file), actual_duration
        except Exception as e:
            logger.error(f"Failed to download video from {view_url}: {e}")
            raise ComfyUIError(f"Failed to download video from ComfyUI: {e}", prompt_id=prompt_id)

    raise ComfyUIError(f"ComfyUI did not produce output video for prompt_id={prompt_id}", prompt_id=prompt_id)
