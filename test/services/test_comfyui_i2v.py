import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.config import config
from app.models.schema import VideoAspect, VideoParams
from app.services import comfyui, material, task as tm


def test_video_params_comfyui_optional_defaults():
    params = VideoParams(video_subject="Teste")
    assert params.comfyui_keyframe_dir is None
    assert params.comfyui_prompt_template is None
    assert params.comfyui_negative_prompt is None

    custom = VideoParams(
        video_subject="Blurr",
        comfyui_keyframe_dir="/tmp/keyframes",
        comfyui_prompt_template="{term}, custom 3d",
        comfyui_negative_prompt="doodle, flat",
    )
    assert custom.comfyui_keyframe_dir == "/tmp/keyframes"
    assert custom.comfyui_prompt_template == "{term}, custom 3d"
    assert custom.comfyui_negative_prompt == "doodle, flat"


def test_build_minimax_t2v_workflow_structure():
    wf = comfyui.build_minimax_workflow(
        positive_prompt="blue parakeet on branch",
        negative_prompt="blurry, distorted",
        width=768,
        height=448,
        frame_count=90,
        steps=4,
        cfg=1.0,
        seed=123,
        fps=24,
    )
    assert "13" not in wf
    assert wf["6"]["class_type"] == "CLIPTextEncode"
    assert wf["6"]["inputs"] == {"text": "blue parakeet on branch", "clip": ["2", 0]}
    assert wf["8"]["class_type"] == "EmptyMiniMaxH3LatentAV"
    assert wf["8"]["inputs"] == {"width": 768, "height": 448, "length": 90}
    assert wf["9"]["inputs"]["positive"] == ["6", 0]
    assert wf["9"]["inputs"]["negative"] == ["7", 0]
    assert wf["9"]["inputs"]["latent_image"] == ["8", 0]


def test_build_minimax_i2v_workflow_structure():
    t2v = comfyui.build_minimax_workflow(
        positive_prompt="blue parakeet",
        negative_prompt="blurry",
        width=768,
        height=448,
        frame_count=90,
        steps=4,
        cfg=1.0,
        seed=123,
        fps=24,
    )
    i2v = comfyui.build_minimax_i2v_workflow(
        positive_prompt="blue parakeet",
        negative_prompt="blurry",
        width=768,
        height=448,
        frame_count=90,
        uploaded_image_name="cena1.jpg",
        steps=4,
        cfg=1.0,
        seed=123,
        fps=24,
    )

    assert "8" not in i2v
    assert i2v["13"] == {
        "class_type": "LoadImage",
        "inputs": {"image": "cena1.jpg"},
    }
    assert i2v["6"] == {
        "class_type": "MiniMaxH3ImageToVideo",
        "inputs": {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "prompt": "blue parakeet",
            "width": 768,
            "height": 448,
            "length": 90,
            "first_frame": ["13", 0],
        },
    }
    assert i2v["9"]["inputs"]["positive"] == ["6", 0]
    assert i2v["9"]["inputs"]["negative"] == ["7", 0]
    assert i2v["9"]["inputs"]["latent_image"] == ["6", 1]

    for node_id in ("1", "2", "3", "4", "5", "7", "10", "11", "12"):
        assert i2v[node_id] == t2v[node_id]

    clamped = comfyui.build_minimax_i2v_workflow(
        positive_prompt="p",
        negative_prompt="n",
        width=576,
        height=320,
        frame_count=2,
        uploaded_image_name="cena1.png",
    )
    assert clamped["6"]["inputs"]["length"] == 5


def test_upload_image_to_comfyui_success_and_errors(tmp_path, monkeypatch):
    img_path = tmp_path / "cena1.jpg"
    img_path.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")

    captured = {}

    def fake_post(url, files=None, data=None, timeout=None):
        filename, file_obj, mime_type = files["image"]
        captured["url"] = url
        captured["filename"] = filename
        captured["content"] = file_obj.read()
        captured["mime_type"] = mime_type
        captured["data"] = data
        captured["timeout"] = timeout
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"name": "cena1.jpg", "subfolder": "", "type": "input"},
        )

    monkeypatch.setattr(comfyui.requests, "post", fake_post)
    uploaded = comfyui._upload_image_to_comfyui("http://127.0.0.1:8188/", str(img_path))
    assert uploaded == "cena1.jpg"
    assert captured["url"] == "http://127.0.0.1:8188/upload/image"
    assert captured["filename"] == "cena1.jpg"
    assert captured["content"] == b"\xff\xd8\xff\xe0fake-jpeg"
    assert captured["data"] == {"overwrite": "true"}

    def fake_post_subfolder(url, files=None, data=None, timeout=None):
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"name": "cena2.png", "subfolder": "keyframes"},
        )

    monkeypatch.setattr(comfyui.requests, "post", fake_post_subfolder)
    assert (
        comfyui._upload_image_to_comfyui("http://127.0.0.1:8188", str(img_path))
        == "keyframes/cena2.png"
    )

    with pytest.raises(comfyui.ComfyUIError, match="not found"):
        comfyui._upload_image_to_comfyui(
            "http://127.0.0.1:8188", str(tmp_path / "missing.jpg")
        )

    def fake_post_empty_name(url, files=None, data=None, timeout=None):
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {})

    monkeypatch.setattr(comfyui.requests, "post", fake_post_empty_name)
    with pytest.raises(comfyui.ComfyUIError, match="filename"):
        comfyui._upload_image_to_comfyui("http://127.0.0.1:8188", str(img_path))


def _mock_comfyui_http(monkeypatch, submitted_workflows, upload_calls):
    prompt_id = "test-prompt-123"

    def fake_post(url, json=None, files=None, data=None, timeout=None):
        if url.endswith("/upload/image"):
            filename, file_obj, _mime = files["image"]
            file_obj.read()
            upload_calls.append({"url": url, "filename": filename, "data": data})
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"name": f"uploaded_{filename}", "subfolder": ""},
            )
        if url.endswith("/prompt"):
            submitted_workflows.append(json["prompt"])
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"prompt_id": prompt_id},
            )
        raise AssertionError(f"Unexpected POST url: {url}")

    def fake_get(url, timeout=None):
        if f"/history/{prompt_id}" in url:
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    prompt_id: {
                        "status": {"status_str": "success"},
                        "outputs": {
                            "12": {
                                "videos": [
                                    {
                                        "filename": "out.mp4",
                                        "subfolder": "",
                                        "type": "output",
                                    }
                                ]
                            }
                        },
                    }
                },
            )
        if "/view?" in url:
            return SimpleNamespace(
                raise_for_status=lambda: None,
                content=b"fake-mp4-bytes",
            )
        raise AssertionError(f"Unexpected GET url: {url}")

    monkeypatch.setattr(comfyui.requests, "post", fake_post)
    monkeypatch.setattr(comfyui.requests, "get", fake_get)
    monkeypatch.setattr(comfyui.time, "sleep", lambda _s: None)


def test_generate_video_minimax_i2v_t2v_and_prompt_overrides(tmp_path, monkeypatch):
    original_tpl = "{term}, caderno animado original"
    original_neg = "negative original"
    monkeypatch.setitem(config.app, "comfyui_base_url", "http://127.0.0.1:8188")
    monkeypatch.setitem(
        config.app,
        "comfyui_wan_model",
        "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    )
    monkeypatch.setitem(config.app, "comfyui_prompt_template", original_tpl)
    monkeypatch.setitem(config.app, "comfyui_negative_prompt", original_neg)

    keyframe = tmp_path / "cena1.png"
    keyframe.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    submitted = []
    uploads = []
    _mock_comfyui_http(monkeypatch, submitted, uploads)

    # 1) MiniMax + existing keyframe + overrides => I2V workflow & in-memory overrides
    out_path, _dur = comfyui.generate_video(
        search_term="blurr on branch",
        video_aspect=VideoAspect.landscape,
        duration=5,
        save_dir=str(tmp_path / "out1"),
        seed=77,
        first_frame_path=str(keyframe),
        prompt_template_override="{term}, 3D Pixar style",
        negative_prompt_override="notebook paper, doodle",
    )
    assert out_path and (tmp_path / "out1" / "comfyui_wan_test-prompt-123.mp4").is_file()
    assert len(uploads) == 1
    assert uploads[0]["filename"] == "cena1.png"
    wf_i2v = submitted[-1]
    assert "8" not in wf_i2v
    assert wf_i2v["13"] == {"class_type": "LoadImage", "inputs": {"image": "uploaded_cena1.png"}}
    assert wf_i2v["6"]["class_type"] == "MiniMaxH3ImageToVideo"
    assert wf_i2v["6"]["inputs"]["prompt"] == "blurr on branch, 3D Pixar style"
    assert wf_i2v["6"]["inputs"]["first_frame"] == ["13", 0]
    assert wf_i2v["7"]["inputs"]["text"] == "notebook paper, doodle"
    assert wf_i2v["9"]["inputs"]["positive"] == ["6", 0]
    assert wf_i2v["9"]["inputs"]["latent_image"] == ["6", 1]
    # Config must remain completely untouched
    assert config.app["comfyui_prompt_template"] == original_tpl
    assert config.app["comfyui_negative_prompt"] == original_neg

    # 2) MiniMax + None or missing first_frame_path => T2V fallback, no upload
    uploads.clear()
    comfyui.generate_video(
        search_term="caderno scene",
        video_aspect=VideoAspect.landscape,
        duration=5,
        save_dir=str(tmp_path / "out2"),
        seed=78,
        first_frame_path=str(tmp_path / "does_not_exist.jpg"),
    )
    assert uploads == []
    wf_t2v = submitted[-1]
    assert "13" not in wf_t2v
    assert wf_t2v["6"]["class_type"] == "CLIPTextEncode"
    assert wf_t2v["6"]["inputs"]["text"] == "caderno scene, caderno animado original"
    assert wf_t2v["7"]["inputs"]["text"] == original_neg
    assert wf_t2v["8"]["class_type"] == "EmptyMiniMaxH3LatentAV"
    assert wf_t2v["9"]["inputs"]["latent_image"] == ["8", 0]

    # 3) Wan 2.1 + existing first_frame_path => skips I2V upload and uses Wan T2V
    monkeypatch.setitem(config.app, "comfyui_wan_model", "wan2.1_t2v_1.3B_bf16.safetensors")
    uploads.clear()
    comfyui.generate_video(
        search_term="wan scene",
        video_aspect=VideoAspect.landscape,
        duration=5,
        save_dir=str(tmp_path / "out3"),
        seed=79,
        first_frame_path=str(keyframe),
    )
    assert uploads == []
    wf_wan = submitted[-1]
    assert wf_wan["16"]["class_type"] == "EmptyHunyuanLatentVideo"


def test_task_and_material_per_scene_keyframe_resolution_and_fallback(tmp_path, monkeypatch):
    kf_dir = tmp_path / "keyframes"
    kf_dir.mkdir()
    # Both .jpeg and .jpg for scene 1 -> .jpeg takes priority
    (kf_dir / "cena1.jpeg").write_bytes(b"1-jpeg")
    (kf_dir / "cena1.jpg").write_bytes(b"1-jpg")
    (kf_dir / "cena2.jpg").write_bytes(b"2-jpg")
    (kf_dir / "cena3.png").write_bytes(b"3-png")
    # cena4 intentionally missing -> fallback to None (T2V)
    (kf_dir / "cena5.webp").write_bytes(b"5-webp")

    out_dir = tmp_path / "materials"
    out_dir.mkdir()
    monkeypatch.setitem(config.app, "material_directory", str(out_dir))

    calls = []

    def fake_generate_video(
        *,
        search_term,
        video_aspect,
        duration,
        save_dir,
        seed=None,
        first_frame_path=None,
        prompt_template_override=None,
        negative_prompt_override=None,
    ):
        clip_path = out_dir / f"clip_{len(calls) + 1}.mp4"
        clip_path.write_bytes(b"mp4")
        calls.append(
            {
                "search_term": search_term,
                "first_frame_path": first_frame_path,
                "prompt_template_override": prompt_template_override,
                "negative_prompt_override": negative_prompt_override,
            }
        )
        return str(clip_path), 5

    monkeypatch.setattr(comfyui, "generate_video", fake_generate_video)
    monkeypatch.setattr(material, "_persist_material_sources", lambda *_args, **_kwargs: None)

    params = VideoParams(
        video_subject="Blurr",
        video_source="comfyui_wan",
        video_aspect=VideoAspect.landscape,
        video_clip_duration=5,
        comfyui_keyframe_dir=str(kf_dir),
        comfyui_prompt_template="{term}, custom style",
        comfyui_negative_prompt="no doodle",
    )

    with patch.object(tm, "_stage_progress_reporter", return_value=lambda _f: None):
        result = tm.get_video_materials(
            task_id="task-i2v-1",
            params=params,
            video_terms=["s1", "s2", "s3", "s4", "s5"],
            audio_duration=25,
        )

    assert len(result) == 5
    assert [c["first_frame_path"] for c in calls] == [
        str(kf_dir / "cena1.jpeg"),
        str(kf_dir / "cena2.jpg"),
        str(kf_dir / "cena3.png"),
        None,
        str(kf_dir / "cena5.webp"),
    ]
    assert all(c["prompt_template_override"] == "{term}, custom style" for c in calls)
    assert all(c["negative_prompt_override"] == "no doodle" for c in calls)

    # Default VideoParams (all 3 fields None) -> backward-compatible None forwarding
    calls.clear()
    default_params = VideoParams(
        video_subject="Caderno",
        video_source="comfyui_wan",
        video_aspect=VideoAspect.landscape,
        video_clip_duration=5,
    )
    with patch.object(tm, "_stage_progress_reporter", return_value=lambda _f: None):
        result_default = tm.get_video_materials(
            task_id="task-t2v-1",
            params=default_params,
            video_terms=["a1", "a2"],
            audio_duration=10,
        )

    assert len(result_default) == 2
    assert calls == [
        {
            "search_term": "a1",
            "first_frame_path": None,
            "prompt_template_override": None,
            "negative_prompt_override": None,
        },
        {
            "search_term": "a2",
            "first_frame_path": None,
            "prompt_template_override": None,
            "negative_prompt_override": None,
        },
    ]
