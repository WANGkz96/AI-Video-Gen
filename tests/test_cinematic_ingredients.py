import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
import wave
import io
import math
import struct

import pytest

from backend.app.adapters.comfyui import ComfyUiWorkflowAdapter, resolve_cinematic_mode
from backend.app.services.provisioning import COMFY_LTX25_MODEL_NAMES


def test_speaker_binding_rejects_a_voice_assigned_to_an_absent_character_and_preserves_legacy():
    assert resolve_cinematic_mode(None, None) is None
    assert resolve_cinematic_mode('a2v', None) == 'a2v'
    with pytest.raises(ValueError, match='speaker binding'):
        resolve_cinematic_mode('a2v', {'visibleSpeakers': ['listener'], 'onCameraSpeakers': ['host'],
            'timeline': [{'speakerId': 'host', 'onCamera': True}]})


@pytest.mark.parametrize("ingredients", [False, True])
@pytest.mark.parametrize("canvas,expected", [((576, 1024), (576, 1024)), ((720, 1280), (704, 1280))])
def test_i2v_optional_ingredients_keeps_silent_audio_and_uses_requested_canvas(tmp_path, ingredients, canvas, expected):
    adapter = object.__new__(ComfyUiWorkflowAdapter)
    adapter._settings = SimpleNamespace(ltx_model_root=tmp_path)
    weights = tmp_path / "models" / "loras" / COMFY_LTX25_MODEL_NAMES["ingredients"]
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"fixture")
    adapter._resolve_seed = lambda request: 10
    adapter._build_output_prefix = lambda request: "fixture"
    adapter._upload_image = AsyncMock(return_value={"loadImageValue": "reference.png"})
    request = SimpleNamespace(segmentId="shot", cinematicMode="i2v", ingredientPath=tmp_path / "sheet.png" if ingredients else None,
        width=canvas[0], height=canvas[1], durationSec=7.15, firstFrameStrength=0.7,
        resolvedPrompt="A book opens", prompt="A book opens", ingredientDescription="The book",
        model_copy=lambda update: SimpleNamespace(**update))
    graph, kind, _, debug = asyncio.run(adapter._build_cinematic_prompt(None, request))
    assert graph["340:330"]["inputs"]["value"] == expected[0]
    assert graph["340:324"]["inputs"]["value"] == expected[1]
    assert graph["340:326"]["inputs"]["audio_latent"] == ["empty_audio", 0]
    assert "276" not in graph
    assert graph["length_from_duration"]["inputs"]["value"] % 8 == 1
    assert (debug["width"], debug["height"]) == expected
    if ingredients:
        assert graph["340:315"]["inputs"]["model"] == ["ingredients_lora", 0]
        assert graph["340:295"]["inputs"]["samples"] == ["ingredients_crop", 2]
        assert graph["ingredients_repeat"]["inputs"]["amount"] == graph["length_from_duration"]["inputs"]["value"]
    else:
        assert "ingredients_lora" not in graph


@pytest.mark.parametrize("on_camera", [True, False])
def test_public_speech_routes_group_and_listeners_to_distinct_graphs(tmp_path, on_camera):
    adapter = object.__new__(ComfyUiWorkflowAdapter)
    adapter._api_url = 'http://comfy.test'
    adapter._settings = SimpleNamespace(ltx_model_root=tmp_path)
    weights = tmp_path / "models" / "loras" / COMFY_LTX25_MODEL_NAMES["ingredients"]
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"fixture")
    adapter._resolve_seed = lambda request: 10
    adapter._build_output_prefix = lambda request: "fixture"
    adapter._upload_image = AsyncMock(return_value={"loadImageValue": "reference.png"})
    audio = tmp_path / "speech.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(b"\x00\x00" * 24000)
    route = {"visibleSpeakers": ["host", "a", "b", "c", "d"] if on_camera else ["a", "b", "c", "d"],
             "onCameraSpeakers": ["host"] if on_camera else [],
             "timeline": [{"speakerId": "host", "speakerName": "Professor", "startSec": 0, "endSec": 8, "onCamera": on_camera}]}
    request = SimpleNamespace(segmentId="public-speech", jobId="test", cinematicMode="a2v", speechRouting=route,
        ingredientPath=tmp_path / "sheet.png", audioPath=audio, width=1024, height=576, durationSec=8,
        firstFrameStrength=.7, resolvedPrompt="A professor addresses an audience.", prompt="", ingredientDescription="Professor",
        model_copy=lambda update: SimpleNamespace(**update))
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"name": "speech.wav"})
    client = SimpleNamespace(post=AsyncMock(return_value=response))
    graph, kind, _, _ = asyncio.run(adapter._build_cinematic_prompt(client, request))
    assert kind == ("cinematic_ltx25_a2v" if on_camera else "cinematic_ltx25_i2v")
    assert "Professor" in graph["340:306"]["inputs"]["text"]
    if on_camera:
        assert graph["276"]["inputs"]["audio"] == "speech.wav"
        client.post.assert_called_once()
    else:
        assert "276" not in graph
        assert graph["340:326"]["inputs"]["audio_latent"] == ["empty_audio", 0]
        client.post.assert_not_called()


def test_mixed_shot_mutes_only_offscreen_voice_in_ltx_guidance_and_preserves_master(tmp_path):
    adapter = object.__new__(ComfyUiWorkflowAdapter)
    adapter._api_url = "http://comfy.test"
    adapter._settings = SimpleNamespace(ltx_model_root=tmp_path)
    weights = tmp_path / "models" / "loras" / COMFY_LTX25_MODEL_NAMES["ingredients"]
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"fixture")
    adapter._resolve_seed = lambda request: 10
    adapter._build_output_prefix = lambda request: "fixture"
    adapter._upload_image = AsyncMock(return_value={"loadImageValue": "reference.png"})
    audio = tmp_path / "speech.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(b"".join(struct.pack('<h', int(10000 * math.sin(i * 2 * math.pi * 440 / 24000))) for i in range(48000)))
    master = audio.read_bytes()
    route = {"visibleSpeakers": ["a", "listener"], "onCameraSpeakers": ["a"], "timeline": [
        {"speakerId": "outside", "speakerName": "Outside", "startSec": 0, "endSec": 1, "onCamera": False},
        {"speakerId": "a", "speakerName": "A", "startSec": 1, "endSec": 2, "onCamera": True}]}
    request = SimpleNamespace(segmentId="mixed", jobId="test", cinematicMode="a2v", speechRouting=route,
        ingredientPath=tmp_path / "sheet.png", audioPath=audio, width=1024, height=576, durationSec=2,
        firstFrameStrength=.7, resolvedPrompt="A listens then answers", prompt="", ingredientDescription="A and listener",
        model_copy=lambda update: SimpleNamespace(**update))
    uploaded = []
    async def upload(*args, **kwargs):
        uploaded.append(kwargs['files']['image'][1].read())
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {'name': 'guidance.wav'})
    asyncio.run(adapter._build_cinematic_prompt(SimpleNamespace(post=upload), request))
    with wave.open(io.BytesIO(uploaded[0]), 'rb') as wav:
        samples = struct.unpack('<' + 'h' * wav.getnframes(), wav.readframes(wav.getnframes()))
    assert all(sample == 0 for sample in samples[:24000])
    assert any(sample != 0 for sample in samples[24100:47000])
    assert audio.read_bytes() == master
