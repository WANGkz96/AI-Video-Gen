import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.app.adapters.comfyui import ComfyUiWorkflowAdapter
from backend.app.services.provisioning import COMFY_LTX25_MODEL_NAMES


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
