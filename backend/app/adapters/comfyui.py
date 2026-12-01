from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
import math
import os
import secrets
import shutil
import subprocess
import tempfile
import time
import uuid
from copy import deepcopy
from pathlib import Path
from urllib.parse import urlencode

import httpx

from backend.app.adapters.base import AdapterUnavailableError, BaseGeneratorAdapter
from backend.app.config import REPO_ROOT, Settings
from backend.app.models import AdapterInfo, GenerationArtifact, SegmentGenerationRequest
from backend.app.services.provisioning import COMFY_LTX25_MODEL_NAMES, missing_comfy_ltx25_model_files


# Keep the official LTX workflow's negative conditioning unless explicitly enabled.
_USE_PIPELINE_NEGATIVE_PROMPT = False


def resolve_cinematic_mode(mode, routing):
    if not routing:
        return mode
    visible = set(routing.get("visibleSpeakers", []))
    timeline = routing.get("timeline", [])
    on_camera = {turn["speakerId"] for turn in timeline if turn["speakerId"] in visible}
    if any(bool(turn.get("onCamera")) != (turn["speakerId"] in visible) for turn in timeline):
        raise ValueError("Invalid on-camera speaker binding.")
    if on_camera != set(routing.get("onCameraSpeakers", [])):
        raise ValueError("On-camera speakers disagree with the dialogue timeline.")
    return "a2v" if on_camera else "i2v"


_T2V_PLACEHOLDER_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAgAAAQABAAD//gAQTGF2YzYyLjE5LjEwMAD/2wBDAAgEBAQEBAUFBQUFBQYGBgYGBgYGBgYGBgYHBwcICAgHBwcGBgcHCAgICAkJCQgICAgJCQoKCgwMCwsODg4RERT/xABLAAEBAAAAAAAAAAAAAAAAAAAACAEBAAAAAAAAAAAAAAAAAAAAABABAAAAAAAAAAAAAAAAAAAAABEBAAAAAAAAAAAAAAAAAAAAAP/AABEIAEAAQAMBIgACEQADEQD/2gAMAwEAAhEDEQA/AJ/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAB//9k="
)


class ComfyUiWorkflowAdapter(BaseGeneratorAdapter):
    """Run the production LTX 2.5 ComfyUI workflow through ComfyUI's HTTP API."""

    key = "comfyui-ltx25"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._api_url = settings.generator_api_url.rstrip("/")
        self._workflow_cache: dict[Path, tuple[int, dict[str, dict]]] = {}
        self._http_timeout_sec = self._env_float("COMFYUI_HTTP_TIMEOUT_SEC", 120.0, minimum=1.0)
        self._history_request_timeout_sec = self._env_float(
            "COMFYUI_HISTORY_REQUEST_TIMEOUT_SEC",
            30.0,
            minimum=1.0,
        )
        self._output_download_timeout_sec = self._env_float(
            "COMFYUI_OUTPUT_DOWNLOAD_TIMEOUT_SEC",
            600.0,
            minimum=1.0,
        )

    @staticmethod
    def _env_float(name: str, fallback: float, *, minimum: float) -> float:
        try:
            value = float(os.getenv(name, str(fallback)))
        except (TypeError, ValueError):
            value = fallback
        return max(minimum, value)

    @staticmethod
    def _timeout(seconds: float, *, connect_cap: float = 30.0) -> httpx.Timeout:
        return httpx.Timeout(seconds, connect=max(1.0, min(connect_cap, seconds)))

    def info(self) -> AdapterInfo:
        missing = [
            path.as_posix()
            for path in [self._settings.comfyui_t2v_workflow, self._settings.comfyui_i2v_workflow]
            if not path.is_file()
        ]
        missing_models = [path.as_posix() for path in missing_comfy_ltx25_model_files(self._settings)]
        comfy_error = self._check_comfyui()
        available = not missing and not missing_models and comfy_error is None
        notes = None
        if missing:
            notes = "Missing ComfyUI workflow blueprint(s): " + ", ".join(missing)
        elif missing_models:
            notes = "Missing required ComfyUI model file(s): " + ", ".join(missing_models)
        elif comfy_error:
            notes = comfy_error

        return AdapterInfo(
            key=self.key,
            label="ComfyUI LTX 2.5",
            description=(
                "Production backend that executes the official ComfyUI LTX 2.5 "
                "text/image-to-video workflow through the local ComfyUI API."
            ),
            status="ready",
            available=available,
            supportsBatch=True,
            supportsDirect=True,
            requiresRemote=True,
            requiresDownload=bool(missing_models),
            modelId="ComfyUI workflow: video_ltx2_5_i2v / video_ltx2_5_t2v",
            localPath=self._settings.comfyui_t2v_workflow.parent.as_posix(),
            minimumVramGb=32,
            notes=notes,
        )

    def release(self) -> None:
        """Ask ComfyUI to unload resident LTX models before another GPU backend runs."""
        try:
            response = httpx.post(
                f"{self._api_url}/free",
                json={"unload_models": True, "free_memory": True},
                timeout=self._timeout(30.0),
            )
            response.raise_for_status()
        except Exception:
            # Releasing cached models is best-effort during shutdown. The explicit
            # transition before LongCat is logged by JobService and LongCat still
            # reports a useful generation error if memory could not be reclaimed.
            return

    async def generate_segment(self, request: SegmentGenerationRequest) -> GenerationArtifact:
        request.outputPath.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=self._timeout(self._http_timeout_sec)) as client:
            prompt, workflow_kind, uploaded_image, debug = await self._build_prompt(client, request)
            if request.cinematicMode:
                request.outputPath.with_suffix(".comfy-prompt.json").write_text(
                    json.dumps(prompt, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            prompt_id = await self._queue_prompt(client, prompt)
            history = await self._wait_for_history(client, prompt_id)
            output_info = self._extract_video_output(history)
            await self._download_output(client, output_info, request.outputPath)

        if not request.cinematicMode and (self._settings.comfyui_normalize_output or self._settings.comfyui_strip_audio):
            await asyncio.to_thread(self._postprocess_output, request.outputPath, request, debug)

        debug.update(
            {
                "apiUrl": self._api_url,
                "promptId": prompt_id,
                "workflowKind": workflow_kind,
                "uploadedImage": uploaded_image,
                "comfyOutput": output_info,
                "elapsedSec": round(time.perf_counter() - started, 3),
            }
        )
        return GenerationArtifact(
            modelName=self.key,
            modelVersion=workflow_kind,
            outputPath=request.outputPath,
            debug=debug,
        )

    def build_workflow_payload(self, request: SegmentGenerationRequest) -> dict:
        return {
            "meta": {
                "jobId": request.jobId,
                "segmentId": request.segmentId,
                "backend": request.backend,
            },
            "inputs": {
                "prompt": request.resolvedPrompt,
                "negative_prompt": (
                    request.resolvedNegativePrompt or request.negativePrompt
                    if _USE_PIPELINE_NEGATIVE_PROMPT
                    else None
                ),
                "negative_prompt_source": (
                    "pipeline" if _USE_PIPELINE_NEGATIVE_PROMPT else "workflow_default"
                ),
                "duration_sec": request.durationSec,
                "width": request.width,
                "height": request.height,
                "fps": request.fps,
                "image": request.imagePath.as_posix() if request.imagePath else None,
                "timeline": request.timeline,
            },
            "backend_params": request.backendParams,
        }

    def _check_comfyui(self) -> str | None:
        try:
            response = httpx.get(f"{self._api_url}/system_stats", timeout=2.0)
            response.raise_for_status()
        except Exception as exc:
            return f"ComfyUI API is unavailable at {self._api_url}: {exc}"
        return None

    async def _build_prompt(
        self,
        client: httpx.AsyncClient,
        request: SegmentGenerationRequest,
    ) -> tuple[dict[str, dict], str, dict[str, object] | None, dict[str, object]]:
        if request.cinematicMode:
            return await self._build_cinematic_prompt(client, request)
        use_i2v = bool(request.imagePath and request.imagePath.is_file())
        workflow_path = (
            self._settings.comfyui_i2v_workflow if use_i2v else self._settings.comfyui_t2v_workflow
        )
        workflow_kind = "video_ltx2_5_i2v" if use_i2v else "video_ltx2_5_t2v"
        prompt = deepcopy(await self._load_api_workflow(client, workflow_path))
        seed = self._resolve_seed(request)
        output_prefix = self._build_output_prefix(request)

        self._set_prompt_text(prompt, request.resolvedPrompt or request.prompt)
        if _USE_PIPELINE_NEGATIVE_PROMPT:
            self._set_negative_prompt(prompt, request.resolvedNegativePrompt or request.negativePrompt)
        self._set_primitive_number(
            prompt,
            ("Duration", "duration in seconds", "duration in seconds (determines frames #)"),
            request.durationSec,
        )
        resolution = self._set_ltx25_resolution(
            prompt,
            width=int(request.backendParams.get("pipelineWidth") or request.width),
            height=int(request.backendParams.get("pipelineHeight") or request.height),
        )
        self._set_ltx25_audio_batch_size(prompt)
        self._set_image_mode(prompt, use_i2v=use_i2v)
        self._disable_prompt_enhancer(prompt)
        self._set_ltx25_model_files(prompt)
        self._set_noise_seed(prompt, seed)
        self._add_save_video_node(prompt, output_prefix)

        uploaded_image = None
        image_wiring = None
        if use_i2v:
            assert request.imagePath is not None
            uploaded_image = await self._upload_image(client, request)
            image_wiring = self._wire_uploaded_image(prompt, uploaded_image["loadImageValue"])
        elif any(
            node.get("class_type") == "LoadImage"
            and not str((node.get("inputs") or {}).get("image") or "").strip()
            for node in prompt.values()
        ):
            # The converted joint LTX 2.5 T2V/I2V graph still evaluates its
            # LoadImage dependency before the bypass selector.  Leaving that
            # node empty makes ComfyUI try to open its input directory.  Feed
            # it a harmless 64x64 RGB frame while keeping bypass_i2v=true;
            # the placeholder is evaluated but cannot condition the T2V path.
            uploaded_image = await self._upload_t2v_placeholder(client, request)
            image_wiring = self._wire_uploaded_image(prompt, uploaded_image["loadImageValue"])
            image_wiring["t2vPlaceholder"] = True

        debug = {
            "workflowPath": workflow_path.as_posix(),
            "workflowKind": workflow_kind,
            "seed": seed,
            "outputPrefix": output_prefix,
            "requested": {
                "width": request.width,
                "height": request.height,
                "fps": request.fps,
                "durationSec": request.durationSec,
            },
            "injectedControls": self._collect_injected_controls(prompt),
            "resolutionSelector": resolution,
            "imageWiring": image_wiring,
            "payload": self.build_workflow_payload(request),
        }
        return prompt, workflow_kind, uploaded_image, debug

    async def _build_cinematic_prompt(self, client, request):
        mode = request.cinematicMode
        routing = getattr(request, "speechRouting", None)
        mode = resolve_cinematic_mode(mode, routing)
        workflow_path = Path(__file__).with_name("workflows") / f"cinematic-{mode}.json"
        graph = json.loads(workflow_path.read_text(encoding="utf-8"))
        if mode == "i2v" and request.ingredientPath:
            ingredient_graph = json.loads(workflow_path.with_name("cinematic-a2v.json").read_text(encoding="utf-8"))
            graph.update({key: value for key, value in ingredient_graph.items() if key.startswith("ingredients_")})
            for node in ("340:315", "340:295"):
                graph[node] = ingredient_graph[node]
            graph["340:326"]["inputs"]["video_latent"] = ["ingredients_guide", 2]
        # The two-stage latent workflow requires both sides divisible by 64.
        width = max(64, round(request.width / 64) * 64)
        height = max(64, round(request.height / 64) * 64)
        graph["340:330"]["inputs"]["value"] = width
        graph["340:324"]["inputs"]["value"] = height
        seed = self._resolve_seed(request)
        frames = math.ceil(request.durationSec * 24 / 8) * 8 + 1
        guidance_duration = (frames - 1) / 24
        image = await self._upload_image(client, request)
        graph["269"]["inputs"]["image"] = image["loadImageValue"]
        graph["length_from_duration"]["inputs"]["value"] = frames
        graph["clip_duration"]["inputs"]["value"] = guidance_duration
        graph["340:325"]["inputs"]["strength"] = request.firstFrameStrength
        graph["341"]["inputs"]["filename_prefix"] = self._build_output_prefix(request)
        for node_id in ("340:285", "340:286"):
            graph[node_id]["inputs"]["noise_seed"] = seed
        prompt = request.resolvedPrompt or request.prompt
        if routing:
            timeline = "; ".join(
                f"{turn['startSec']:.2f}-{turn['endSec']:.2f}s: {turn.get('speakerName', turn['speakerId'])} "
                + ("speaks on camera; ONLY this character moves their lips" if turn.get("onCamera")
                   else "speaks OFF SCREEN; all visible listeners keep their lips closed")
                for turn in routing.get("timeline", [])
            )
            prompt += f"\nSpeaker binding: {timeline}. Silent visible characters react with eyes, brows and posture, lips closed."
            if mode == "i2v":
                prompt += " No visible dialogue or singing. Natural silent listening and action."
        if request.ingredientPath:
            if not (self._settings.ltx_model_root / "models" / "loras" / graph["ingredients_lora"]["inputs"]["lora_name"]).is_file():
                raise AdapterUnavailableError("LTX Ingredients weights are missing. Provision the Ingredients adapter for this batch.")
            sheet = await self._upload_image(client, request.model_copy(update={
                "imagePath": request.ingredientPath, "imageMimeType": None,
                "segmentId": f"{request.segmentId}_ingredients",
            }))
            graph["ingredients_image"]["inputs"]["image"] = sheet["loadImageValue"]
            graph["ingredients_repeat"]["inputs"]["amount"] = frames
            prompt = f"Reference sheet: {request.ingredientDescription}. Generated video: {prompt}"
        if mode == "a2v":
            if not request.audioPath or not request.ingredientPath:
                raise ValueError(f"Missing audio or Ingredients for shot {request.segmentId}.")
            with tempfile.TemporaryDirectory() as folder:
                wav = Path(folder) / "guidance.wav"
                # Off-screen lines stay in the final master, but must never
                # drive a visible listener's mouth in a mixed dialogue shot.
                off_screen = [turn for turn in (routing or {}).get("timeline", []) if not turn.get("onCamera")]
                audio_filter = "apad"
                if off_screen:
                    intervals = "+".join(f"between(t,{turn['startSec']:.6f},{turn['endSec']:.6f})" for turn in off_screen)
                    audio_filter = f"aeval='val(0)*(1-min(1,{intervals}))',apad"
                await asyncio.to_thread(subprocess.run, [
                    "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(request.audioPath),
                    "-af", audio_filter, "-t", str(guidance_duration), "-ar", "24000",
                    "-ac", "1", "-c:a", "pcm_s16le", str(wav),
                ], check=True, capture_output=True)
                filename = self._safe_filename(f"aivg_{request.jobId}_{request.segmentId}_speech.wav")
                with wav.open("rb") as file:
                    response = await client.post(f"{self._api_url}/upload/image",
                        data={"type": "input", "overwrite": "true"},
                        files={"image": (filename, file, "audio/wav")})
                response.raise_for_status()
                payload = response.json()
            graph["276"]["inputs"]["audio"] = "/".join(filter(None, [payload.get("subfolder"), payload["name"]]))
        else:
            graph["empty_audio"]["inputs"]["frames_number"] = frames
        graph["340:306"]["inputs"]["text"] = prompt
        workflow_kind = f"cinematic_ltx25_{mode}"
        return graph, workflow_kind, image, {
            "workflowPath": workflow_path.as_posix(), "seed": seed,
            "frames": frames, "generationDurationSec": guidance_duration,
            "timelineDurationSec": request.durationSec, "width": width, "height": height, "fps": 24,
            **({"speechRouting": routing} if routing else {}),
        }

    async def _load_api_workflow(
        self,
        client: httpx.AsyncClient,
        workflow_path: Path,
    ) -> dict[str, dict]:
        if not workflow_path.is_file():
            raise AdapterUnavailableError(f"ComfyUI workflow file does not exist: {workflow_path}")

        mtime_ns = workflow_path.stat().st_mtime_ns
        cached = self._workflow_cache.get(workflow_path)
        if cached and cached[0] == mtime_ns:
            return cached[1]

        workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
        response = await client.post(f"{self._api_url}/workflow/convert", json=workflow)
        if response.status_code == 404:
            raise AdapterUnavailableError(
                "ComfyUI /workflow/convert endpoint is unavailable. Install or enable "
                "comfyui-workflow-to-api-converter-endpoint in the ComfyUI template."
            )
        response.raise_for_status()
        api_workflow = response.json()
        if not isinstance(api_workflow, dict):
            raise AdapterUnavailableError(f"Unexpected workflow conversion response for {workflow_path}")
        self._restore_resolution_selector_widgets(workflow, api_workflow)
        self._workflow_cache[workflow_path] = (mtime_ns, api_workflow)
        return api_workflow

    @staticmethod
    def _restore_resolution_selector_widgets(workflow: dict, api_workflow: dict[str, dict]) -> None:
        """The pinned converter does not always map ComfyUI V3 node widgets."""
        for node in workflow.get("nodes", []):
            if node.get("type") != "ResolutionSelector":
                continue
            converted = api_workflow.get(str(node.get("id")))
            values = node.get("widgets_values") or []
            if not converted or converted.get("class_type") != "ResolutionSelector" or len(values) < 3:
                raise AdapterUnavailableError("Could not convert the official LTX 2.5 ResolutionSelector.")
            inputs = converted.setdefault("inputs", {})
            inputs.setdefault("aspect_ratio", values[0])
            inputs.setdefault("megapixels", values[1])
            inputs.setdefault("multiple", values[2])

    async def _upload_image(
        self,
        client: httpx.AsyncClient,
        request: SegmentGenerationRequest,
    ) -> dict[str, object]:
        image_path = request.imagePath
        if not image_path or not image_path.is_file():
            raise FileNotFoundError(f"Missing first-frame image for I2V segment {request.segmentId}.")
        suffix = image_path.suffix or ".png"
        filename = f"aivg_{request.jobId}_{request.segmentId}_c{int(request.backendParams.get('candidateIndex', 1)):02d}{suffix}"
        filename = self._safe_filename(filename)
        mime_type = request.imageMimeType or mimetypes.guess_type(filename)[0] or "image/png"

        with image_path.open("rb") as file:
            response = await client.post(
                f"{self._api_url}/upload/image",
                data={"type": "input", "overwrite": "true"},
                files={"image": (filename, file, mime_type)},
            )
        response.raise_for_status()
        payload = response.json()
        name = str(payload.get("name") or filename)
        subfolder = str(payload.get("subfolder") or "")
        load_image_value = f"{subfolder}/{name}" if subfolder else name
        return {
            "sourcePath": image_path.as_posix(),
            "name": name,
            "subfolder": subfolder,
            "type": payload.get("type"),
            "loadImageValue": load_image_value,
        }

    async def _upload_t2v_placeholder(
        self,
        client: httpx.AsyncClient,
        request: SegmentGenerationRequest,
    ) -> dict[str, object]:
        filename = self._safe_filename(
            f"aivg_{request.jobId}_{request.segmentId}_t2v_placeholder.jpg"
        )
        response = await client.post(
            f"{self._api_url}/upload/image",
            data={"type": "input", "overwrite": "true"},
            files={"image": (filename, _T2V_PLACEHOLDER_JPEG, "image/jpeg")},
        )
        response.raise_for_status()
        payload = response.json()
        name = str(payload.get("name") or filename)
        subfolder = str(payload.get("subfolder") or "")
        load_image_value = f"{subfolder}/{name}" if subfolder else name
        return {
            "sourcePath": None,
            "name": name,
            "subfolder": subfolder,
            "type": payload.get("type"),
            "loadImageValue": load_image_value,
            "t2vPlaceholder": True,
        }

    async def _queue_prompt(self, client: httpx.AsyncClient, prompt: dict[str, dict]) -> str:
        response = await client.post(
            f"{self._api_url}/prompt",
            json={"prompt": prompt, "client_id": f"ai-video-gen-{uuid.uuid4()}"},
        )
        if response.status_code >= 400:
            raise AdapterUnavailableError(f"ComfyUI rejected prompt: {response.text}")
        payload = response.json()
        prompt_id = payload.get("prompt_id")
        if not prompt_id:
            raise AdapterUnavailableError(f"ComfyUI did not return prompt_id: {payload}")
        return str(prompt_id)

    async def _wait_for_history(
        self,
        client: httpx.AsyncClient,
        prompt_id: str,
    ) -> dict:
        timeout_sec = float(os.getenv("COMFYUI_POLL_TIMEOUT_SEC", "7200"))
        poll_sec = max(0.25, float(os.getenv("COMFYUI_POLL_SEC", "2")))
        deadline = time.monotonic() + timeout_sec
        last_payload: dict | None = None
        unavailable_since: float | None = None
        unavailable_timeout = self._env_float("COMFYUI_UNAVAILABLE_TIMEOUT_SEC", 60.0, minimum=1.0)

        while time.monotonic() < deadline:
            try:
                response = await client.get(
                    f"{self._api_url}/history/{prompt_id}",
                    timeout=self._timeout(self._history_request_timeout_sec, connect_cap=10.0),
                )
                response.raise_for_status()
            except httpx.HTTPError as exc:
                last_payload = {"pollError": str(exc)}
                if unavailable_since is None:
                    unavailable_since = time.monotonic()
                if time.monotonic() - unavailable_since >= unavailable_timeout:
                    raise AdapterUnavailableError(
                        f"ComfyUI became unavailable while waiting for prompt {prompt_id}; "
                        "preserve completed artifacts and retry unfinished work on a healthy process."
                    ) from exc
                await asyncio.sleep(poll_sec)
                continue
            unavailable_since = None
            payload = response.json()
            if isinstance(payload, dict) and prompt_id in payload:
                history = payload[prompt_id]
                status = history.get("status") or {}
                if status.get("status_str") == "error" or status.get("completed") is False:
                    messages = status.get("messages") or []
                    raise AdapterUnavailableError(
                        f"ComfyUI prompt {prompt_id} failed: {json.dumps(messages, ensure_ascii=False)}"
                    )
                return history
            last_payload = payload if isinstance(payload, dict) else None
            await asyncio.sleep(poll_sec)

        raise TimeoutError(f"Timed out waiting for ComfyUI prompt {prompt_id}: {last_payload}")

    def _extract_video_output(self, history: dict) -> dict[str, str]:
        outputs = history.get("outputs") or {}
        for node_output in outputs.values():
            for item in node_output.get("images") or []:
                filename = str(item.get("filename") or "")
                if filename.lower().endswith((".mp4", ".mov", ".webm", ".mkv")):
                    return {
                        "filename": filename,
                        "subfolder": str(item.get("subfolder") or ""),
                        "type": str(item.get("type") or "output"),
                    }
            for item in node_output.get("videos") or []:
                filename = str(item.get("filename") or "")
                if filename:
                    return {
                        "filename": filename,
                        "subfolder": str(item.get("subfolder") or ""),
                        "type": str(item.get("type") or "output"),
                    }
        raise FileNotFoundError(f"ComfyUI history did not contain a video output: {history.keys()}")

    async def _download_output(
        self,
        client: httpx.AsyncClient,
        output_info: dict[str, str],
        output_path: Path,
    ) -> None:
        query = urlencode(output_info)
        response = await client.get(
            f"{self._api_url}/view?{query}",
            timeout=self._timeout(self._output_download_timeout_sec),
        )
        response.raise_for_status()
        tmp_path = output_path.with_suffix(f".download{output_path.suffix}")
        tmp_path.write_bytes(response.content)
        tmp_path.replace(output_path)

    def _set_prompt_text(self, prompt: dict[str, dict], text: str) -> None:
        found = False
        for node in prompt.values():
            if node.get("class_type") == "PrimitiveStringMultiline":
                title = str((node.get("_meta") or {}).get("title") or "").strip().lower()
                if title in {"prompt", "prompt (positive)"}:
                    node.setdefault("inputs", {})["value"] = text
                    found = True
        if not found:
            raise AdapterUnavailableError("ComfyUI workflow does not expose a Prompt node.")

    def _set_negative_prompt(self, prompt: dict[str, dict], text: str) -> None:
        if not text:
            return
        for node in prompt.values():
            title = str((node.get("_meta") or {}).get("title") or "").strip().lower()
            if node.get("class_type") == "PrimitiveStringMultiline" and title in {
                "negative prompt",
                "prompt (negative)",
            }:
                node.setdefault("inputs", {})["value"] = text
            if node.get("class_type") == "CLIPTextEncode":
                inputs = node.setdefault("inputs", {})
                if isinstance(inputs.get("text"), str):
                    inputs["text"] = text

    def _set_primitive_number(
        self,
        prompt: dict[str, dict],
        titles: tuple[str, ...],
        value: float | int,
    ) -> None:
        found = False
        expected_titles = {title.strip().lower() for title in titles}
        for node in prompt.values():
            if node.get("class_type") not in {"PrimitiveInt", "PrimitiveFloat"}:
                continue
            title = str((node.get("_meta") or {}).get("title") or "").strip().lower()
            if title in expected_titles:
                node.setdefault("inputs", {})["value"] = (
                    int(round(value)) if node.get("class_type") == "PrimitiveInt" else float(value)
                )
                found = True
        if not found:
            raise AdapterUnavailableError(
                "ComfyUI workflow does not expose a numeric control for: " + ", ".join(titles)
            )

    def _set_image_mode(self, prompt: dict[str, dict], *, use_i2v: bool) -> None:
        found = False
        for node in prompt.values():
            if node.get("class_type") != "PrimitiveBoolean":
                continue
            title = str((node.get("_meta") or {}).get("title") or "").lower()
            if "switch to text to video" in title:
                node.setdefault("inputs", {})["value"] = not use_i2v
                found = True
        if use_i2v and not found:
            raise AdapterUnavailableError("Official LTX 2.5 workflow does not expose its image/text mode switch.")

    @staticmethod
    def _ltx25_aspect_ratio(width: int, height: int) -> str:
        if width <= 0 or height <= 0:
            raise AdapterUnavailableError("LTX 2.5 needs positive pipeline width and height.")
        options = {
            "1:1 (Square)": 1.0,
            "2:3 (Portrait Photo)": 2 / 3,
            "3:2 (Photo)": 3 / 2,
            "3:4 (Portrait Standard)": 3 / 4,
            "4:3 (Standard)": 4 / 3,
            "9:16 (Portrait Widescreen)": 9 / 16,
            "16:9 (Widescreen)": 16 / 9,
            "21:9 (Ultrawide)": 21 / 9,
        }
        ratio = width / height
        return min(options, key=lambda name: abs(math.log(ratio / options[name])))

    def _set_ltx25_resolution(self, prompt: dict[str, dict], *, width: int, height: int) -> dict[str, object]:
        aspect_ratio = self._ltx25_aspect_ratio(width, height)
        megapixels = self._env_float("LTX25_MEGAPIXELS", 0.9, minimum=0.1)
        if megapixels > 16.0:
            raise AdapterUnavailableError("LTX25_MEGAPIXELS must be at most 16.0.")
        for node in prompt.values():
            if node.get("class_type") != "ResolutionSelector":
                continue
            inputs = node.setdefault("inputs", {})
            if "aspect_ratio" not in inputs or "megapixels" not in inputs or "multiple" not in inputs:
                raise AdapterUnavailableError("LTX 2.5 ResolutionSelector has unexpected inputs.")
            inputs["aspect_ratio"] = aspect_ratio
            inputs["megapixels"] = megapixels
            return {
                "aspectRatio": aspect_ratio,
                "megapixels": megapixels,
                "multiple": inputs["multiple"],
                "pipelineWidth": width,
                "pipelineHeight": height,
            }
        raise AdapterUnavailableError("Official LTX 2.5 workflow does not expose ResolutionSelector.")

    def _disable_prompt_enhancer(self, prompt: dict[str, dict]) -> None:
        for node in prompt.values():
            if node.get("class_type") != "PrimitiveBoolean":
                continue
            title = str((node.get("_meta") or {}).get("title") or "").lower()
            if "prompt enhance" in title:
                node.setdefault("inputs", {})["value"] = False

    def _set_ltx25_audio_batch_size(self, prompt: dict[str, dict]) -> None:
        """Keep the joint LTX audio latent at one sample per generated video.

        The current workflow converter can map the visual workflow's widget
        values onto the generated API fields in the wrong order: the official
        ``[frames_number, frame_rate, batch_size]`` widgets may arrive as
        ``batch_size=25`` (the frame rate) instead of ``batch_size=1``. The
        service submits one segment at a time, so a non-one audio batch cannot
        be combined with the single video latent and ComfyUI fails in
        ``pack_latents`` with a tensor shape mismatch.
        """

        for node in prompt.values():
            if node.get("class_type") != "LTXVEmptyLatentAudio":
                continue
            node.setdefault("inputs", {})["batch_size"] = 1

    def _set_ltx25_model_files(self, prompt: dict[str, dict]) -> None:
        """Select the exact local LTX 2.5 pack in the converted Comfy graph.

        The official template uses the same INT8 transformer and encoder as
        Packet, plus its matching video VAE and latent spatial upscaler.
        """

        configured: set[str] = set()
        for node in prompt.values():
            inputs = node.setdefault("inputs", {})
            class_type = str(node.get("class_type") or "")
            title = str((node.get("_meta") or {}).get("title") or "").lower()

            if class_type == "UNETLoader" and "unet_name" in inputs:
                inputs["unet_name"] = COMFY_LTX25_MODEL_NAMES["transformer"]
                configured.add("transformer")
                continue

            if class_type == "CLIPLoader" and "clip_name" in inputs:
                original_name = str(inputs["clip_name"]).lower()
                if "enhancer" in title or "gemma4_e2b" in original_name:
                    inputs["clip_name"] = COMFY_LTX25_MODEL_NAMES["text_enhancer"]
                    configured.add("text_enhancer")
                elif "encoder" in title or "with-proj-ltx" in original_name:
                    inputs["clip_name"] = COMFY_LTX25_MODEL_NAMES["text_encoder"]
                    configured.add("text_encoder")
                continue

            if class_type == "VAELoader" and "vae_name" in inputs:
                original_name = str(inputs["vae_name"]).lower()
                if "audio" in title or "audio-vae" in original_name:
                    inputs["vae_name"] = COMFY_LTX25_MODEL_NAMES["audio_vae"]
                    configured.add("audio_vae")
                elif "video" in title or "video-vae" in original_name:
                    inputs["vae_name"] = COMFY_LTX25_MODEL_NAMES["video_vae"]
                    configured.add("video_vae")
                continue

            if class_type == "LatentUpscaleModelLoader" and "model_name" in inputs:
                inputs["model_name"] = COMFY_LTX25_MODEL_NAMES["latent_upscaler"]
                configured.add("latent_upscaler")
                continue

            # LTX's Input Parameters subgraph also carries a model selector
            # for its prompt path.  It has generated input names after the
            # workflow converter runs, but ``ckpt_name`` remains stable.
            if {"value_2", "value_3", "value_5", "ckpt_name"}.issubset(inputs):
                inputs["ckpt_name"] = COMFY_LTX25_MODEL_NAMES["transformer"]
                configured.add("transformer_input")

        # The official LTX 2.5 blueprint exposes the transformer filename as
        # an input of a model-loading subgraph. The converter expands most of
        # that subgraph but currently leaves the Gemma API nodes pointing at
        # the omitted reroute (for example ``5004:5513``). Keep the optional
        # API branch structurally valid even when the local branch is selected
        # by supplying the same local transformer filename directly.
        for node in prompt.values():
            if node.get("class_type") != "GemmaAPITextEncode":
                continue
            ckpt_name = node.setdefault("inputs", {}).get("ckpt_name")
            if isinstance(ckpt_name, list) and ckpt_name and str(ckpt_name[0]) not in prompt:
                node["inputs"]["ckpt_name"] = COMFY_LTX25_MODEL_NAMES["transformer"]

        expected = {"transformer", "text_encoder", "text_enhancer", "video_vae", "audio_vae", "latent_upscaler"}
        missing = expected - configured
        if missing:
            raise AdapterUnavailableError(
                "LTX 2.5 workflow does not expose local model selectors for: " + ", ".join(sorted(missing))
            )

    def _set_noise_seed(self, prompt: dict[str, dict], seed: int) -> None:
        offset = 0
        for node in prompt.values():
            inputs = node.setdefault("inputs", {})
            if node.get("class_type") == "RandomNoise" or "noise_seed" in inputs:
                inputs["noise_seed"] = int(seed + offset)
                offset += 1
        if offset == 0:
            raise AdapterUnavailableError("ComfyUI workflow does not expose RandomNoise seed nodes.")

    def _collect_injected_controls(self, prompt: dict[str, dict]) -> dict[str, object]:
        controls: dict[str, object] = {}
        for node in prompt.values():
            title = (node.get("_meta") or {}).get("title")
            inputs = node.get("inputs") or {}
            if title in {
                "Width",
                "Height",
                "Duration",
                "Frame Rate",
                "Prompt",
                "Prompt (positive)",
                "Prompt (negative)",
                "duration in seconds (determines frames #)",
                "fps (frames per second)",
            }:
                controls[str(title)] = dict(inputs)
            if node.get("class_type") == "PrimitiveBoolean" and "Text to Video" in str(title or ""):
                controls[str(title)] = dict(inputs)
            if node.get("class_type") == "RandomNoise" or "noise_seed" in inputs:
                controls.setdefault("RandomNoise", []).append(inputs.get("noise_seed"))
        return controls

    def _wire_uploaded_image(self, prompt: dict[str, dict], load_image_value: str) -> dict[str, object]:
        # LTX 2.5's official joint T2V/I2V workflow already has a LoadImage
        # node connected to the input subgraph. Reuse it instead of adding a
        # second disconnected loader as the old LTX 2.3 workflow required.
        for node_id, node in prompt.items():
            if node.get("class_type") == "LoadImage":
                node.setdefault("inputs", {})["image"] = load_image_value
                return {
                    "loadImageNodeId": node_id,
                    "loadImageValue": load_image_value,
                    "wiredExistingLoadImage": True,
                }

        load_node_id = self._next_node_id(prompt)
        prompt[load_node_id] = {
            "inputs": {"image": load_image_value},
            "class_type": "LoadImage",
            "_meta": {"title": "AI Video Gen First Frame"},
        }
        wired_nodes: list[dict[str, object]] = []
        for node_id, node in prompt.items():
            if node.get("class_type") == "ResizeImageMaskNode":
                node.setdefault("inputs", {})["input"] = [load_node_id, 0]
                wired_nodes.append(
                    {
                        "nodeId": node_id,
                        "title": (node.get("_meta") or {}).get("title"),
                        "input": [load_node_id, 0],
                    }
                )
        if wired_nodes:
            return {
                "loadImageNodeId": load_node_id,
                "loadImageValue": load_image_value,
                "wiredResizeNodes": wired_nodes,
            }
        raise AdapterUnavailableError("ComfyUI I2V workflow does not expose ResizeImageMaskNode input.")

    def _add_save_video_node(self, prompt: dict[str, dict], output_prefix: str) -> None:
        # The official LTX 2.5 blueprint includes a native SaveVideo output.
        # Its history entry is sufficient to download the result, and keeping
        # the workflow's own output node avoids relying on obsolete CreateVideo
        # graph internals from LTX 2.3.
        for node in prompt.values():
            if node.get("class_type") == "SaveVideo":
                node.setdefault("inputs", {})["filename_prefix"] = output_prefix
                return

        create_node_id = None
        for node_id, node in prompt.items():
            if node.get("class_type") == "CreateVideo":
                create_node_id = node_id
                break
        if not create_node_id:
            raise AdapterUnavailableError("ComfyUI workflow does not expose CreateVideo output.")
        save_node_id = self._next_node_id(prompt)
        prompt[save_node_id] = {
            "inputs": {
                "video": [create_node_id, 0],
                "filename_prefix": output_prefix,
                "format": "mp4",
                "codec": "h264",
            },
            "class_type": "SaveVideo",
            "_meta": {"title": "AI Video Gen Save Video"},
        }

    def _resolve_seed(self, request: SegmentGenerationRequest) -> int:
        params = request.backendParams or {}
        if params.get("seed") not in {None, ""}:
            base_seed = int(params["seed"])
            candidate_index = int(params.get("candidateIndex") or 0)
            return base_seed + ((max(1, int(request.segmentIndex)) - 1) * 1_000) + max(0, candidate_index - 1)
        if os.environ.get("COMFYUI_SEED") not in {None, ""}:
            base_seed = int(os.environ["COMFYUI_SEED"])
            candidate_index = int(params.get("candidateIndex") or 0)
            return base_seed + (int(request.videoId) * 100_000) + (int(request.segmentIndex) * 1_000) + candidate_index
        candidate_index = int(params.get("candidateIndex") or 0)
        return secrets.randbelow(900_000_000_000_000) + candidate_index

    def _build_output_prefix(self, request: SegmentGenerationRequest) -> str:
        candidate_index = int((request.backendParams or {}).get("candidateIndex") or 1)
        parts = [
            self._settings.comfyui_output_prefix.strip("/"),
            self._safe_filename(request.jobId),
            f"{self._safe_filename(request.segmentId)}_c{candidate_index:02d}",
        ]
        return "/".join(part for part in parts if part)

    def _next_node_id(self, prompt: dict[str, dict]) -> str:
        used = set(prompt)
        index = 900000
        while str(index) in used:
            index += 1
        return str(index)

    def _safe_filename(self, value: str) -> str:
        return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in value)[:180]

    def _postprocess_output(
        self,
        output_path: Path,
        request: SegmentGenerationRequest,
        debug: dict[str, object],
    ) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            debug["outputPostprocess"] = {"enabled": False, "reason": "ffmpeg_not_found"}
            return

        filters: list[str] = []
        if self._settings.comfyui_normalize_output:
            filters.append(
                f"scale={int(request.width)}:{int(request.height)}:flags=lanczos"
            )
            filters.append(f"fps={max(1, float(request.fps))}")
            filters.append("setsar=1")

        tmp_path = output_path.with_name(f"{output_path.stem}.post.tmp{output_path.suffix}")
        command = [
            ffmpeg,
            "-y",
            "-i",
            output_path.as_posix(),
            "-map",
            "0:v:0",
        ]
        if not self._settings.comfyui_strip_audio:
            command.extend(["-map", "0:a?"])
        if filters:
            command.extend([
                "-vf",
                ",".join(filters),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
            ])
        else:
            command.extend(["-c:v", "copy"])
        if self._settings.comfyui_strip_audio:
            command.append("-an")
        else:
            command.extend(["-c:a", "copy"])
        command.extend(["-movflags", "+faststart", tmp_path.as_posix()])
        completed = subprocess.run(
            command,
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            if tmp_path.exists():
                tmp_path.unlink()
            raise RuntimeError(
                "\n".join(
                    item
                    for item in [
                        f"Output postprocess failed for {output_path.name}.",
                        completed.stdout.strip(),
                        completed.stderr.strip(),
                    ]
                    if item
                )
            )
        tmp_path.replace(output_path)
        debug["outputPostprocess"] = {
            "enabled": True,
            "ffmpeg": ffmpeg,
            "normalizeOutput": self._settings.comfyui_normalize_output,
            "targetWidth": request.width,
            "targetHeight": request.height,
            "targetFps": request.fps,
            "stripAudio": self._settings.comfyui_strip_audio,
            "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip(),
        }
        debug["audioStripped"] = {
            "enabled": self._settings.comfyui_strip_audio,
            "via": "outputPostprocess",
        }
