from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BaseSchema(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class BatchFilters(BaseSchema):
    projectId: int | None = None
    videoId: int | None = None
    status: str | None = None


class ProjectInfo(BaseSchema):
    id: int
    name: str
    slug: str


class VideoTemplateInfo(BaseSchema):
    id: int
    key: str
    name: str


class WordTimelineItem(BaseSchema):
    word: str
    start: float
    end: float


class SubtitleSegmentItem(BaseSchema):
    index: int
    text: str
    start: float
    end: float


class GenerationSettings(BaseSchema):
    segmentVariantCount: int | None = None
    segmentDurationSec: float | None = None


class ImageCandidate(BaseSchema):
    candidateIndex: int = 1
    file: str | None = None
    path: str | None = None
    mimeType: str | None = None
    prompt: str = ""


class SegmentTimeline(BaseSchema):
    startSec: float
    endSec: float
    effectiveDurationSec: float
    generationDurationSec: float


class SegmentNarration(BaseSchema):
    spokenText: str = ""
    subtitleText: str = ""
    keywords: list[str] = Field(default_factory=list)
    wordTimeline: list[WordTimelineItem] = Field(default_factory=list)
    subtitleSegments: list[SubtitleSegmentItem] = Field(default_factory=list)


class SegmentGeneration(BaseSchema):
    cinematicMode: Literal["i2v", "a2v"] | None = None
    speechRouting: dict[str, Any] | None = None
    audioFile: str | None = None
    ingredientFile: str | None = None
    ingredientDescription: str = ""
    firstFrameStrength: float = Field(default=0.7, ge=0, le=1)
    prompt: str = ""
    imagePrompt: str = ""
    imageFile: str | None = None
    imageMimeType: str | None = None
    image: dict[str, Any] = Field(default_factory=dict)
    imageCandidates: list[ImageCandidate] = Field(default_factory=list)
    negativePrompt: str = ""
    continuityNote: str = ""
    shotGoal: str = ""


class ManifestSegment(BaseSchema):
    segmentId: str
    segmentIndex: int
    timeline: SegmentTimeline
    narration: SegmentNarration
    generation: SegmentGeneration


class DialogueSceneTimeline(BaseSchema):
    startSec: float
    endSec: float
    durationSec: float


class DialogueSceneGeneration(BaseSchema):
    backend: str = "longcat_video_avatar"
    model: str = "LongCat-Video-Avatar-1.5"
    resolution: str = "480p"
    fps: float = 25.0
    prompt: str = ""
    imagePrompt: str = ""
    avatarLayout: dict[str, str] = Field(default_factory=dict)
    avatarIdentity: dict[str, str] = Field(default_factory=dict)
    image: dict[str, Any] = Field(default_factory=dict)


class DialogueSceneAudio(BaseSchema):
    mode: Literal["single", "multi"] = "multi"
    speaker1File: str
    speaker2File: str | None = None

    @model_validator(mode="after")
    def validate_audio_mode(self):
        if not self.speaker1File.strip():
            raise ValueError("A narrator audio file is required")
        if self.mode == "multi" and not (self.speaker2File or "").strip():
            raise ValueError("Multi-speaker scenes require speaker2File")
        if self.mode == "single" and self.speaker2File:
            raise ValueError("Single-speaker scenes accept only one audio file")
        return self


class ManifestDialogueScene(BaseSchema):
    sceneId: str
    sceneIndex: int
    timeline: DialogueSceneTimeline
    narration: dict[str, Any] = Field(default_factory=dict)
    continuity: dict[str, Any] = Field(default_factory=dict)
    generation: DialogueSceneGeneration
    audio: DialogueSceneAudio
    output: dict[str, Any] = Field(default_factory=dict)
    sourceArtifacts: dict[str, Any] = Field(default_factory=dict)


class ProjectContext(BaseSchema):
    videoName: str = ""
    mainRequest: str = ""
    preferredStyle: str = ""
    extraRequirements: str = ""
    globalRules: str = ""
    outputProfile: dict[str, Any] = Field(default_factory=dict)
    deliveryProfile: dict[str, Any] = Field(default_factory=dict)


class SourceArtifacts(BaseSchema):
    narrationTextPath: str | None = None
    alignmentJsonPath: str | None = None
    promptPreviewPath: str | None = None


class VariantManifest(BaseSchema):
    schemaVersion: str
    mode: str
    generatedAt: datetime
    runId: str
    variantKey: str
    variantLabel: str
    promptLanguage: str = "en"
    targetDurationSec: float
    speechDurationSec: float
    segmentDurationSec: float | None = None
    segmentVariantCount: int | None = None
    generationSettings: GenerationSettings = Field(default_factory=GenerationSettings)
    totalSegments: int
    projectContext: ProjectContext = Field(default_factory=ProjectContext)
    globalVisualDirection: str = ""
    globalNegativePrompt: str = ""
    sourceArtifacts: SourceArtifacts = Field(default_factory=SourceArtifacts)
    segments: list[ManifestSegment] = Field(default_factory=list)
    dialogueScenes: list[ManifestDialogueScene] = Field(default_factory=list)


class VariantInfo(BaseSchema):
    key: str
    label: str
    status: str
    externalGenerationManifestPath: str | None = None
    externalGenerationManifestUrl: str | None = None
    manifestFound: bool = False
    manifest: VariantManifest | None = None


class VideoInfo(BaseSchema):
    videoId: int
    projectId: int
    runId: str
    title: str
    status: str
    createdAt: datetime
    updatedAt: datetime
    operation: str = "deferred_generation"
    regenerationRequestId: str | None = None
    project: ProjectInfo
    videoTemplate: VideoTemplateInfo
    outputProfile: dict[str, Any] = Field(default_factory=dict)
    deliveryProfile: dict[str, Any] = Field(default_factory=dict)
    subtitleStyle: dict[str, Any] = Field(default_factory=dict)
    requestSnapshot: dict[str, Any] = Field(default_factory=dict)
    generationSettings: GenerationSettings = Field(default_factory=GenerationSettings)
    variants: list[VariantInfo] = Field(default_factory=list)


class BatchExport(BaseSchema):
    schemaVersion: str
    exportedAt: datetime
    filters: BatchFilters
    totalVideos: int
    totalVariants: int
    generationSettings: GenerationSettings = Field(default_factory=GenerationSettings)
    videos: list[VideoInfo] = Field(default_factory=list)


class AdapterInfo(BaseSchema):
    key: str
    label: str
    description: str
    status: Literal["ready", "planned", "experimental"]
    available: bool
    supportsBatch: bool = True
    supportsDirect: bool = True
    requiresRemote: bool = False
    requiresDownload: bool = False
    modelId: str | None = None
    localPath: str | None = None
    minimumVramGb: int | None = None
    notes: str | None = None


class LogEntry(BaseSchema):
    ts: datetime
    level: Literal["info", "warning", "error"]
    message: str


class JobSnapshot(BaseSchema):
    jobId: str
    status: str
    backend: str
    totalVideos: int
    totalVariants: int
    totalSegments: int
    completedSegments: int = 0
    failedSegments: int = 0
    startedAt: datetime | None = None
    updatedAt: datetime
    finishedAt: datetime | None = None
    inputFile: str | None = None
    resultFile: str | None = None
    archiveFile: str | None = None
    error: str | None = None
    executionProfile: dict[str, Any] = Field(default_factory=dict)
    gpuTelemetry: dict[str, Any] = Field(default_factory=dict)
    storageTelemetry: dict[str, Any] = Field(default_factory=dict)
    branchState: dict[str, Any] = Field(default_factory=dict)
    turboFallbackRecommended: bool = False


class JobQueuedResponse(BaseSchema):
    jobId: str
    status: str


class SegmentGenerationRequest(BaseSchema):
    cinematicMode: Literal["i2v", "a2v"] | None = None
    speechRouting: dict[str, Any] | None = None
    audioPath: Path | None = None
    ingredientPath: Path | None = None
    ingredientDescription: str = ""
    firstFrameStrength: float = Field(default=0.7, ge=0, le=1)
    jobId: str
    backend: str
    videoId: int
    projectId: int
    runId: str
    videoTitle: str
    variantKey: str
    variantLabel: str
    segmentId: str
    segmentIndex: int
    promptLanguage: str
    prompt: str
    imagePrompt: str = ""
    imagePath: Path | None = None
    imageFile: str | None = None
    imageMimeType: str | None = None
    negativePrompt: str
    continuityNote: str
    shotGoal: str
    spokenText: str
    subtitleText: str
    wordTimeline: list[dict[str, Any]] = Field(default_factory=list)
    globalVisualDirection: str = ""
    globalNegativePrompt: str = ""
    resolvedPrompt: str = ""
    resolvedNegativePrompt: str = ""
    width: int = 720
    height: int = 1280
    fps: float = 25.0
    durationSec: float = 8.0
    outputPath: Path
    backendParams: dict[str, Any] = Field(default_factory=dict)
    timeline: dict[str, Any] = Field(default_factory=dict)


class DialogueSceneGenerationRequest(BaseSchema):
    jobId: str
    videoId: int
    projectId: int
    runId: str
    videoTitle: str
    variantKey: str
    variantLabel: str
    sceneId: str
    sceneIndex: int
    prompt: str
    imagePath: Path
    speaker1Path: Path
    speaker2Path: Path | None = None
    audioMode: Literal["single", "multi"] = "multi"
    width: int = 720
    height: int = 1280
    fps: float = 25.0
    durationSec: float = 8.0
    outputPath: Path
    timeline: dict[str, Any] = Field(default_factory=dict)
    avatarLayout: dict[str, str] = Field(default_factory=dict)
    avatarIdentity: dict[str, str] = Field(default_factory=dict)
    backendParams: dict[str, Any] = Field(default_factory=dict)


class GenerationArtifact(BaseSchema):
    modelName: str
    modelVersion: str | None = None
    outputPath: Path
    debug: dict[str, Any] = Field(default_factory=dict)


class DirectGenerationRequest(BaseSchema):
    backend: str = "comfyui-ltx23"
    title: str = "Manual generation"
    promptLanguage: str = "en"
    prompt: str
    negativePrompt: str = ""
    continuityNote: str = ""
    shotGoal: str = ""
    spokenText: str = ""
    subtitleText: str = ""
    durationSec: float = 8.0
    width: int = 720
    height: int = 1280
    fps: float = 25.0
    videoId: int = 1
    projectId: int = 1
    runId: str | None = None
    variantKey: str = "v01"
    variantLabel: str = "Variant 1"
    globalVisualDirection: str = ""
    globalNegativePrompt: str = ""
    backendParams: dict[str, Any] = Field(default_factory=dict)
