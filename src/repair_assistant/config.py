"""Repo-relative paths; no environment, cloud, or model configuration."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RetrievalMode = Literal["dense", "hybrid", "hybrid_rerank"]
RETRIEVAL_MODES: tuple[RetrievalMode, ...] = ("dense", "hybrid", "hybrid_rerank")
FINAL_K = 5
CHANNEL_K = 15
FUSION_K = 20
RRF_CONSTANT = 60


class ChunkingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    max_tokens: int = Field(default=180, ge=2, le=180)
    overlap_tokens: int = Field(default=30, ge=0)

    @model_validator(mode="after")
    def check_overlap(self) -> "ChunkingConfig":
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError("overlap must be smaller than the token cap")
        return self


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    sources: str
    questions: str
    fingerprints: str
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)


def within_root(root: Path, relative: str) -> Path:
    """Disallow absolute paths and traversal outside the repository."""
    path = Path(relative)
    if path.is_absolute() or path.drive:
        raise ValueError(f"expected repo-relative path: {relative}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"path escapes repository: {relative}")
    return resolved


def load_config(root: Path) -> Config:
    return Config.model_validate_json((root / "configs/default.json").read_text(encoding="utf-8"))
