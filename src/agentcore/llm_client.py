"""LLM client abstractions."""

from __future__ import annotations

import base64
import logging
from abc import ABC, abstractmethod
from pathlib import Path

logger = logging.getLogger(__name__)


class LLMClient(ABC):
    """Abstract base class for LLM clients."""

    @abstractmethod
    def generate(self, messages: list[dict]) -> str | None:
        """Generate a response from the given messages.

        Args:
            messages: List of message dicts in OpenAI format.

        Returns:
            Generated text, or None if generation failed.
        """
        ...


class OpenAICompatibleClient(LLMClient):
    """Client for OpenAI-compatible APIs (vLLM, llama.cpp, OpenAI, etc.).

    Args:
        model: Model identifier string.
        server_url: Base URL of the API server. Uses OpenAI default if None.
        api_key: API key (default "none" for local servers).
        max_tokens: Maximum tokens to generate.
    """

    def __init__(
        self,
        model: str,
        server_url: str | None = None,
        api_key: str = "none",
        max_tokens: int = 4096,
    ) -> None:
        from openai import OpenAI

        kwargs: dict = {"api_key": api_key}
        if server_url is not None:
            kwargs["base_url"] = server_url
        self._client = OpenAI(**kwargs)
        self.model = model
        self.max_tokens = max_tokens

    def generate(self, messages: list[dict]) -> str | None:
        """Call the API and return the assistant's text response."""
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                max_tokens=self.max_tokens,
            )
            return response.choices[0].message.content
        except Exception:
            logger.exception("LLM generation failed")
            return None

    @staticmethod
    def image_to_base64(image_path: str) -> str:
        """Convert an image file to a base64-encoded data URI.

        Args:
            image_path: Path to the image file.

        Returns:
            Base64-encoded data URI string.
        """
        path = Path(image_path)
        suffix = path.suffix.lower().lstrip(".")
        mime = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "webp": "webp"}.get(suffix, "jpeg")
        encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
        return f"data:image/{mime};base64,{encoded}"

    @staticmethod
    def build_image_content(image_paths: list[str]) -> list[dict]:
        """Build OpenAI-format image content blocks from file paths.

        Args:
            image_paths: List of image file paths.

        Returns:
            List of image_url content blocks.
        """
        return [
            {
                "type": "image_url",
                "image_url": {"url": OpenAICompatibleClient.image_to_base64(p)},
            }
            for p in image_paths
        ]
