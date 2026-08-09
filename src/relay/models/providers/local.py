"""Helpers for the self-hosted model endpoint (vLLM / Ollama)."""

from relay.config import settings


def local_model_kwargs() -> dict:
    """Extra kwargs to pass to litellm for the local endpoint."""
    return {
        "api_base": settings.local_model_base_url,
        "model": settings.local_model_name,
    }
