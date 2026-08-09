"""Global configuration loaded from environment / .env."""

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # API keys
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")

    # Self-hosted model
    local_model_base_url: str = Field(default="http://localhost:8000", alias="LOCAL_MODEL_BASE_URL")
    local_model_name: str = Field(default="qwen2.5-coder:14b", alias="LOCAL_MODEL_NAME")

    # Sandbox
    sandbox_backend: str = Field(default="docker", alias="SANDBOX_BACKEND")
    sandbox_image: str = Field(default="relay-sandbox:latest", alias="SANDBOX_IMAGE")

    # Telemetry
    otel_endpoint: str = Field(default="http://localhost:4317", alias="OTEL_EXPORTER_OTLP_ENDPOINT")
    otel_service_name: str = Field(default="relay", alias="OTEL_SERVICE_NAME")

    # Eval
    eval_results_dir: str = Field(default=".relay/eval-results", alias="EVAL_RESULTS_DIR")

    # Cost / safety limits (per task)
    max_steps: int = 30
    max_cost_usd: float = 2.0

    class Config:
        env_file = ".env"
        populate_by_name = True


settings = Settings()
