from pydantic import model_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    api_base_url: str = "http://localhost:8000"
    llm_provider: str = "anthropic"
    llm_model: str = "anthropic/claude-haiku-4-5-20251001"
    llm_fallback_model: str = "gpt-4o-mini"
    llm_max_tokens: int = 4000
    llm_thinking_budget: int | None = None
    llm_num_retries: int = 2
    llm_timeout: int = 30  # seconds per attempt
    app_env: str = "development"
    log_level: str = "DEBUG"
    # Guardrails
    moderation_enabled: bool = True
    injection_check_enabled: bool = True
    pii_check_enabled: bool = True
    min_confidence_threshold: int = 30
    # Sessions
    conversation_window_size: int = 6  # max turns kept per session (user+assistant pairs)
    # Compression
    compression_model: str = "gpt-4o-mini"
    anchor_detection_mode: str = "heuristic"  # "heuristic" or "llm"
    # Metadata extraction — small model, best-effort per-turn fact extraction
    metadata_extractor_model: str = "gpt-4o-mini"
    # Confidence-based premium fallback
    # Each provider escalates within its own tier so the API key in use stays the same.
    llm_premium_fallback_enabled: bool = False
    llm_confidence_threshold: int = 70  # retry with premium model below this
    llm_premium_model_anthropic: str = "claude-opus-4-8"
    llm_premium_model_openai: str = "gpt-4o"
    llm_premium_min_cost_usd: int = 20000  # skip premium for simple/cheap estimates
    # Cache
    cache_enabled: bool = True
    redis_url: str = "redis://localhost:6379"
    cache_ttl: int = 86400  # seconds — 24 h
    semantic_threshold: float = 0.92

    model_config = {"env_file": ".env", "extra": "ignore"}

    @model_validator(mode="after")
    def at_least_one_api_key(self) -> "Settings":
        if not self.openai_api_key and not self.anthropic_api_key:
            raise ValueError(
                "At least one API key must be set: OPENAI_API_KEY or ANTHROPIC_API_KEY"
            )
        return self


settings = Settings()
