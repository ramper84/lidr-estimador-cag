from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_max_tokens: int = 4000
    app_env: str = "development"
    log_level: str = "DEBUG"
    # Cache
    cache_enabled: bool = True
    redis_url: str = "redis://localhost:6379"
    cache_ttl: int = 86400          # seconds — 24 h
    semantic_threshold: float = 0.95

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
