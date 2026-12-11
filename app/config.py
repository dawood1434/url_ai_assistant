from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = ""
    llm_model: str = ""
    helper_model: str = ""
    embedding_model: str = ""
    

    stuff_threshold_tokens: int = 20000
    chunk_tokens: int = 600
    chunk_overlap: int = 80
    top_k: int = 5

    fetch_timeout: float = 15.0
    max_bytes: int = 10 * 1024 * 1024
    max_redirects: int = 5
    max_question_chars: int = 1000
    history_turns: int = 4
    max_sessions: int = 200
    rate_limit_per_min: int = 20
    

settings = Settings()
