from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = ""
    llm_model: str = ""
    helper_model: str = ""
    embedding_model: str = ""
    

    stuff_threshold_tokens: int = 20000
    chunk_tokens: int = 800
    chunk_overlap: int = 80
    top_k: int = 6
    chunk_budget: int = 10
    multipart_min_qwords: int = 2
    long_answer_parts: int = 5
    max_tokens_long: int = 3000

    fetch_timeout: float = 15.0
    render_timeout: float = 8.0
    max_bytes: int = 10 * 1024 * 1024
    max_redirects: int = 5
    max_question_chars: int = 1000
    history_turns: int = 4
    router_max_tokens: int = 512
    router_timeout: float = 8.0
    max_sessions: int = 200
    rate_limit_per_min: int = 20
    
    initial_pages: int = 10
    expand_pages: int = 3
    max_session_pages: int = 20
    crawl_concurrency: int = 3
    weak_distance: float = 0.35   # a guess, see calibration below
    expand_rounds: int = 2
    

settings = Settings()
