from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    groq_api_key: str = ""
    llm_provider: str = "groq"  # "groq" or "anthropic"

    chunk_size: int = 900
    chunk_overlap: int = 175
    top_k: int = 5
    max_history_exchanges: int = 5
    upload_dir: str = "data/uploads"
    chroma_dir: str = "data/chroma"

    class Config:
        env_file = ".env"


settings = Settings()