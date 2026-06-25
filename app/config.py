import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    llm_provider: str = "local"
    model_path: str = r"C:\Users\Lokesh Pagare\Documents\floatchat\llama-2-7b-chat.Q4_K_M.gguf"
    model_hf_repo: str = "TheBloke/Llama-2-7B-Chat-GGUF"
    model_hf_file: str = "llama-2-7b-chat.Q4_K_M.gguf"

    llama_n_ctx: int = 4096
    llama_n_gpu_layers: int = 0
    llama_max_tokens: int = 900
    llama_threads: int = os.cpu_count() or 4
    llama_temperature: float = 0.3

    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.0-flash"
    gemini_timeout: float = 60.0

    whisper_model: str = "medium"
    whisper_device: str = "auto"
    whisper_compute_type: str = "default"

    tesseract_cmd: str | None = None
    pdf_ocr_text_threshold: int = 40
    ocr_min_image_width: int = 1000

    webshare_proxy_username: str | None = None
    webshare_proxy_password: str | None = None
    proxy_url: str | None = None

    max_upload_mb: int = 25
    max_files: int = 6
    max_agent_steps: int = 8
    cost_per_1k_tokens: float = 0.0008

    allowed_image_ext: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff")
    allowed_pdf_ext: tuple[str, ...] = (".pdf",)
    allowed_audio_ext: tuple[str, ...] = (".mp3", ".wav", ".m4a", ".ogg", ".flac")

    request_timeout: float = 20.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
