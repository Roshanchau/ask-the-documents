"""Download the embedding model into MODEL_CACHE_DIR, using the app's own loader.

Used by the Docker build; needs no API key (a placeholder satisfies Settings,
and nothing is sent anywhere).
"""

from app.config.settings import Settings
from app.embeddings.e5_embedder import E5Embedder


def main() -> None:
    settings = Settings(groq_api_key="unused-at-build")  # env overrides still apply
    E5Embedder(settings.embedding_model, settings.embedding_dim, settings.model_cache_dir)
    print(f"Model ready: {settings.embedding_model} in {settings.model_cache_dir}")


if __name__ == "__main__":
    main()
