# import logging
# import ollama

# from typing import Any, Dict, List, Optional
# from fastapi.concurrency import run_in_threadpool

# from ..exceptions import ProviderError
# from .base import Provider, EmbeddingProvider
# from ...core import settings

# logger = logging.getLogger(__name__)

# class OllamaBaseProvider:
#     @staticmethod
#     async def _get_installed_models(host: Optional[str] = None) -> List[str]:
#         """
#         List all installed models.
#         """

#         def _list_sync() -> List[str]:
#             client = ollama.Client(host=host) if host else ollama.Client()
#             return [model_class.model for model_class in client.list().models]

#         return await run_in_threadpool(_list_sync)

#     def _ensure_model_pulled(self, model_name):
#         installed_ollama_models = [model_class.model for model_class in self._client.list().models]
#         if model_name not in installed_ollama_models:
#             try:
#                 self._client.pull(model_name)
#             except Exception as e:
#                 raise ProviderError(
#                     f"Ollama Model '{model_name}' could not be pulled. Please update your apps/backend/.env file or select from the installed models."
#                 ) from e

# class OllamaProvider(Provider, OllamaBaseProvider):
#     def __init__(self,
#                  model_name: str = settings.LL_MODEL,
#                  api_base_url: Optional[str] = settings.LLM_BASE_URL,
#                  opts: Dict[str, Any] = None):
#         if opts is None:
#             opts = {}
#         self.opts = opts
#         self.model = model_name
#         self._client = ollama.Client(host=api_base_url) if api_base_url else ollama.Client()
#         self._ensure_model_pulled(model_name)

#     def _generate_sync(self, prompt: str, options: Dict[str, Any]) -> str:
#         """
#         Generate a response from the model.
#         """
#         try:
#             response = self._client.generate(
#                 prompt=prompt,
#                 model=self.model,
#                 options=options,
#             )
#             return response["response"].strip()
#         except Exception as e:
#             logger.error(f"ollama sync error: {e}")
#             raise ProviderError(f"Ollama - Error generating response: {e}") from e

#     async def __call__(self, prompt: str, **generation_args: Any) -> str:
#         if generation_args:
#             logger.warning(f"OllamaProvider ignoring generation_args {generation_args}")
#         myopts = self.opts # Ollama can handle all the options manager.py passes in.
#         return await run_in_threadpool(self._generate_sync, prompt, myopts)

# class OllamaEmbeddingProvider(EmbeddingProvider, OllamaBaseProvider):
#     def __init__(
#         self,
#         embedding_model: str = settings.EMBEDDING_MODEL,
#         api_base_url: Optional[str] = settings.EMBEDDING_BASE_URL,
#     ):
#         self._model = embedding_model
#         self._client = ollama.Client(host=api_base_url) if api_base_url else ollama.Client()
#         self._ensure_model_pulled(embedding_model)

#     async def embed(self, text: str) -> List[float]:
#         """
#         Generate an embedding for the given text.
#         """
#         try:
#             response = await run_in_threadpool(
#                 self._client.embed,
#                 input=text,
#                 model=self._model,
#             )
#             return response.embeddings
#         except Exception as e:
#             logger.error(f"ollama embedding error: {e}")
#             raise ProviderError(f"Ollama - Error generating embedding: {e}") from e


# === NEW CONTENT FOR apps/backend/app/agent/providers/ollama.py ===

import logging
import os
from typing import Any, Dict, List

# --- Import the new clients ---
from groq import Groq
import cohere

from fastapi.concurrency import run_in_threadpool

from ..exceptions import ProviderError
from .base import Provider, EmbeddingProvider
from ...core import settings

logger = logging.getLogger(__name__)

# --- New GroqProvider for Text Generation ---
class GroqProvider(Provider):
    def __init__(self,
                 model_name: str = settings.LL_MODEL,
                 opts: Dict[str, Any] = None):
        if opts is None:
            opts = {}
        self.opts = opts
        self.model = model_name

        # Initialize the Groq client using an environment variable for the API key
        try:
            self._client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
        except Exception as e:
            raise ProviderError("Failed to initialize Groq client. Is GROQ_API_KEY set?") from e

    def _generate_sync(self, prompt: str, options: Dict[str, Any]) -> str:
        """
        Generate a response from the Groq API.
        """
        try:
            chat_completion = self._client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model,
                **options,
            )
            return chat_completion.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Groq API error: {e}")
            raise ProviderError(f"Groq API - Error generating response: {e}") from e

    async def __call__(self, prompt: str, **generation_args: Any) -> str:
        myopts = {**self.opts, **generation_args}
        return await run_in_threadpool(self._generate_sync, prompt, myopts)

# --- New CohereEmbeddingProvider for Embeddings ---
class CohereEmbeddingProvider(EmbeddingProvider):
    def __init__(
        self,
        embedding_model: str = settings.EMBEDDING_MODEL,
    ):
        self._model = embedding_model

        # Initialize the Cohere client using an environment variable for the API key
        try:
            self._client = cohere.Client(os.environ.get("COHERE_API_KEY"))
        except Exception as e:
            raise ProviderError("Failed to initialize Cohere client. Is COHERE_API_KEY set?") from e

    def _embed_sync(self, text: str) -> List[float]:
        """
        Generate an embedding for the given text using Cohere.
        """
        try:
            # Cohere's API expects a list of texts, so we wrap our single text in a list
            response = self._client.embed(
                texts=[text],
                model=self._model,
                input_type="search_document"
            )
            # We get a list of embeddings back, so we take the first one
            return response.embeddings[0]
        except Exception as e:
            logger.error(f"Cohere embedding error: {e}")
            raise ProviderError(f"Cohere - Error generating embedding: {e}") from e

    async def embed(self, text: str) -> List[float]:
        """
        Asynchronously generate an embedding for the given text.
        """
        return await run_in_threadpool(self._embed_sync, text)
