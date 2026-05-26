import google.generativeai as genai

from backend.config import settings


class LLMService:
    def __init__(self):
        if settings.GEMINI_API_KEY:
            genai.configure(api_key=settings.GEMINI_API_KEY)

        self.model_name = settings.GEMINI_MODEL

    def generate_answer(self, prompt: str) -> dict:
        """
        Sends prompt to Gemini LLM and returns response.
        """

        if not settings.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is missing. Please add it in .env file.")

        try:
            model = genai.GenerativeModel(self.model_name)

            response = model.generate_content(
                prompt,
                generation_config={
                    "temperature": 0.2
                }
            )

            answer = response.text if response.text else "No response generated."

            # Gemini token usage may not always be available.
            tokens_used = 0

            if hasattr(response, "usage_metadata") and response.usage_metadata:
                tokens_used = getattr(response.usage_metadata, "total_token_count", 0)

            return {
                "answer": answer,
                "tokens_used": tokens_used
            }

        except Exception as error:
            raise RuntimeError(f"LLM API Error: {str(error)}")


llm_service = LLMService()