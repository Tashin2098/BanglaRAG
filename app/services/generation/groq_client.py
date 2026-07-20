from groq import Groq
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import get_settings


class GroqService:
    def __init__(self) -> None:
        self.settings = get_settings()

        self.client = Groq(
            api_key=self.settings.groq_api_key
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(
            multiplier=1,
            min=1,
            max=8,
        ),
        retry=retry_if_exception_type(
            Exception
        ),
        reraise=True,
    )
    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.1,
        max_output_tokens: int = 1024,
    ) -> str:
        cleaned_prompt = prompt.strip()

        if not cleaned_prompt:
            raise ValueError(
                "Prompt cannot be empty."
            )

        messages: list[
            dict[str, str]
        ] = []

        if system_instruction:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        system_instruction.strip()
                    ),
                }
            )

        messages.append(
            {
                "role": "user",
                "content": cleaned_prompt,
            }
        )

        response = (
            self.client.chat.completions.create(
                model=(
                    self.settings.groq_model
                ),
                messages=messages,
                temperature=temperature,
                max_completion_tokens=(
                    max_output_tokens
                ),
            )
        )

        if not response.choices:
            raise RuntimeError(
                "Groq returned no choices."
            )

        answer = (
            response.choices[0]
            .message.content
        )

        if not answer:
            raise RuntimeError(
                "Groq returned an empty response."
            )

        return answer.strip()


groq_service = GroqService()