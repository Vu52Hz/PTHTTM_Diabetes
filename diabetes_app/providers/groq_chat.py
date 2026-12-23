from __future__ import annotations

import requests

from .. import config


class OptionalLLM:
    """Optional Groq OpenAI-compatible chat client."""

    @property
    def enabled(self) -> bool:
        return bool(config.GROQ_API_KEY and config.GROQ_CHAT_MODEL and config.GROQ_BASE_URL)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
    ) -> str | None:
        if not self.enabled:
            return None
        endpoint = config.GROQ_BASE_URL.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint += "/chat/completions"
        messages = [{"role": "system", "content": system_prompt}]
        for item in history or []:
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_prompt})
        response = requests.post(
            endpoint,
            headers={
                "Authorization": f"Bearer {config.GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": config.GROQ_CHAT_MODEL,
                "temperature": 0.0,
                "messages": messages,
            },
            timeout=config.GROQ_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
        return payload["choices"][0]["message"]["content"].strip()
