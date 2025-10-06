# llm_client.py
from __future__ import annotations
import os
import time
import json
import logging
from dataclasses import dataclass
from typing import Optional, Dict, Any

import requests


"""
Groq (gsk_...) ключ НЕ храним в коде. Передай его через переменную окружения GROQ_API_KEY
или как параметр при инициализации клиента.
API совместим с OpenAI /chat/completions.
Документ рассчитан на короткие одно-строчные ответы, как мы задали в промпте.
"""


@dataclass
class LLMConfig:
    api_key: Optional[str] = None  # если None, возьмём из os.environ["GROQ_API_KEY"]
    base_url: str = "https://api.groq.com/openai/v1"
    model: str = "llama-3.1-70b-versatile"  # Llama 70B на Groq
    timeout: int = 40  # сек
    max_retries: int = 2
    retry_backoff: float = 1.5
    temperature: float = 0.0
    max_tokens: int = 64
    user_label: str = "labeler"


class LLMClient:
    def __init__(self, cfg: Optional[LLMConfig] = None):
        self.cfg = cfg or LLMConfig()
        self.session = requests.Session()
        self.logger = logging.getLogger("llm_client")

    def _headers(self) -> Dict[str, str]:
        key = self.cfg.api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("Не задан GROQ_API_KEY (и не передан в LLMConfig.api_key)")
        return {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }

    def ask(self, prompt: str, system: Optional[str] = None, *,
            temperature: Optional[float] = None, max_tokens: Optional[int] = None) -> str:
        """Отправляет один чат-запрос и возвращает текст ответа.
        Бросает исключение только после исчерпания ретраев.
        """
        temperature = self.cfg.temperature if temperature is None else temperature
        max_tokens = self.cfg.max_tokens if max_tokens is None else max_tokens

        url = f"{self.cfg.base_url}/chat/completions"
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "user": self.cfg.user_label,
        }

        last_err: Optional[Exception] = None
        for attempt in range(1, self.cfg.max_retries + 2):
            try:
                resp = self.session.post(url, headers=self._headers(), data=json.dumps(payload), timeout=self.cfg.timeout)
                if resp.status_code == 401:
                    raise RuntimeError("401 Unauthorized: проверь GROQ_API_KEY")
                if resp.status_code >= 500:
                    raise RuntimeError(f"{resp.status_code} Server error: {resp.text[:200]}")
                resp.raise_for_status()
                data = resp.json()
                text = data["choices"][0]["message"]["content"].strip()
                return text
            except Exception as e:
                last_err = e
                wait = (self.cfg.retry_backoff ** (attempt - 1))
                self.logger.warning(f"LLM request failed (attempt {attempt}): {e}. Retry in {wait:.1f}s")
                time.sleep(wait)
        # если провалились все попытки
        assert last_err is not None
        raise last_err


# Утилита под наш формат ("<число> <комментарий>")
import re
_RESP_RE = re.compile(r"^\s*([123])(?:\s+(.+))?\s*$")


def ask_label_line(client: LLMClient, prompt: str, system: Optional[str] = None) -> str:
    """Гарантирует одно-строчный ответ. При невалидном формате — один мягкий повтор с уточнением.
    Возвращает строку вида: "3 Индейка" или "1 -".
    """
    out = client.ask(prompt, system=system)
    if _RESP_RE.match(out):
        return out
    # один ретрай с уточнением формата
    fix_prompt = prompt + "\n\nВНИМАНИЕ: выведи РОВНО одну строку вида '<число> <комментарий_или_->'."
    out2 = client.ask(fix_prompt, system=system)
    if _RESP_RE.match(out2):
        return out2
    # отдаём как есть — пусть верхний уровень решает, что делать
    return out2
