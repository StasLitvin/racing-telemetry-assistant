"""Опциональный клиент Yandex GPT для свободных вопросов."""
import openai
from config import config

SYSTEM_PROMPT = """Ты — инженер по настройке гоночного автомобиля FDR12 на симуляторе.
Тебе передают агрегированные метрики телеметрии и таблицу TEST-заездов с дельтами относительно BASE.

Правила:
1. Все цифры — только из переданного контекста. Не выдумывай времена кругов и температуры.
2. Понимание баланса: understeer_idx > 0 недостаточная поворачиваемость, < 0 избыточная.
3. Toe F: -0.32…0.28 (шаг 0.02). Toe R: -0.40…0.42 (шаг 0.02). BASE: Toe F=-0.11, Toe R=0.06.
4. Структура ответа: краткий вывод 3-5 цифр физическая интерпретация рекомендация.
5. Не упоминай pandas, parquet, код. Пиши на русском.
"""

class LLMClient:
    def __init__(self):
        self.enabled = bool(config.YANDEX_API_KEY and config.YANDEX_PROJECT_ID)
        if self.enabled:
            self.client = openai.OpenAI(
                api_key=config.YANDEX_API_KEY,
                base_url="https://rest-assistant.api.cloud.yandex.net/v1",
                project=config.YANDEX_PROJECT_ID,
            )

    async def ask(self, user_prompt: str, context: str) -> str:
        if not self.enabled:
            return "LLM не настроена. Установи YANDEX_API_KEY и YANDEX_PROJECT_ID в .env."
        try:
            resp = self.client.chat.completions.create(
                model=config.YANDEX_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"## Запрос:\n{user_prompt}\n\n## Контекст:\n{context}"},
                ],
                max_tokens=2000, temperature=0.3,
            )
            return resp.choices[0].message.content
        except Exception as e:
            return f"Ошибка LLM: {e}"
