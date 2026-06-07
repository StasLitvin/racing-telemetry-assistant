# Pish_zaezds — FDR12 Setup Assistant

Telegram-бот для анализа телеметрии гоночного болида (FDR12) и подбора настроек. Парсит CSV-логи MoTeC, разбивает заезд на круги, считает KPI и через «цифровой двойник» (гауссов процесс + байесовская оптимизация) даёт рекомендации по настройкам (например, схождение колёс). Ответы формулируются языковой моделью YandexGPT, результаты выгружаются в Excel.

Архитектура запроса: `detect_intent → engine.process_query → LLM → постобработка → Excel`.

## Файлы проекта

- `bot.py` — точка входа: Telegram-бот (python-telegram-bot), определение намерения, оркестрация анализа и ответа.
- `telemetry_engine.py` — ядро анализа: парсер MoTeC CSV, разбиение на круги, расчёт KPI, feature store, цифровой двойник, методы `process_query` / `get_statistics`.
- `telemetry_parser.py` — низкоуровневый разбор CSV телеметрии.
- `lap_analysis.py` — анализ кругов.
- `feature_store.py` / `build_feature_store.py` — формирование и сборка хранилища признаков.
- `digital_twin.py` — суррогатная модель на гауссовом процессе (scikit-learn) + байесовская оптимизация (по схождению), класс `Recommendation`.
- `llm_client.py` — клиент к YandexGPT (OpenAI-совместимый интерфейс).
- `config.py` — конфигурация через `.env` (токен Telegram, ключи Yandex, пути к данным и setup.xlsx).

## Технологии

python-telegram-bot, pandas, NumPy, scikit-learn (GaussianProcessRegressor, Matern/WhiteKernel), SciPy, YandexGPT, openpyxl.

## Настройка (`.env`)

```env
TELEGRAM_BOT_TOKEN=...
YANDEX_API_KEY=...
YANDEX_PROJECT_ID=...
YANDEX_MODEL=yandexgpt/latest
DATA_DIR=./data
CSV_DIR=./data/csv
SETUP_XLSX=./data/setup.xlsx
```

## Запуск

```bash
pip install python-telegram-bot pandas numpy scikit-learn scipy openai openpyxl python-dotenv
python bot.py
```

## Замечания

- Цифровой двойник обучается на агрегированных метриках push-кругов и предсказывает прирост по времени круга для разных настроек с оценкой неопределённости (σ).
- Для работы нужны исходные CSV-логи телеметрии в `CSV_DIR`.


## Зависимости

Зависимости проекта вынесены в `requirements.txt`. Установка:

```bash
pip install -r requirements.txt
```
