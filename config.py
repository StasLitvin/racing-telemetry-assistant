"""Конфигурация бота FDR12 Setup Assistant."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Config:

    TELEGRAM_BOT_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN', '')

    YANDEX_API_KEY    = os.getenv('YANDEX_API_KEY', '')
    YANDEX_PROJECT_ID = os.getenv('YANDEX_PROJECT_ID', '')
    YANDEX_MODEL      = os.getenv('YANDEX_MODEL', 'yandexgpt/latest')
    YANDEX_PROMPT_ID  = os.getenv('YANDEX_PROMPT_ID', '')

    DATA_DIR      = Path(os.getenv('DATA_DIR', './data'))
    CSV_DIR       = Path(os.getenv('CSV_DIR', './data/csv'))
    SETUP_XLSX    = Path(os.getenv('SETUP_XLSX', './data/setup.xlsx'))
    FEATURE_STORE = Path(os.getenv('FEATURE_STORE', './data/features.parquet'))

    ADMIN_IDS = [
        int(x.strip()) for x in os.getenv('ADMIN_IDS', '').split(',')
        if x.strip().isdigit()
    ]

    TOP_K_RESULTS = int(os.getenv('TOP_K_RESULTS', '10'))

    BASE_TOE_F   = -0.11
    BASE_TOE_R   =  0.06
    TOE_F_BOUNDS = (-0.32, 0.28)
    TOE_R_BOUNDS = (-0.40, 0.42)
    TOE_STEP     = 0.02

config = Config()
