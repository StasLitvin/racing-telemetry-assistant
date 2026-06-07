"""
FDR12 Setup Assistant — Telegram-бот.
Архитектурно: detect_intent engine.process_query LLM постобработка Excel.
"""
import os
import asyncio
import logging
import re
from io import BytesIO
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import openai
from dotenv import load_dotenv
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application, CommandHandler, MessageHandler,
    CallbackQueryHandler, filters, ContextTypes,
)
from telegram.error import RetryAfter, BadRequest

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from config import config
from telemetry_engine import TelemetryEngine

load_dotenv()
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s [%(levelname)s] %(message)s')
log = logging.getLogger('fdr12_bot')

yandex_client = openai.OpenAI(
    api_key=config.YANDEX_API_KEY,
    base_url="https://llm.api.cloud.yandex.net/v1",
    project=config.YANDEX_PROJECT_ID,
) if config.YANDEX_API_KEY else None

engine = TelemetryEngine()

def detect_user_intent(query: str) -> Dict:
    q = query.lower()
    intent = {
        'wants_capabilities': False,
        'wants_run_detail':   False,
        'wants_compare':      False,
        'wants_recommend':    False,
        'wants_best':         False,
        'wants_overview':     False,
        'wants_balance':      False,
        'wants_temperature':  False,
        'wants_speed':        False,
    }
    intent['wants_capabilities'] = bool(re.search(
        r'(что\s+ты\s+умеешь|на\s+как(их|ие)\s+вопрос|твои\s+возможн|'
        r'чем\s+помож|справк|^help$|команд)', q))
    intent['wants_compare'] = bool(re.search(r'сравн|vs|против|compare', q))
    intent['wants_recommend'] = bool(re.search(
        r'рекоменд|посовету|следующ|оптим|какое\s+схожд|что\s+попроб', q))
    intent['wants_best'] = bool(re.search(r'(топ|лучш|best|top)', q))
    intent['wants_run_detail'] = bool(re.search(
        r'(?:run|заезд)\s*\d+|расскаж.*(run|заезд)', q))
    intent['wants_overview'] = bool(re.search(
        r'(сводк|общ.*статист|обзор|все\s+заезд|все\s+runs)', q))
    intent['wants_balance'] = bool(re.search(
        r'(баланс|недост|избыт|understeer|oversteer|снос|занос|поворач)', q))
    intent['wants_temperature'] = bool(re.search(
        r'(температ|tyre|шин\w*\s+темп|перегрев)', q))
    intent['wants_speed'] = bool(re.search(r'(скорост|speed|км/ч|kmh)', q))
    return intent

SYSTEM_PROMPT = """Ты — инженер по настройке гоночного автомобиля FDR12 на симуляторе.

## ГЛАВНЫЕ ПРАВИЛА:

### 1. ФОКУС НА ВОПРОСЕ
- Отвечай СТРОГО на заданный вопрос. Не добавляй лишнюю информацию.
- Все цифры — ТОЛЬКО из переданного контекста. Не выдумывай времена кругов, температуры, углы скольжения.
- Если в контексте нет нужных данных — честно скажи об этом.

### 2. ДОМЕННЫЕ ЗНАНИЯ
- Понимание баланса: understeer_idx > 0 недостаточная поворачиваемость, < 0 избыточная.
- Toe F: -0.32…0.28 (шаг 0.02). Toe R: -0.40…0.42 (шаг 0.02).
- BASE: Toe F = -0.11°, Toe R = +0.06°.
- Заезды 2-20: 12 кругов = 1 out + 8 push + 3 cooldown. Заезды 21+: 8 push.

### 3. СТРУКТУРА ОТВЕТА
- Краткий вывод (1 фраза).
- 3-5 ключевых цифр.
- Физическая интерпретация (почему так).
- Рекомендация (если уместно).

### 4. ФОРМАТ
- НЕ используй markdown-таблицы — данные пойдут отдельным Excel-файлом.
- Используй списки и «**Параметр:** значение».
- Пиши ТОЛЬКО на русском. Технические термины — общепринятые.
- НЕ упоминай pandas, parquet, GP, BO, код.

### 5. КРАТКОСТЬ
- Максимум 2500 символов.
- Не повторяйся, не «раздувай» ответ общими фразами.
"""

def build_intent_instruction(intent: Dict, query: str) -> str:
    inst = []
    if intent['wants_compare']:
        inst.append("Пользователь просит СРАВНЕНИЕ. Дай короткий вывод о том, "
                    "какой сетап лучше и почему — на основе цифр в контексте.")
    if intent['wants_recommend']:
        inst.append("Пользователь хочет РЕКОМЕНДАЦИЮ. Объясни предложенный "
                    "Toe F / Toe R и риски (σ).")
    if intent['wants_best']:
        inst.append("Пользователь просит ТОП. Перечисли с дельтами и кратким "
                    "комментарием по характеру (понимание баланса).")
    if intent['wants_run_detail']:
        inst.append("Пользователь хочет ДЕТАЛИ ЗАЕЗДА. Дай оценку: время, "
                    "баланс, температуры, что характеризует сетап.")
    if intent['wants_balance']:
        inst.append("Сделай акцент на БАЛАНСЕ: understeer/oversteer и причинах.")
    if intent['wants_temperature']:
        inst.append("Сделай акцент на ТЕМПЕРАТУРАХ ШИН и их распределении.")
    return '\n'.join(inst)

@dataclass
class ExtractedTable:
    title: str
    headers: List[str]
    rows: List[List[str]]

def tables_from_engine(engine_tables: List[Dict]) -> List[ExtractedTable]:
    out = []
    for t in engine_tables or []:
        out.append(ExtractedTable(
            title=t.get('title', 'Таблица'),
            headers=t.get('headers', []),
            rows=[[str(c) for c in r] for r in t.get('rows', [])],
        ))
    return out

def create_results_excel(query: str,
                          tables: Optional[List[ExtractedTable]] = None,
                          stats: Optional[Dict] = None) -> BytesIO:
    wb = Workbook()
    header_fill = PatternFill(start_color="2B579A", end_color="2B579A", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    data_font   = Font(size=10)
    thin = Border(*[Side(style='thin', color='B0B0B0')]*4)
    wrap = Alignment(wrap_text=True, vertical="top")
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)

    def style_header(ws, n):
        for col in range(1, n + 1):
            c = ws.cell(row=1, column=col)
            c.fill = header_fill; c.font = header_font
            c.alignment = center; c.border = thin

    def style_cell(ws, r, c):
        cell = ws.cell(row=r, column=c)
        cell.font = data_font; cell.alignment = wrap; cell.border = thin
        if r % 2 == 0:
            cell.fill = PatternFill(start_color="F2F2F2",
                                    end_color="F2F2F2", fill_type="solid")

    ws = wb.active
    ws.title = "Запрос"
    ws.cell(row=1, column=1, value="Исходный запрос:").font = Font(bold=True)
    ws.cell(row=2, column=1, value=query)
    ws.cell(row=4, column=1, value="Дата:").font = Font(bold=True)
    ws.cell(row=5, column=1, value=datetime.now().strftime("%d.%m.%Y %H:%M"))
    if stats:
        ws.cell(row=7, column=1, value="Статистика базы:").font = Font(bold=True)
        i = 8
        for k, v in stats.items():
            ws.cell(row=i, column=1, value=f"{k}: {v}")
            i += 1
    ws.column_dimensions['A'].width = 70

    for idx, t in enumerate(tables or [], 1):
        title = re.sub(r'[\\/*?\[\]:]', '', t.title)[:28] or f"Таблица {idx}"
        if title in [w.title for w in wb.worksheets]:
            title = f"{title} ({idx})"
        ws_t = wb.create_sheet(title=title[:31])
        for col, h in enumerate(t.headers, 1):
            ws_t.cell(row=1, column=col, value=h)
        style_header(ws_t, len(t.headers))
        for ri, row in enumerate(t.rows, 2):
            for ci, val in enumerate(row, 1):
                ws_t.cell(row=ri, column=ci, value=val)
                style_cell(ws_t, ri, ci)
        for ci in range(1, len(t.headers) + 1):
            mx = len(str(t.headers[ci - 1]))
            for row in t.rows:
                if ci - 1 < len(row):
                    mx = max(mx, len(str(row[ci - 1])))
            ws_t.column_dimensions[get_column_letter(ci)].width = min(mx + 4, 50)
        ws_t.auto_filter.ref = ws_t.dimensions
        ws_t.freeze_panes = "A2"

    out = BytesIO()
    wb.save(out)
    out.seek(0)
    return out

def truncate_text(text: str, max_length: int = 4000) -> str:
    if len(text) <= max_length:
        return text
    cut = text[:max_length].rfind('\n\n')
    if cut > max_length * 0.6:
        return text[:cut] + "\n\n_Ответ сокращён._"
    return text[:max_length] + "\n\n_Ответ сокращён._"

async def safe_edit_message(message, text: str,
                             parse_mode: str = None,
                             max_retries: int = 3) -> bool:
    for _ in range(max_retries):
        try:
            await message.edit_text(text[:4096], parse_mode=parse_mode,
                                     disable_web_page_preview=True)
            return True
        except RetryAfter as e:
            await asyncio.sleep(e.retry_after + 1)
        except BadRequest as e:
            if "message is not modified" in str(e).lower():
                return True
            if "can't parse entities" in str(e).lower():
                try:
                    await message.edit_text(text[:4096],
                                             disable_web_page_preview=True)
                    return True
                except Exception:
                    pass
            return False
        except Exception:
            return False
    return False

async def safe_send_document(update: Update, document: BytesIO,
                              filename: str, caption: str = None) -> bool:
    try:
        await update.message.reply_document(
            document=document, filename=filename,
            caption=caption[:1024] if caption else None,
        )
        return True
    except RetryAfter as e:
        await asyncio.sleep(e.retry_after + 1)
        document.seek(0)
        await update.message.reply_document(
            document=document, filename=filename,
            caption=caption[:1024] if caption else None,
        )
        return True
    except Exception as e:
        log.error(f"Document error: {e}")
        return False

async def generate_response(query: str, context_str: str,
                             query_type: str, intent: Dict) -> str:
    if yandex_client is None:
        return ("LLM не настроен. Заполните YANDEX_API_KEY и "
                "YANDEX_PROJECT_ID в .env.")

    intent_inst = build_intent_instruction(intent, query)
    user_prompt = f"""## Запрос пользователя:
{query}

## Тип запроса: {query_type}

## Специальные инструкции:
{intent_inst}

## Контекст из телеметрии:
{context_str if context_str else 'Нет данных.'}

Сформируй ответ строго по правилам и контексту."""

    try:
        if config.YANDEX_PROMPT_ID:
            with yandex_client.responses.stream(
                model=config.YANDEX_MODEL,
                prompt={"id": config.YANDEX_PROMPT_ID},
                input=user_prompt,
            ) as stream:
                resp = ""
                for ev in stream:
                    if ev.type == "response.output_text.delta":
                        resp += ev.delta
                return resp
        else:
            r = yandex_client.chat.completions.create(
                model=config.YANDEX_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=2500, temperature=0.3,
            )
            return r.choices[0].message.content
    except Exception as e:
        log.exception("LLM error")
        return f"Ошибка LLM: {e}"

CAPABILITIES_TEXT = """**FDR12 Setup Assistant**

Анализирую телеметрию заездов и помогаю подбирать схождение через цифровой двойник.

**АНАЛИЗ ЗАЕЗДОВ**
• «Расскажи про run 4» — отчёт по заезду
• /runs — все заезды списком
• /run N — отчёт по N

**СРАВНЕНИЕ**
• «Сравни 4 и 6» / /compare 4 6

**ТОП-СЕТАПОВ**
• «Лучшие сетапы» / /best

**РЕКОМЕНДАЦИЯ**
• «Посоветуй сетап» / /recommend
  (Bayesian Optimization следующий toe + σ + EI)

**СВОДКА**
• /report — общая статистика
• /stats — кратко

**АДМИН**
• /rebuild — пересобрать feature store

**СВОБОДНЫЕ ВОПРОСЫ**
• «Почему run 16 такой медленный?»
• «Как влияет передний toe на баланс?»
• «Какой TEST дал лучший прирост и почему?»
• «Стабильны ли BASE-заезды?»

**ДАННЫЕ**
• До 59 заездов BASE/TEST поочерёдно
• Меняется: Toe F (-0.32…0.28°), Toe R (-0.40…0.42°)
• BASE: Toe F=-0.11°, Toe R=+0.06°
• Каждый заезд: 12 кругов (1 out + 8 push + 3 cool); 21+ — 8 push
• Телеметрия 20 Гц
"""

async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "**FDR12 Setup Assistant**\n\n"
        "Анализ телеметрии и подбор схождения.\n"
        "Напишите вопрос или используйте /help.",
        parse_mode='Markdown',
    )

async def cmd_help(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(CAPABILITIES_TEXT, parse_mode='Markdown')

async def cmd_stats(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    s = engine.get_statistics()
    if not s.get('initialized'):
        await update.message.reply_text(
            "База не инициализирована. /rebuild")
        return
    txt = (
        f"**Статистика**\n\n"
        f"Заездов: {s['total_runs']}\n"
        f"Кругов: {s['total_laps']} (push: {s['push_laps']})\n"
        f"TEST с парами BASE: {s['test_with_base']}\n"
        f"GP-модель: {'обучена ' if s['gp_trained'] else 'нет '}"
    )
    await update.message.reply_text(txt, parse_mode='Markdown')

async def cmd_runs(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    fake_msg = "сводка"
    await _process(update, ctx, fake_msg)

async def cmd_run(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not ctx.args:
        await update.message.reply_text("Использование: /run <номер>")
        return
    await _process(update, ctx, f"расскажи про run {ctx.args[0]}")

async def cmd_compare(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if len(ctx.args) < 2:
        await update.message.reply_text("Использование: /compare <A> <B>")
        return
    await _process(update, ctx, f"сравни {ctx.args[0]} и {ctx.args[1]}")

async def cmd_best(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await _process(update, ctx, "топ лучших сетапов")

async def cmd_recommend(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await _process(update, ctx, "посоветуй сетап")

async def cmd_report(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await _process(update, ctx, "общая сводка")

async def cmd_rebuild(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if config.ADMIN_IDS and update.effective_user.id not in config.ADMIN_IDS:
        await update.message.reply_text("Нет прав.")
        return
    msg = await update.message.reply_text(
        "Пересборка индекса... Это может занять несколько минут."
    )
    try:
        loop = asyncio.get_event_loop()
        success = await loop.run_in_executor(
            None, lambda: engine.initialize(force_rebuild=True)
        )
        if success:
            s = engine.get_statistics()
            await msg.edit_text(
                f"**Готово!**\n\n"
                f"Заездов: {s['total_runs']}\n"
                f"Кругов: {s['total_laps']} (push: {s['push_laps']})\n"
                f"TEST с парами BASE: {s['test_with_base']}\n"
                f"GP: {'ok ' if s['gp_trained'] else 'нет '}",
                parse_mode='Markdown',
            )
        else:
            await msg.edit_text("Ошибка пересборки. Проверьте логи.")
    except Exception as e:
        log.exception("rebuild")
        await msg.edit_text(f"Ошибка: {e}")

async def _process(update: Update, ctx: ContextTypes.DEFAULT_TYPE,
                    user_message: str):
    user_id = update.effective_user.id
    log.info(f"[{user_id}]: {user_message[:100]}")

    if not engine.is_initialized:
        await update.message.reply_text(
            "База не инициализирована. Используйте /rebuild"
        )
        return

    status = await update.message.reply_text("Анализирую...")

    try:

        intent = detect_user_intent(user_message)
        log.info(f"intent: {[k for k, v in intent.items() if v]}")

        if intent['wants_capabilities']:
            await safe_edit_message(status, CAPABILITIES_TEXT,
                                     parse_mode='Markdown')
            return

        await safe_edit_message(status, "Извлекаю данные...")
        qres = engine.process_query(user_message)
        if not qres.get('success'):
            await safe_edit_message(
                status, f"{qres.get('error', 'Неизвестная ошибка')}"
            )
            return

        if qres['query_type'] == 'capabilities':
            await safe_edit_message(status, CAPABILITIES_TEXT,
                                     parse_mode='Markdown')
            return

        context_str = qres.get('context', '')
        engine_tables = qres.get('tables', [])

        await safe_edit_message(status, "Формирую ответ...")
        llm_resp = await generate_response(
            user_message, context_str, qres['query_type'], intent
        )

        final = truncate_text(llm_resp, 4000)

        ok = await safe_edit_message(status, final, parse_mode='Markdown')
        if not ok:
            await safe_edit_message(status, final)

        all_tables = tables_from_engine(engine_tables)
        if all_tables:
            await asyncio.sleep(0.5)
            try:
                xlsx = create_results_excel(
                    query=user_message,
                    tables=all_tables,
                    stats=engine.get_statistics(),
                )
                caption = f"Данные: {len(all_tables)} табл."
                await safe_send_document(
                    update, xlsx,
                    f"fdr12_{qres['query_type']}.xlsx",
                    caption,
                )
            except Exception as e:
                log.error(f"excel: {e}")

        log.info(f"Ответ отправлен [{user_id}]")

    except Exception as e:
        log.exception("handle")
        await asyncio.sleep(1)
        try:
            await update.message.reply_text(
                "Произошла ошибка. Попробуйте переформулировать."
            )
        except Exception:
            pass

async def handle_message(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await _process(update, ctx, update.message.text or '')

async def post_init(application):
    log.info("Инициализация TelemetryEngine...")
    loop = asyncio.get_event_loop()
    success = await loop.run_in_executor(None, engine.initialize)
    if success:
        s = engine.get_statistics()
        log.info(f"Готово: {s['total_runs']} заездов, "
                  f"{s['total_laps']} кругов, "
                  f"GP={'ok' if s['gp_trained'] else 'нет'}")
    else:
        log.warning("Engine не загружен. Выполните /rebuild от админа.")

def main():
    if not config.TELEGRAM_BOT_TOKEN:
        print("TELEGRAM_BOT_TOKEN не задан в .env")
        return

    app = Application.builder().token(config.TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start",     cmd_start))
    app.add_handler(CommandHandler("help",      cmd_help))
    app.add_handler(CommandHandler("stats",     cmd_stats))
    app.add_handler(CommandHandler("runs",      cmd_runs))
    app.add_handler(CommandHandler("run",       cmd_run))
    app.add_handler(CommandHandler("compare",   cmd_compare))
    app.add_handler(CommandHandler("best",      cmd_best))
    app.add_handler(CommandHandler("recommend", cmd_recommend))
    app.add_handler(CommandHandler("report",    cmd_report))
    app.add_handler(CommandHandler("rebuild",   cmd_rebuild))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    app.post_init = post_init

    print("=" * 50)
    print(" FDR12 SETUP ASSISTANT")
    print("=" * 50)
    print(f"CSV:   {config.CSV_DIR}")
    print(f"XLSX:  {config.SETUP_XLSX}")
    print(f"Store: {config.FEATURE_STORE}")
    print(f"LLM:   {config.YANDEX_MODEL if yandex_client else 'disabled'}")
    print("=" * 50)

    app.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == '__main__':
    main()
