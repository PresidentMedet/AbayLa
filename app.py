from flask import Flask, render_template, request, jsonify, session, Response
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
from gamble_analyzer import analyze_session
import json
import numpy as np
from ml.model import GambleClassifier
import os
import requests

# ─── API КЛЮЧИ — ТОЛЬКО из переменных окружения (не хардкодить!) ─────────────
# Создай файл .env и добавь туда ключи, или экспортируй перед запуском:
#   export TELEGRAM_TOKEN=xxxxxx
#   export GROQ_API_KEY=gsk_xxxx
#   export ELEVENLABS_API_KEY=xxxx
TELEGRAM_TOKEN    = os.environ.get('TELEGRAM_TOKEN', '')
GROQ_API_KEY      = os.environ.get('GROQ_API_KEY', '')
ELEVENLABS_API_KEY = os.environ.get('ELEVENLABS_API_KEY', '')

ELEVENLABS_VOICE_ID = "pNInz6obpgDQGcFmaJgB"
ELEVENLABS_MODEL    = "eleven_multilingual_v2"

# ─── TELEGRAM ─────────────────────────────────────────────────────────────────
TELEGRAM_API = f'https://api.telegram.org/bot{TELEGRAM_TOKEN}'
registered_parents = set()  # НЕ хардкодим ID — они загружаются из БД при старте


def send_telegram(chat_id, text):
    if not TELEGRAM_TOKEN:
        print('[Telegram] TELEGRAM_TOKEN не задан — пропускаем отправку')
        return
    try:
        requests.post(f'{TELEGRAM_API}/sendMessage', json={
            'chat_id': chat_id,
            'text': text,
            'parse_mode': 'HTML'
        }, timeout=5)
    except Exception as e:
        print(f'Telegram error: {e}')


def build_notification_message(patient_name, risk_label, risk_level):
    """Строит красивое Telegram-сообщение с результатом диагностики."""
    risk_emojis = {0: '✅', 1: '⚠️', 2: '🔶', 3: '🚨'}
    emoji = risk_emojis.get(risk_level, '❓')
    recommendations = {
        0: 'Признаков игровой зависимости не выявлено. Продолжайте наблюдение.',
        1: 'Выявлена зона риска. Рекомендуется беседа и ограничение доступа к азартным играм.',
        2: 'Средняя зависимость. Необходима консультация специалиста и контроль финансов.',
        3: 'Тяжёлая зависимость! Срочно обратитесь к психиатру-наркологу. Ограничьте доступ к деньгам и интернету.'
    }
    return f"""{emoji} <b>GambleGuard AI — Результаты диагностики</b>

👤 <b>Пациент:</b> {patient_name}
📊 <b>Степень риска:</b> {risk_label}

💡 <b>Рекомендация:</b>
{recommendations.get(risk_level, '')}

🔗 Для прохождения терапии обратитесь в диагностический центр.

<i>Автоматическое сообщение системы GambleGuard AI</i>"""


def notify_all_registered_parents(patient_name, risk_label, risk_level):
    """Уведомляет всех зарегистрированных подписчиков из БД."""
    message = build_notification_message(patient_name, risk_label, risk_level)
    try:
        subs = TelegramSubscriber.query.all()
        for s in subs:
            send_telegram(s.chat_id, message)
    except Exception as e:
        print(f'notify_all error: {e}')


def notify_specific_contact(contact: str, patient_name: str, risk_label: str, risk_level: int):
    """
    Уведомляет конкретного родителя по контакту из формы.
    Поддерживает: числовой chat_id, @username (если пользователь уже написал боту /start).
    """
    if not contact:
        return

    message = build_notification_message(patient_name, risk_label, risk_level)

    # Числовой chat_id — отправляем напрямую
    clean = contact.strip().lstrip('@')
    if clean.lstrip('-').isdigit():
        send_telegram(clean, message)
        print(f'[Telegram] Уведомление отправлено на chat_id={clean}')
    else:
        # @username — сохраняем в pending, бот сам отправит когда пользователь напишет /start
        try:
            pending = TelegramPending(username=clean, patient_name=patient_name,
                                      risk_label=risk_label, risk_level=risk_level)
            db.session.add(pending)
            db.session.commit()
            print(f'[Telegram] Pending уведомление для @{clean} — ожидаем /start от пользователя')
        except Exception as e:
            print(f'[Telegram] Pending save error: {e}')


# ─── FLASK ────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'gambleguard_secret_2024_change_in_prod')
app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DATABASE_URL', 'sqlite:///gambleguard.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Глобальный кэш последнего анализа (in-memory)
last_analysis_result = {}


# ─── МОДЕЛИ БД ────────────────────────────────────────────────────────────────
class Patient(db.Model):
    id         = db.Column(db.Integer, primary_key=True)
    name       = db.Column(db.String(100))
    age        = db.Column(db.Integer)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    game_data  = db.Column(db.Text)
    heart_data = db.Column(db.Text)
    risk_level = db.Column(db.Integer)
    risk_label = db.Column(db.String(50))
    sessions   = db.relationship('TherapySession', backref='patient', lazy=True)


class TherapySession(db.Model):
    id         = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey('patient.id'))
    messages   = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class TelegramSubscriber(db.Model):
    """Родители/близкие, подписавшиеся через бота командой /start."""
    id         = db.Column(db.Integer, primary_key=True)
    chat_id    = db.Column(db.String(50), unique=True, nullable=False)
    first_name = db.Column(db.String(100))
    added_at   = db.Column(db.DateTime, default=datetime.utcnow)


class TelegramPending(db.Model):
    """Pending уведомления для @username до того как они написали боту /start."""
    id           = db.Column(db.Integer, primary_key=True)
    username     = db.Column(db.String(100))
    patient_name = db.Column(db.String(100))
    risk_label   = db.Column(db.String(50))
    risk_level   = db.Column(db.Integer)
    created_at   = db.Column(db.DateTime, default=datetime.utcnow)
    sent         = db.Column(db.Boolean, default=False)


# ─── МАРШРУТЫ (страницы) ──────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/game')
def game():
    return render_template('game.html')


@app.route('/result')
def result():
    patient_id = session.get('patient_id')
    if not patient_id:
        return render_template('result.html', patient=None)
    patient = Patient.query.get(patient_id)
    return render_template('result.html', patient=patient)


@app.route('/therapy')
def therapy():
    patient_id = session.get('patient_id')
    patient = Patient.query.get(patient_id) if patient_id else None
    return render_template('therapy.html', patient=patient)


@app.route('/treatment')
def treatment():
    patient_id = session.get('patient_id')
    patient = Patient.query.get(patient_id) if patient_id else None
    return render_template('treatment_plan.html', patient=patient)


@app.route('/dashboard')
def dashboard():
    patients = Patient.query.order_by(Patient.created_at.desc()).all()
    return render_template('dashboard.html', patients=patients)


# ─── TELEGRAM WEBHOOK ─────────────────────────────────────────────────────────
@app.route('/telegram_webhook', methods=['POST'])
def telegram_webhook():
    data = request.json
    if 'message' not in data:
        return jsonify({'ok': True})

    chat_id    = str(data['message']['chat']['id'])
    text       = data['message'].get('text', '')
    first_name = data['message']['from'].get('first_name', 'Родитель')
    username   = data['message']['from'].get('username', '')

    if text == '/start':
        # Сохраняем подписчика в БД (не в памяти!)
        existing = TelegramSubscriber.query.filter_by(chat_id=chat_id).first()
        if not existing:
            sub = TelegramSubscriber(chat_id=chat_id, first_name=first_name)
            db.session.add(sub)
            db.session.commit()

        send_telegram(chat_id, f"""👋 Здравствуйте, {first_name}!

Вы подключены к системе <b>GambleGuard AI</b>.

Вы будете получать уведомления о результатах диагностики ваших близких на игровую зависимость.

✅ Ваш профиль сохранён. Ожидайте уведомлений.""")

        # Проверяем pending уведомления для этого username
        if username:
            pending_list = TelegramPending.query.filter_by(username=username, sent=False).all()
            for p in pending_list:
                msg = build_notification_message(p.patient_name, p.risk_label, p.risk_level)
                send_telegram(chat_id, msg)
                p.sent = True
            if pending_list:
                db.session.commit()

    elif text == '/stop':
        sub = TelegramSubscriber.query.filter_by(chat_id=chat_id).first()
        if sub:
            db.session.delete(sub)
            db.session.commit()
        send_telegram(chat_id, '❌ Вы отписались от уведомлений GambleGuard AI.')

    elif text == '/help':
        send_telegram(chat_id, """ℹ️ <b>GambleGuard AI</b>

/start — Подключиться к уведомлениям
/stop — Отключить уведомления

Горячая линия: <b>8-800-2000-122</b>""")

    return jsonify({'ok': True})


# ─── API: АНАЛИЗ СЕССИИ ───────────────────────────────────────────────────────
@app.route('/api/analyze', methods=['POST'])   # ИСПРАВЛЕНО: был задублирован декоратор
def analyze():
    global last_analysis_result
    data = request.json

    game_metrics    = data.get('game_metrics', {})
    heart_metrics   = data.get('heart_metrics', {})
    emotion_metrics = data.get('emotion_metrics', {})
    patient_info    = data.get('patient_info', {})

    # Гибридный анализ: ML + Groq LLM
    result = analyze_session(game_metrics, heart_metrics, emotion_metrics, groq_api_key=GROQ_API_KEY)

    name           = patient_info.get('name', 'Аноним')
    age            = patient_info.get('age', 0)
    parent_contact = patient_info.get('parent_contact', '').strip()

    # Сохраняем пациента в БД
    patient = Patient(
        name=name, age=age,
        game_data=json.dumps(game_metrics),
        heart_data=json.dumps(heart_metrics),
        risk_level=result['risk_level'],
        risk_label=result['risk_label']
    )
    db.session.add(patient)
    db.session.commit()
    session['patient_id'] = patient.id

    last_analysis_result = {
        'risk_level':         result['risk_level'],
        'confidence':         result['confidence'],
        'risk_label':         result['risk_label'],
        'name':               name,
        'age':                age,
        'rounds':             len(game_metrics.get('bets', [])),
        'features':           result['features'],
        'feature_importance': result['feature_importance'],
        'vote_distribution':  result['vote_distribution'],
        'analysis_mode':      result.get('analysis_mode', 'ml_only'),
        'llm_observations':   result.get('llm_observations', []),
        'behavioral_pattern': result.get('behavioral_pattern', ''),
        'reasoning':          result.get('reasoning', ''),
        'dsm5_criteria':      result.get('dsm5_criteria', 0),
    }

    # Уведомления Telegram
    notify_all_registered_parents(name, result['risk_label'], result['risk_level'])
    if parent_contact:
        notify_specific_contact(parent_contact, name, result['risk_label'], result['risk_level'])

    return jsonify({
        'success':           True,
        'patient_id':        patient.id,
        'risk_level':        result['risk_level'],
        'risk_label':        result['risk_label'],
        'confidence':        result['confidence'],
        'feature_importance': result['feature_importance'],
    })


@app.route('/api/last_result')
def last_result():
    global last_analysis_result
    if last_analysis_result:
        return jsonify(last_analysis_result)
    return jsonify({'error': 'no_result'}), 404


# ─── API: ЧАТ (КПТ-ТЕРАПЕВТ) ─────────────────────────────────────────────────
@app.route('/api/chat', methods=['POST'])
def chat():
    if not GROQ_API_KEY:
        return jsonify({'reply': 'Groq API ключ не настроен. Добавьте GROQ_API_KEY в переменные окружения.'}), 503

    from groq import Groq
    data         = request.json
    user_message = data.get('message', '')
    history      = data.get('history', [])
    patient_id   = session.get('patient_id')
    patient      = Patient.query.get(patient_id) if patient_id else None

    # ── ИСПРАВЛЕНИЕ: используем risk_label из БД пациента, не дефолт ──
    if patient:
        risk_label = patient.risk_label
        risk_level = patient.risk_level
    else:
        risk_label = 'неизвестна'
        risk_level = 0

    # Адаптируем тон терапевта под реальный уровень риска
    urgency_note = {
        0: 'Пациент в норме. Поддерживай и укрепляй здоровые привычки.',
        1: 'Зона риска. Мягко исследуй паттерны поведения, не пугай.',
        2: 'Средняя зависимость. Используй техники КПТ, предлагай конкретные шаги.',
        3: 'ТЯЖЁЛАЯ ЗАВИСИМОСТЬ. Настоятельно рекомендуй профессиональную помощь. Дай номер горячей линии.'
    }.get(risk_level, '')

    client = Groq(api_key=GROQ_API_KEY)
    system_prompt = f"""Ты — профессиональный психотерапевт КПТ по игровой зависимости.
Степень риска пациента: {risk_label} (уровень {risk_level}/3)
{urgency_note}
Говори тепло, без осуждения. Используй техники КПТ.
При кризисе давай номер: 8-800-2000-122
Отвечай кратко (3-5 предложений). Язык: русский."""

    messages = [{"role": "system", "content": system_prompt}]
    for msg in history[-10:]:
        messages.append({"role": msg['role'], "content": msg['content']})
    messages.append({"role": "user", "content": user_message})

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        max_tokens=300,
        temperature=0.7
    )
    reply = response.choices[0].message.content

    if patient:
        ts = TherapySession(patient_id=patient.id, messages=json.dumps(
            history + [{"role": "user", "content": user_message},
                       {"role": "assistant", "content": reply}]
        ))
        db.session.add(ts)
        db.session.commit()

    return jsonify({'reply': reply})


# ─── API: ПЛАН ЛЕЧЕНИЯ ────────────────────────────────────────────────────────
@app.route('/api/treatment_plan', methods=['POST'])
def treatment_plan():
    if not GROQ_API_KEY:
        return jsonify({'error': 'Groq API ключ не настроен'}), 503

    from groq import Groq

    patient_id = session.get('patient_id')
    patient    = Patient.query.get(patient_id) if patient_id else None

    if not patient:
        return jsonify({'error': 'Пациент не найден'}), 404

    game_data  = json.loads(patient.game_data or '{}')
    heart_data = json.loads(patient.heart_data or '{}')

    # ── ИСПРАВЛЕНИЕ: берём risk_level/label из ОБЪЕКТА ПАЦИЕНТА в БД ──
    # Раньше могло использоваться глобальное last_analysis_result, 
    # которое перезаписывается при каждом новом анализе
    actual_risk_level = patient.risk_level
    actual_risk_label = patient.risk_label

    patient_profile = f"""
ДАННЫЕ ПАЦИЕНТА:
- Имя: {patient.name}
- Возраст: {patient.age} лет
- Уровень риска: {actual_risk_label} (уровень {actual_risk_level}/3)

ПОВЕДЕНЧЕСКИЕ МЕТРИКИ (из игровой сессии):
- Импульсивность: {game_data.get('impulsivity', 0):.1f}/10
- Погоня за проигрышем (chasing): {game_data.get('chasing_losses', 0):.1f}/10
- Эскалация ставок: {game_data.get('bet_escalation', 0):.1f}/10
- Игнорирование потерь: {game_data.get('loss_ignoring', 0):.1f}/10
- Скорость принятия решений (сек): {game_data.get('decision_speed', 3):.1f}
- Макс. ставка / начальный баланс: {game_data.get('max_bet_ratio', 0):.2f}
- Количество раундов: {game_data.get('rounds_played', 0)}

БИОМЕТРИЧЕСКИЕ ДАННЫЕ (пульс):
- Средний пульс: {heart_data.get('avg_hr', 75):.0f} уд/мин
- Максимальный пульс: {heart_data.get('max_hr', 90):.0f} уд/мин
- Вариабельность пульса (HRV): {heart_data.get('hrv', 20):.1f} мс
"""

    client = Groq(api_key=GROQ_API_KEY)

    # ── ИСПРАВЛЕНИЕ: если риск 0 (Норма) — план должен говорить "всё хорошо"
    if actual_risk_level == 0:
        prevention_note = """ВАЖНО: Пациент показал НОРМАЛЬНЫЕ результаты — зависимости НЕ выявлено.
План должен быть ПРОФИЛАКТИЧЕСКИМ, не лечебным.
Начни с позитивного подтверждения здоровых привычек."""
    else:
        prevention_note = f"""Пациент показал уровень риска {actual_risk_level}/3 — {actual_risk_label}.
Составь конкретный план лечения соответствующей интенсивности."""

    system_prompt = f"""Ты — ведущий клинический психолог по лудомании.
Используешь протоколы доказательной КПТ.
{prevention_note}
Отвечай ТОЛЬКО на русском языке. Формат ответа: строго JSON без markdown."""

    user_prompt = f"""На основе данных пациента составь персональный план.

{patient_profile}

Верни ТОЛЬКО валидный JSON (без ```json и без markdown):
{{
  "summary": "2-3 предложения — персональный вывод по этому пациенту, упоминая его конкретные показатели",
  "key_risks": [
    {{"factor": "название фактора", "value": "конкретное значение", "interpretation": "что это означает"}}
  ],
  "phases": [
    {{
      "number": 1,
      "title": "название фазы",
      "weeks": "Нед. X-Y",
      "basis": "клинический протокол",
      "items": ["задача 1", "задача 2", "задача 3"]
    }}
  ],
  "priority_techniques": [
    {{"name": "техника", "why": "почему именно эта техника нужна этому пациенту", "steps": ["шаг 1", "шаг 2"]}}
  ],
  "weekly_schedule": {{
    "monday": "упражнение",
    "wednesday": "упражнение",
    "friday": "упражнение",
    "weekend": "упражнение"
  }},
  "red_flags": ["тревожный сигнал 1", "сигнал 2"],
  "success_metrics": ["критерий успеха 1", "критерий 2"],
  "nova_message": "персональное мотивирующее сообщение от NOVA, 2-3 предложения"
}}"""

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=2000,
            temperature=0.4
        )

        raw = response.choices[0].message.content.strip()

        # Очищаем markdown если модель всё равно добавила
        if '```' in raw:
            raw = raw.split('```')[1]
            if raw.startswith('json'):
                raw = raw[4:]
        raw = raw.strip()

        plan = json.loads(raw)
        # ── ИСПРАВЛЕНИЕ: добавляем актуальные данные пациента из БД ──
        plan['patient_name'] = patient.name
        plan['risk_level']   = actual_risk_level   # берём из БД, не из глобала
        plan['risk_label']   = actual_risk_label    # берём из БД, не из глобала
        plan['age']          = patient.age

        return jsonify({'success': True, 'plan': plan})

    except json.JSONDecodeError as e:
        print(f"JSON parse error: {e}\nRaw: {raw[:300]}")
        return jsonify({'error': 'Ошибка парсинга ответа ИИ', 'raw': raw[:200]}), 500
    except Exception as e:
        print(f"Treatment plan error: {e}")
        return jsonify({'error': str(e)}), 500


# ─── API: TTS (ElevenLabs) ────────────────────────────────────────────────────
@app.route('/api/tts', methods=['POST'])
def text_to_speech():
    if not ELEVENLABS_API_KEY:
        return jsonify({'error': 'ElevenLabs API ключ не настроен'}), 503

    data = request.get_json()
    text = data.get('text', '').strip()[:500]

    if not text:
        return jsonify({'error': 'No text provided'}), 400

    url     = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}"
    headers = {
        "xi-api-key":   ELEVENLABS_API_KEY,
        "Content-Type": "application/json",
        "Accept":       "audio/mpeg"
    }
    payload = {
        "text":       text,
        "model_id":   ELEVENLABS_MODEL,
        "voice_settings": {
            "stability":        0.5,
            "similarity_boost": 0.85,
            "style":            0.2,
            "use_speaker_boost": True
        }
    }

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=15)
        resp.raise_for_status()
        return Response(
            resp.content,
            mimetype='audio/mpeg',
            headers={
                'Content-Length': str(len(resp.content)),
                'Cache-Control':  'no-cache'
            }
        )
    except requests.exceptions.HTTPError as e:
        return jsonify({'error': f'ElevenLabs error: {e.response.status_code}'}), 502
    except requests.exceptions.Timeout:
        return jsonify({'error': 'ElevenLabs timeout'}), 504
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ─── API: ДАННЫЕ ДАШБОРДА ─────────────────────────────────────────────────────
@app.route('/api/dashboard_data')
def dashboard_data():
    patients = Patient.query.all()
    stats    = {'total': len(patients), 'by_risk': [0, 0, 0, 0], 'recent': []}
    for p in patients:
        if p.risk_level is not None:
            stats['by_risk'][p.risk_level] += 1
        stats['recent'].append({
            'id':         p.id,
            'name':       p.name,
            'risk_label': p.risk_label,
            'risk_level': p.risk_level,
            'date':       p.created_at.strftime('%d.%m.%Y')
        })
    return jsonify(stats)


# ─── ИНИЦИАЛИЗАЦИЯ БД и ЗАПУСК ────────────────────────────────────────────────
with app.app_context():
    db.create_all()

if __name__ == '__main__':
    app.run(debug=True, port=5000)