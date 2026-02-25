# GambleGuard AI 🎯

Система диагностики и лечения игровой зависимости на базе ИИ.

## Установка

```bash
pip install flask flask-sqlalchemy groq scikit-learn numpy pandas
```

## Настройка

Открой `app.py` и замени в строке:
```python
GROQ_API_KEY = os.environ.get('GROQ_API_KEY', 'YOUR_GROQ_KEY_HERE')
```
на твой реальный ключ с console.groq.com

Или установи переменную окружения:
```bash
export GROQ_API_KEY=your_key_here
```

## Запуск

```bash
cd gambleguard
python app.py
```

Открой браузер: http://localhost:5000

## Arduino (опционально)

1. Загрузи `arduino/heart_sensor.ino` в Arduino Uno
2. Подключи датчик пульса к пину A0
3. На странице диагностики нажми "Подключить Arduino"
4. Выбери COM-порт Arduino в Chrome

**Работает только в Chrome/Edge** (Web Serial API)

## Структура

```
gambleguard/
├── app.py              # Flask сервер
├── ml/
│   └── model.py        # ML классификация (Random Forest)
├── templates/
│   ├── index.html      # Главная страница
│   ├── game.html       # Диагностическая мини-игра
│   ├── result.html     # Результаты анализа
│   ├── therapy.html    # КПТ-терапевт (Llama 3)
│   └── dashboard.html  # Панель врача
└── arduino/
    └── heart_sensor.ino
```

## Модули ИИ

| Модуль | Технология | Назначение |
|---|---|---|
| Поведенческий анализ | Data Mining | 7 признаков из мини-игры |
| Биометрия | IoT + Arduino | Пульс в реальном времени |
| Классификация | Random Forest (sklearn) | Степень зависимости 0-3 |
| Терапия | Llama 3 (Groq API) | КПТ-сессии |
