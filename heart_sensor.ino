// GambleGuard — Датчик пульса для Arduino Uno
// Подключение: датчик пульса (например KY-039 или аналог) к A0
// Красный провод -> 5V, Чёрный -> GND, Сигнал -> A0

const int SENSOR_PIN = A0;
const int SAMPLE_INTERVAL = 10;   // мс между сэмплами
const int BPM_WINDOW = 6000;      // окно расчёта (мс) = 6 сек

// Переменные
unsigned long lastBeat = 0;
unsigned long beatIntervals[20];
int beatCount = 0;
int beatIndex = 0;

int threshold = 550;              // порог обнаружения удара
bool beatDetected = false;
unsigned long lastSend = 0;
const int SEND_INTERVAL = 1000;   // отправлять BPM каждую секунду

int sensorValue = 0;
int prevValue = 0;

void setup() {
  Serial.begin(9600);
  Serial.println("GambleGuard Heart Monitor Ready");
}

void loop() {
  sensorValue = analogRead(SENSOR_PIN);

  // Детект пика (пересечение порога снизу вверх)
  if (sensorValue > threshold && prevValue <= threshold) {
    unsigned long now = millis();
    if (now - lastBeat > 300) {  // минимум 300мс между ударами (макс 200 BPM)
      beatIntervals[beatIndex % 20] = now - lastBeat;
      beatIndex++;
      if (beatCount < 20) beatCount++;
      lastBeat = now;
    }
  }
  prevValue = sensorValue;

  // Отправляем BPM каждую секунду
  if (millis() - lastSend >= SEND_INTERVAL) {
    lastSend = millis();

    if (beatCount > 1) {
      // Считаем средний интервал
      unsigned long sum = 0;
      int count = min(beatCount, 8);  // берём последние 8 ударов
      int start = (beatIndex - count + 20) % 20;

      for (int i = 0; i < count; i++) {
        sum += beatIntervals[(start + i) % 20];
      }
      float avgInterval = (float)sum / count;
      float bpm = 60000.0 / avgInterval;

      // Валидация (30-200 BPM)
      if (bpm >= 30 && bpm <= 200) {
        Serial.println((int)bpm);
      }
    } else {
      // Если ударов мало — симулируем базовый пульс
      // В реальности — просто не отправляем
    }
  }

  delay(SAMPLE_INTERVAL);
}
