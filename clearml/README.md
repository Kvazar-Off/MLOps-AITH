# Курсовой проект по предмету MLOps: "ClearML"

**Выполнил студент Трифонов Сергей**

## Описание

Реализован сервис классификации текстов (sentiment analysis) с полным жизненным циклом ML-модели:

1. Подготовка инфраструктуры (ClearML Server + Agent)
2. Версионирование датасета в ClearML
3. Обучение модели через ClearML Agent (удалённый запуск)
4. Логирование метрик и артефактов
5. Регистрация модели в Model Registry
6. Развёртывание inference endpoint (ClearML Serving)
7. Пользовательский интерфейс (Streamlit)

## Структура проекта

```
.
├── docker/                          # Docker Compose для ClearML Server
│   ├── docker-compose.yaml
│   └── clearml_config/
│       └── apiserver.conf           # Конфиг пользователей
├── src/                             # Исходный код
│   ├── prepare_data.py              # Скачивание и подготовка датасета
│   ├── upload_dataset.py            # Загрузка датасета в ClearML
│   ├── train.py                     # Скрипт обучения модели
│   ├── preprocess_serving.py        # Препроцессинг для serving
│   └── ui.py                        # Streamlit интерфейс
├── data/                            # Данные
│   ├── sentiment.csv                # Итоговый CSV
│   └── sentiment labelled sentences/ # Исходные файлы
├── requirements.txt                 # Python-зависимости
└── clearml.conf.template            # Шаблон конфига ClearML
```

## Требования

- **OS**: Linux (рекомендуется Ubuntu 22.04+)
- **Docker** + **Docker Compose**
- **Python 3.11**
- **curl**
- Свободные порты: `9091`, `9092`, `9093`, `9094`, `9095`

## Пошаговая инструкция по развёртыванию

### Шаг 0. Запуск ClearML Server

```bash
cd docker
docker compose up -d
```

Подождите ~1–2 минуты, пока все сервисы поднимутся.

Проверка:
```bash
curl http://localhost:9092/debug.ping
```

Должен вернуть JSON с `"msg": "ClearML server"`.

### Шаг 1. Настройка ClearML SDK

1. Откройте веб-интерфейс: http://localhost:9091
2. Войдите под пользователем:
   - **Login**: `student`
   - **Password**: `password123`
3. Перейдите в **Settings → Workspace → Create new credentials**
4. Скопируйте сгенерированные `access_key` и `secret_key`
5. Создайте файл `~/clearml.conf` (или `./clearml.conf`) по шаблону `clearml.conf.template`:

```conf
api {
    web_server: http://localhost:9091
    api_server: http://localhost:9092
    files_server: http://localhost:9093
    credentials {
        "access_key" = "YOUR_ACCESS_KEY"
        "secret_key" = "YOUR_SECRET_KEY"
    }
}
```

### Шаг 2. Создание виртуального окружения, очереди и агента

```bash
cd /путь/к/проекту
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Создание очереди и запуск агента:
```bash
source .venv/bin/activate

# Создать очередь (через Python)
python -c "
from clearml.backend_api.session.client import APIClient
client = APIClient()
client.queues.create('students')
"

# Запустить агента
nohup clearml-agent daemon --queue students > agent.log 2>&1 &
```

Проверка: в UI на вкладке **Workers & Queues** должен появиться активный воркер.

### Шаг 3. Подготовка и загрузка датасета

```bash
source .venv/bin/activate

# Подготовить данные
python src/prepare_data.py

# Загрузить в ClearML
python src/upload_dataset.py
```

После выполнения в консоли будет напечатан `Dataset ID` (например, `7dfcaec2...`). Он понадобится для обучения.

### Шаг 4. Обучение модели (2 эксперимента)

Запускаем два эксперимента с разными гиперпараметрами через очередь:

```bash
# Эксперимент 1: max_features=1000, C=1.0
clearml-task --project "Sentiment Classification" \
  --name "Exp1_1k_C1" \
  --script src/train.py \
  --queue students \
  --requirements requirements.txt \
  --args dataset_id=YOUR_DATASET_ID max_features=1000 C=1.0

# Эксперимент 2: max_features=5000, C=0.1
clearml-task --project "Sentiment Classification" \
  --name "Exp2_5k_C01" \
  --script src/train.py \
  --queue students \
  --requirements requirements.txt \
  --args dataset_id=YOUR_DATASET_ID max_features=5000 C=0.1
```

> Замените `YOUR_DATASET_ID` на реальный ID из Шага 3.

Агент автоматически подхватит задачи из очереди и выполнит их. В UI появятся два эксперимента с метриками, параметрами и artifact'ом модели.

### Шаг 5. Публикация модели в Model Registry

Выберите лучший эксперимент (например, с большей accuracy) и опубликуйте его модель:

```bash
source .venv/bin/activate
python -c "
from clearml import Model
# Замените MODEL_ID на ID модели из лучшего эксперимента
model = Model(model_id='YOUR_MODEL_ID')
model.publish()
print('Model published')
"
```

Проверка: в UI раздел **Models → Registry** должна появиться модель со статусом **Ready**.

### Шаг 6. Развёртывание inference endpoint (ClearML Serving)

1. **Создать Serving Controller**:
```bash
clearml-serving create --name "Sentiment Service"
```
Сохраните выведенный `id`.

2. **Добавить модель в serving**:
```bash
clearml-serving --id YOUR_SERVING_ID model add \
  --engine sklearn \
  --endpoint "sentiment" \
  --project "Sentiment Classification" \
  --name "YOUR_MODEL_NAME" \
  --preprocess "src/preprocess_serving.py"
```

> `YOUR_MODEL_NAME` — имя модели в ClearML (по умолчанию `model` или имя эксперимента).

3. **Запустить inference engine**:
```bash
CLEARML_SERVING_TASK_ID=YOUR_SERVING_ID \
  uvicorn clearml_serving.serving.main:app \
  --host 0.0.0.0 --port 9094
```

Подождите ~10–20 секунд, пока inference engine подгрузит модель и препроцессинг.

4. **Проверка endpoint**:
```bash
curl -X POST "http://localhost:9094/serve/sentiment" \
  -H "Content-Type: application/json" \
  -d '{"text": "This is a great product!"}'
# Ожидаемый ответ: {"label":1}

curl -X POST "http://localhost:9094/serve/sentiment" \
  -H "Content-Type: application/json" \
  -d '{"text": "Terrible quality, I hate it"}'
# Ожидаемый ответ: {"label":0}
```

### Шаг 7. Запуск пользовательского интерфейса

```bash
source .venv/bin/activate
streamlit run src/ui.py --server.port 9095
```

Откройте в браузере: **http://localhost:9095**

Интерфейс содержит:
- Поле ввода текста
- Кнопку **Predict**
- Отображение **label** (positive/negative)
- Отображение **latency** (время ответа)
- Обработку ошибок при недоступности endpoint

## Используемые порты

| Порт | Сервис |
|------|--------|
| 9091 | ClearML Web UI |
| 9092 | ClearML API Server |
| 9093 | ClearML Fileserver |
| 9094 | ClearML Serving (Inference) |
| 9095 | Streamlit UI |

## Проверка компонентов одной командой

```bash
for port in 9091 9092 9093 9094 9095; do
  echo -n "Port $port: "
  curl -s -o /dev/null -w "%{http_code}\n" http://localhost:$port || echo "FAILED"
done
```
