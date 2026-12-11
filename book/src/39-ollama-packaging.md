# Упаковка и запуск decision-модели в Ollama

После обучения модель должна быть не только правильной, но и удобной для запуска. Для Kev-native чекпоинта самый прямой путь — `python -m kev.serve`: он понимает `head.pt`, температуру, pointer head и формат `/v1/systemone`. Но если вы хотите дать модель пользователю через привычный локальный runtime, полезно понимать, как decision-модели упаковываются и запускаются в Ollama.

Эта глава разделяет два случая. Первый — вы используете уже готовую GGUF decision-модель, совместимую с Ollama runtime (как `kev`, `laya`, `tev1`, `d1` в каталоге). Второй — вы обучили собственную encoder/decoder decision-модель в PyTorch и вам нужен практический путь до локального запуска.

## 39.1 Как выглядит decision-модель в Ollama

Проверьте локальный каталог:

```bash
ollama list
ollama show kev --modelfile
curl -s http://127.0.0.1:11434/api/tags | python -m json.tool
```

На машине, где готовилась эта глава, `ollama list` показывал decision-модели `kev`, `laya`, `tev1:0.8b`, `d1`, `d3` (Ollama 0.40.21, Tesla T4). В `api/tags` у них есть capability `decision`; у некоторых также `vision`.

Минимальный Modelfile для GGUF-модели выглядит так:

```text
FROM /path/to/model.gguf
TEMPLATE {{ .Prompt }}
PARAMETER num_ctx 8192
```

Это реальная форма, которую Ollama показывает для локальных GGUF decision-моделей: `FROM` указывает на blob/файл, `TEMPLATE` задаёт шаблон, `PARAMETER num_ctx` ограничивает контекст. Лицензия и дополнительные параметры могут быть добавлены ниже.

## 39.2 Запуск через `/v1/systemone`

Decision-модели Ollama вызываются через System One API:

```bash
curl -s http://127.0.0.1:11434/v1/systemone \
  -H 'content-type: application/json' \
  -d '{
    "model": "laya",
    "state": "I was charged twice for my order.",
    "questions": {
      "billing": {
        "type": "noul",
        "instructions": "Is this about billing?"
      },
      "team": {
        "type": "choice",
        "instructions": "Which team should handle this ticket?",
        "criteria": {
          "billing": "Payments and refunds",
          "shipping": "Delivery problems",
          "access": "Login and account access"
        }
      }
    }
  }' | python -m json.tool
```

Пример ответа (laya):

```json
{
  "model": "laya",
  "answers": {
    "billing": {"type": "noul", "noul": 0.9317649270097113},
    "team": {
      "type": "choice",
      "choice": "billing",
      "probabilities": {
        "billing": 0.9931341373900133,
        "shipping": 0.004836752834604175,
        "access": 0.0020291097753825076
      },
      "confidence": 0.98970120608502
    }
  },
  "usage": {"input_tokens": 69, "output_tokens": 0}
}
```

Это тот же контракт, который используется в Kev. Разница в runtime и упаковке модели, а не в форме запроса.

## 39.3 Создание модели через Modelfile

Если у вас есть GGUF-файл модели, Modelfile создаёт локальную Ollama-модель:

```bash
cat > Modelfile <<'EOF'
FROM ./my-decision-model.gguf
TEMPLATE {{ .Prompt }}
PARAMETER num_ctx 4096
EOF

ollama create my-decision -f Modelfile
ollama list
```

Полезные команды:

```bash
ollama create my-decision -f Modelfile      # создать
ollama show my-decision --modelfile          # посмотреть итоговый Modelfile
ollama show my-decision --parameters         # параметры
ollama rm my-decision                        # удалить
ollama cp my-decision my-decision:backup     # копия/тег
```

Если вы скачали GGUF от опубликованной decision-модели, обычно достаточно указать `FROM` на файл и сохранить `num_ctx` разумным для модели. Для vision-decision моделей в Modelfile также будет projector/blob; смотрите `ollama show <model> --modelfile` как на эталон.

> **Ловушка.** `ollama create` упаковывает модель для Ollama runtime, но не превращает произвольный PyTorch checkpoint в decision-модель. Для кастомной pointer-head модели нужен runtime, который понимает этот head (Kev server) или экспорт в формат, который понимает Ollama.

## 39.4 Путь для собственной PyTorch-модели

У собственной модели из глав 24/31/32/36/37 обычно есть PyTorch-веса (`.pt`/`.safetensors`), код forward и pointer head. Практический путь такой.

### Вариант 1: HTTP-сервис, совместимый с System One

Самый надёжный путь — поднять свой `/v1/systemone` endpoint. Тогда клиентский код не зависит от того, где живёт модель.

```python
# app.py
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class Req(BaseModel):
    model: str | None = None
    state: object
    questions: dict

@app.post('/v1/systemone')
def systemone(req: Req):
    # 1) превратить req.state/questions в ваш input
    # 2) прогнать encoder/decoder + pointer head
    # 3) вернуть answers в формате System One
    return {
        "model": "my-decision",
        "answers": {
            "billing": {"type": "noul", "noul": 0.91}
        },
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }
```

Запуск:

```bash
uvicorn app:app --host 0.0.0.0 --port 8009
```

Этот вариант работает для любой архитектуры: SmolLM2, nanoGPT, DistilBERT, MiniLM, Kev.

### Вариант 2: GGUF + Ollama

Этот вариант подходит, когда у вас есть модель в формате, который Ollama уже умеет исполнять как decision model. Для стандартных LLM это обычный GGUF pipeline; для кастомной decision-головы поддержка зависит от runtime.

Проверяйте реальность так:

```bash
# 1. Смотрите, как устроена эталонная модель
ollama show kev --modelfile
ollama show d1 --modelfile

# 2. Создайте модель из GGUF
ollama create my-decision -f Modelfile

# 3. Проверьте capability и API
curl -s http://127.0.0.1:11434/api/show -d '{"model":"my-decision"}' | python -m json.tool
curl -s http://127.0.0.1:11434/v1/systemone -H 'content-type: application/json' \
  -d '{"model":"my-decision","state":"test","questions":{"ok":{"type":"noul","instructions":"Is this a test?"}}}'
```

Если `/v1/systemone` не поддерживается для вашей упакованной модели, не маскируйте это prompt-обёрткой: это уже другой контракт. Для production decision API лучше честный System One сервис.

### Вариант 3: Kev checkpoint

Если модель обучена через Kev (`head.pt` + base/adapters), используйте родной сервер:

```bash
uv run --extra serve python -m kev.serve --run runs/my-model/checkpoint --port 8009
```

Это даёт тот же `/v1/systemone`, batch/graph/cache поведение Kev и корректную загрузку `PointerHead`.

## 39.5 Минимальный чек-лист упаковки

Перед тем как отдавать модель пользователю, проверьте:

1. **Контракт** — запрос/ответ соответствует System One.
2. **Температура** — калиброванная температура зашита в checkpoint или явно настроена.
3. **Версия** — имя модели содержит размер/дату/ревизию (`my-triage-4b-2026-12-11`).
4. **Контекст** — `num_ctx`/лимиты не меньше реального state.
5. **Smoke test** — один `noul`, один `choice`, один `score`.
6. **Латентность** — измерена на целевом железе.
7. **Откат** — предыдущая модель доступна по отдельному тегу.

Smoke test:

```bash
curl -s http://127.0.0.1:11434/v1/systemone \
  -H 'content-type: application/json' \
  -d '{"model":"my-decision","state":"The app crashes after login.","questions":{"bug":{"type":"noul","instructions":"Is this a bug report?"},"severity":{"type":"score","instructions":"How severe is it?","criteria":["low","medium","high"]},"team":{"type":"choice","instructions":"Which team?","criteria":{"frontend":"UI","backend":"API","auth":"Login"}}}}'
```

## 39.6 Что выбрать на практике

| Ситуация | Рекомендация |
|---|---|
| Уже есть GGUF decision-модель | `Modelfile` + `ollama create` + `/v1/systemone` |
| Обучили Kev checkpoint | `python -m kev.serve` |
| Обучили свой PyTorch encoder/decoder | FastAPI `/v1/systemone`, затем при необходимости экспорт |
| Нужна максимальная совместимость с клиентами | держите System One контракт неизменным |

Главная мысль: Ollama — удобная оболочка доставки, но контракт решения важнее оболочки. Если модель не отдаёт стабильный System One ответ, она ещё не упакована как decision model — она просто где-то запущена.

## Упражнения

1. Выполните `ollama show laya --modelfile` и `ollama show kev --modelfile`. Сравните `FROM`, `TEMPLATE`, `num_ctx`.
2. Создайте локальную копию модели тегом: `ollama cp laya laya:local-test`.
3. Напишите smoke-test скрипт, который проверяет три типа вопросов и падает, если формат ответа неожиданный.
4. Поднимите минимальный FastAPI `/v1/systemone` для игрушечной модели из главы 24.
5. Сравните latency одного запроса через Ollama и через прямой Python inference.
6. Определите, какой `num_ctx` нужен вашему workload: посчитайте токены state + questions + options.
7. Составьте план отката: как быстро переключиться с `my-model:v2` на `my-model:v1`.
