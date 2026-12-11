# Ollama: команды, Modelfile и рецепты

Это короткий справочник по локальному запуску decision-моделей в Ollama. Он дополняет главы 2 и 39: здесь только команды и шаблоны, которые удобно копировать.

## F.1 Базовые команды

```bash
ollama --version
ollama list
ollama pull kev
ollama show kev
ollama show kev --modelfile
ollama show kev --parameters
ollama rm kev
```

Проверка API:

```bash
curl -s http://127.0.0.1:11434/api/tags | python -m json.tool
curl -s http://127.0.0.1:11434/api/show -d '{"model":"kev"}' | python -m json.tool
```

## F.2 Вызов System One

```bash
curl -s http://127.0.0.1:11434/v1/systemone \
  -H 'content-type: application/json' \
  -d '{
    "model": "kev",
    "state": "I was charged twice for my order.",
    "questions": {
      "billing": {"type": "noul", "instructions": "Is this about billing?"},
      "team": {
        "type": "choice",
        "instructions": "Which team should handle this ticket?",
        "criteria": {"billing":"Payments", "shipping":"Delivery", "access":"Login"}
      },
      "priority": {
        "type": "score",
        "instructions": "How urgent is this?",
        "criteria": ["low", "normal", "high"]
      }
    }
  }' | python -m json.tool
```

## F.3 Modelfile для GGUF

```text
FROM ./my-decision-model.gguf
TEMPLATE {{ .Prompt }}
PARAMETER num_ctx 4096
# необязательно:
# PARAMETER temperature 1
# LICENSE """..."""
```

Создание и проверка:

```bash
ollama create my-decision -f Modelfile
ollama show my-decision --modelfile
ollama list
```

## F.4 Smoke test

```bash
MODEL=my-decision
curl -s http://127.0.0.1:11434/v1/systemone \
  -H 'content-type: application/json' \
  -d "{\"model\":\"$MODEL\",\"state\":\"The app crashes after login.\",\"questions\":{\"bug\":{\"type\":\"noul\",\"instructions\":\"Is this a bug report?\"}}}" \
  | python -m json.tool
```

Ожидайте поля `model`, `answers`, `usage`. Для `noul` в ответе должен быть числовой `noul`; для `choice` — `choice` и `probabilities`; для `score` — `score`.

## F.5 Диагностика

```bash
# какой endpoint доступен
curl -i http://127.0.0.1:11434/api/tags

# модель видна runtime
ollama show my-decision

# детальная metadata
curl -s http://127.0.0.1:11434/api/show -d '{"model":"my-decision"}' | python -m json.tool

# логи сервиса (Linux/systemd)
journalctl -u ollama --no-pager -n 100
```

Если модель создалась, но `/v1/systemone` не работает как decision endpoint, проверьте, что это действительно decision-модель, а не обычная генеративная GGUF.
