# Шпаргалка

## Первый запуск

```bash
uv sync --extra serve
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009
```

## System One запрос

```bash
curl -s http://127.0.0.1:8009/v1/systemone \
  -H 'content-type: application/json' \
  -d '{"state":"I was charged twice.","questions":{"billing":{"type":"noul","instructions":"Is this about billing?"}}}'
```

## Обучение

```bash
uv run python -m kev.train --data train.jsonl --base Qwen/Qwen3.5-4B-Base \
  --init_from jaredpalmer/kev-4b --epochs 2 --lr 2e-5 --batch 1 --accum 8 --out runs/mine
```

## Оценка

```bash
uv run python -m kev.benchmark --run runs/mine/checkpoint --data dev.jsonl --out runs/mine-eval
uv run python -m kev.compare --candidate runs/mine-eval --reference runs/parent-eval
```

## Ollama

```bash
ollama list
ollama show kev --modelfile
curl -s http://127.0.0.1:11434/v1/systemone -H 'content-type: application/json' \
  -d '{"model":"kev","state":"test","questions":{"ok":{"type":"noul","instructions":"Is this a test?"}}}'
```

## SmolLM2 smoke

```bash
python - <<'PY'
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
m='HuggingFaceTB/SmolLM2-135M-Instruct'
tok=AutoTokenizer.from_pretrained(m)
model=AutoModelForCausalLM.from_pretrained(m).to('cuda')
b=tok(['hello'], return_tensors='pt').to('cuda')
with torch.no_grad():
    print(model.model(**b).last_hidden_state.shape)
PY
```

## DistilBERT smoke

```bash
python - <<'PY'
from transformers import AutoTokenizer, AutoModel
import torch
tok=AutoTokenizer.from_pretrained('distilbert-base-uncased')
model=AutoModel.from_pretrained('distilbert-base-uncased')
b=tok('refund requested','billing: payments and refunds',return_tensors='pt')
with torch.no_grad():
    print(model(**b).last_hidden_state.shape)
PY
```

## Диагностика

```bash
python -c "import torch; print(torch.cuda.is_available())"
ollama list
uv run --extra serve python -m pytest tests/test_unit.py -q
```
