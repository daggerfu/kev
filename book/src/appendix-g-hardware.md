# Железо, память и стоимость

Цифры ниже — ориентиры для планирования. Реальные значения зависят от длины state, числа вопросов, dtype, batch, fused kernels и версии драйверов.

## G.1 Что измерять

- **VRAM peak** — помещается ли модель + активации.
- **Latency p50/p95** — один запрос и batch.
- **Throughput** — запросов/сек при очереди.
- **$/1M решений** — стоимость на объём.
- **Cold start** — загрузка весов/компиляция/прогрев.

## G.2 Грубые ориентиры по моделям

| Класс | Пример | Где обычно жить | Комментарий |
|---|---|---|---|
| Tiny | toy pointer model | CPU | обучение/отладка за минуты |
| Small encoder | MiniLM/DistilBERT | CPU/GPU | дешёвый скоринг, короткий контекст |
| Small decoder | SmolLM2-135M/360M | CPU/T4 | хороший учебный/edge decoder |
| Mid decision | Kev-4B | L4/L40S/H100 | основной рабочий компромисс |
| Large decision | Kev-9B | L40S/H100 | лучше качество, дороже |
| XL decision | Kev-27B | H100/H200/B200 | сложные длинные кейсы |

## G.3 Практические правила

- Для локальной разработки начинайте с CPU/T4 и маленькой модели.
- Не используйте `--workers > 1` с одной GPU для одной модели.
- Для длинного prefix фиксируйте контекст и кэшируйте prefix.
- Сначала измерьте одну representative задачу, потом масштабируйте.

## G.4 Формула стоимости

```text
$/1M = (цена_GPU_в_час / (запросов_в_сек * 3600)) * 1_000_000
```

Это нижняя граница. Добавьте:
- простой;
- сеть;
- retries/timeouts;
- холодные старты;
- overhead orchestration.

## G.5 Оценка VRAM (очень грубо)

```text
weights_bf16 ~= params * 2 bytes
weights_fp16 ~= params * 2 bytes
weights_fp32 ~= params * 4 bytes
```

К весам добавляются активации, KV/служебные буферы, framework overhead. Для training добавляются градиенты и optimizer states.

Пример: 135M параметров в fp16/bf16 — это ~0.27 GB только на веса, плюс overhead.

## G.6 Что логировать в отчёте

```text
model, revision, gpu, dtype, batch, seq_len, questions_per_request,
latency_p50_ms, latency_p95_ms, throughput_rps, peak_vram_gb, cost_per_1m
```

Без этих полей "быстро/дёшево" ничего не значит.

## G.7 T4 заметка

Tesla T4 (16GB) хороша для:
- SmolLM2-135M/360M inference и небольшого fine-tune;
- DistilBERT/MiniLM;
- Kev-4B inference (в зависимости от настройки) и небольших экспериментов.

Для 9B+ training/inference осторожно проверяйте dtype, checkpointing и длину входа.
