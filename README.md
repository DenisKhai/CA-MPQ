# CA-MPQ+ для Llama 2 7B

CA-MPQ+ подбирает разрядность весов так, чтобы сохранить точность предсказания следующего токена при заданном размере модели. Для каждой из 224 матриц трансформера GPTQ готовит три варианта весов — 3, 4 и 5 бит. Входную и выходную матрицы CA-MPQ+ хранит в 8 битах.

Алгоритм проверяет, где можно снизить разрядность и за счёт этого добавить бит другой матрице. Он прогнозирует совместную ошибку двух замен, уточняет прогноз по уже проверенным парам и выбирает конфигурацию на валидационной выборке.

**При β = 0.95 модель CA-MPQ+ заняла на 5% меньше места, чем GPTQ W4** (3.81 против 4.02 GB). Тестовая PPL снизилась с 6.6746 до 6.6408 на WikiText-2 и с 8.7658 до 8.7444 на PG-19. Чем ниже PPL, тем точнее модель предсказывает следующий токен.

[Описание алгоритма](docs/ca_mpq_v2_method.md) · [Запуск](#запуск) · [Результаты](#результаты)

## Где находится код

| Метод | Что делает | Реализация |
|---|---|---|
| CA-MPQ+ | Выбирает разрядность каждой матрицы и проверяет пары замен | [Поиск](adaptive_quant/enhanced_search.py) · [Запуск и оценка](scripts/run_ca_mpq_v2.py) |
| GPTQ | Учитывает ошибку в выходе слоя при округлении весов | [Подготовка вариантов W3, W4 и W5](adaptive_quant/gptq_bank.py) |
| RTN | Округляет веса входной и выходной матриц до ближайшего 8-битного уровня | [Квантизация входа и выхода](adaptive_quant/endpoint_quantization.py) |
| AWQ | Использует активации для выбора масштаба весов | [AWQ W4](scripts/awq_enhancement_baseline.py) |
| GGUF Automatic | Подбирает формат каждой матрицы, чтобы файл поместился в заданный размер | [Запуск llama.cpp](scripts/llama_enhancement_baseline.py) |

EvoPress и CoopQ рассмотрены только в обзоре. Отдельных запусков этих методов в репозитории нет.

## Запуск

[Подготовьте окружение, модель и данные](docs/ca_mpq_v2_reproduction.md#отдельная-копия-для-нового-запуска). Для GGUF понадобится [сборка llama.cpp с CUDA](docs/llama_cpp.md#сборка-с-cuda).

Выполняйте команды из корня репозитория в Bash. Для **CA-MPQ+ и GPTQ** достаточно шагов 1 и 3. Для сравнения с **AWQ и GGUF Automatic** выполните все четыре шага. Для PG-19 замените `dataset=wikitext2` на `dataset=pg19`.

```bash
# 1. Подготовить варианты GPTQ и запустить поиск CA-MPQ+
export CUDA_VISIBLE_DEVICES=0
dataset=wikitext2
python scripts/build_gptq_bank.py --calibration "data/ca_mpq_v2/$dataset/calibration.pt" \
    --output "/dev/shm/ca-mpq-v2/$dataset/bank"
python scripts/gptq_verify_bank.py --dataset "$dataset"
python scripts/run_ca_mpq_v2.py --dataset "$dataset" --phase search

# 2. Подготовить AWQ и GGUF Automatic
python scripts/awq_enhancement_baseline.py --dataset "$dataset" --phase prepare
python scripts/llama_enhancement_baseline.py --dataset "$dataset" --phase prepare

# 3. Оценить CA-MPQ+, GPTQ и исходную модель FP16
python scripts/run_ca_mpq_v2.py --dataset "$dataset" --phase test

# 4. Оценить AWQ и GGUF Automatic на тех же токенах
freeze="results/ca_mpq_v2/$dataset/frozen_selection.json"
python scripts/awq_enhancement_baseline.py --dataset "$dataset" --phase test --experiment-freeze "$freeze"
python scripts/llama_enhancement_baseline.py --dataset "$dataset" --phase test --experiment-freeze "$freeze"
```

Шаг 3 сравнивает равномерный GPTQ W3/W4/W5 с CA-MPQ+ (`adaptive_ca`) при трёх бюджетах. CA-MPQ+ применяет RTN к входной и выходной матрицам автоматически. Результаты находятся в `results/ca_mpq_v2/<корпус>/test_results.json`, для AWQ и GGUF — в подкаталогах `awq/` и `automatic/`.

[Полный запуск со сборкой таблиц](docs/ca_mpq_v2_reproduction.md#качество-и-размер) · [Замеры скорости на двух GPU](docs/ca_mpq_v2_reproduction.md#скорость-инференса) (перед замерами выполните `unset CUDA_VISIBLE_DEVICES`).

## Результаты

### Размер модели и качество предсказаний

На каждом корпусе оценили 32 768 предсказаний следующего токена при контексте 512. Коэффициент β задаёт предельный размер в долях от GPTQ W4. При β = 0.95 лимит составляет 3.815 GB.

| Метод | β | WikiText-2, GB | WikiText-2, PPL ↓ | PG-19, GB | PG-19, PPL ↓ |
|---|---:|---:|---:|---:|---:|
| FP16 | — | 13.4768 | 6.4951 | 13.4768 | 8.5557 |
| GPTQ W3 | — | 3.2063 | 7.8083 | 3.2063 | 9.8251 |
| GPTQ W4 | — | 4.0158 | 6.6746 | 4.0158 | 8.7658 |
| GPTQ W5 | — | 4.8253 | 6.5392 | 4.8253 | 8.6073 |
| GPTQ W4 + E8 | — | 3.7639 | 6.6733 | 3.7639 | 8.7664 |
| AWQ W4 | — | 3.9662 | 6.6839 | 3.9662 | 8.7541 |
| **CA-MPQ+** | 1.00 | 4.0154 | 6.6009 | 4.0148 | 8.7017 |
| GGUF Automatic | 1.00 | 4.0146 | 6.5425 | 4.0146 | 8.6301 |
| **CA-MPQ+** | 0.95 | 3.8144 | 6.6408 | 3.8137 | 8.7444 |
| GGUF Automatic | 0.95 | 3.8138 | 6.5619 | 3.8141 | 8.6506 |
| **CA-MPQ+** | 0.90 | 3.6130 | 6.7576 | 3.6130 | 8.8992 |
| GGUF Automatic | 0.90 | 3.6132 | 6.5781 | 3.6134 | 8.6870 |

W4 означает 4 бита на вес, E8 — 8 бит для входной и выходной матриц. В таблице показан размер тензоров. У GGUF Automatic ограничение действует на весь файл.

### Как CA-MPQ+ распределил биты

В каждой строке указано, сколько из 224 матриц получили 3, 4 или 5 бит. При уменьшении бюджета с 1.00 до 0.95 на WikiText-2 число 5-битных матриц снизилось с 72 до 20.

| β | WikiText-2 W3 | W4 | W5 | PG-19 W3 | W4 | W5 |
|---|---:|---:|---:|---:|---:|---:|
| 1.00 | 1 | 151 | 72 | 0 | 155 | 69 |
| 0.95 | 1 | 203 | 20 | 1 | 205 | 18 |
| 0.90 | 52 | 170 | 2 | 50 | 174 | 0 |

### Скорость генерации на PG-19

На каждой NVIDIA A100 измеряли время до первого токена и скорость генерации следующих 64 токенов. Вход — 512 токенов. В таблице приведены медианы семи запросов. Скорость сравнивайте в пределах одного движка.

| Движок | Метод | β | GPU 0, мс ↓ | GPU 1, мс ↓ | GPU 0, ток/с ↑ | GPU 1, ток/с ↑ |
|---|---|---:|---:|---:|---:|---:|
| Transformers | FP16 | — | 45.78 | 45.77 | 77.72 | 77.55 |
| Transformers | GPTQ W4 | — | 57.53 | 57.31 | 92.21 | 92.33 |
| Transformers | GPTQ W4 + E8 | — | 57.60 | 57.31 | 92.81 | 93.03 |
| Transformers | AWQ W4 | — | 57.33 | 57.20 | 95.78 | 95.74 |
| Transformers | **CA-MPQ+** | 1.00 | 58.84 | 58.69 | 79.82 | 79.89 |
| Transformers | **CA-MPQ+** | 0.95 | 58.16 | 57.91 | 89.33 | 89.37 |
| Transformers | **CA-MPQ+** | 0.90 | 58.31 | 58.24 | 84.85 | 84.93 |
| llama.cpp | FP16 | — | 49.46 | 49.83 | 100.64 | 100.61 |
| llama.cpp | Automatic | 1.00 | 100.09 | 99.68 | 190.20 | 191.28 |
| llama.cpp | Automatic | 0.95 | 98.67 | 98.04 | 197.48 | 198.53 |
| llama.cpp | Automatic | 0.90 | 99.13 | 99.23 | 195.37 | 195.99 |

[Все результаты по качеству и размеру](results/ca_mpq_v2/comparison.csv) · [Распределения битности и метрики поиска](results/ca_mpq_v2/comparison.json) · [Замеры скорости](results/ca_mpq_v2/inference/speed.csv)
