# Как повторить эксперимент

Для проверки [сохранённых результатов](../README.md#результаты) достаточно выполнить `python3 scripts/verify_results.py` из корня репозитория. Дальнейшие шаги нужны для новых измерений.

## Отдельная копия для нового запуска

Выполните команды в Bash. Исходные результаты останутся в первой папке.

```bash
git clone . ../ca-mpq-run
cd ../ca-mpq-run
git sparse-checkout set --no-cone '/*' '!/results/'
git submodule update --init
```

## Окружение

Пример рассчитан на Linux, Python 3.10, CUDA 12.8 и две NVIDIA A100. Для обоих наборов текстов оставьте около 70 ГиБ в `/dev/shm`. Эта папка общая для всех копий репозитория.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 -c constraints.txt torch
python -m pip install -c constraints.txt -e '.[benchmark]'
```

[Соберите llama.cpp](llama_cpp.md#сборка-с-cuda) для GGUF. Войдите в Hugging Face через `hf auth login` с доступом к [Llama 2 7B](https://huggingface.co/meta-llama/Llama-2-7b-hf), затем загрузите модель и подготовьте тексты.

```bash
python scripts/download_model.py
python scripts/prepare_enhancement_data.py --verify-source-tokens
```

## Качество и размер

Выполните [шаги 1–4 из README](../README.md#запуск) для WikiText-2. В том же терминале сохраните и проверьте модель.

```bash
python scripts/export_ca_mpq_v2.py --dataset "$dataset"
python scripts/verify_ca_mpq_v2_export.py --dataset "$dataset"
```

Повторите шаги 1–4 и обе команды для PG-19 с `dataset=pg19`. Затем выполните `python scripts/summarize_ca_mpq_v2.py`, чтобы собрать общую таблицу.

## Скорость инференса

Оставьте веса в `/dev/shm` до конца замеров.

```bash
unset CUDA_VISIBLE_DEVICES
python scripts/benchmark_packed_inference.py --gpu 0
python scripts/benchmark_packed_inference.py --gpu 1
python scripts/benchmark_gguf_inference.py
python scripts/summarize_inference.py
python scripts/verify_results.py
```

Таблицы появятся в `results/ca_mpq_v2/` — качество и размер в `comparison.csv`, скорость в `inference/speed.csv`.
