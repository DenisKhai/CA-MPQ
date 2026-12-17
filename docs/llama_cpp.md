# llama.cpp для GGUF

## Сборка с CUDA

Для сравнения с GGUF Automatic соберите две утилиты llama.cpp. Нужны CMake, компилятор C++17, CUDA Toolkit и заголовки OpenSSL.

Пример для NVIDIA A100. Запустите команды из корня репозитория в [подготовленном окружении](ca_mpq_v2_reproduction.md#окружение).

```bash
git submodule update --init vendor/llama.cpp
cmake -S vendor/llama.cpp -B vendor/llama.cpp/build-cuda \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=80 -DBUILD_SHARED_LIBS=ON
cmake --build vendor/llama.cpp/build-cuda -j 4 --target llama-quantize llama-imatrix
```

При [запуске эксперимента](../README.md#запуск) скрипт сам вызовет обе утилиты. `llama-imatrix` соберёт данные о работе модели на примерах текста, а `llama-quantize` подберёт форматы весов.
