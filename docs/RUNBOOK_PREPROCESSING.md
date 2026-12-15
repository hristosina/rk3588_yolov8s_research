# Запуск эксперимента предварительной обработки

Длительные полные прогоны выполняет исследователь. Baseline 512×512 уже завершён и повторно не запускается, если быстрый тест побитового равенства проходит.

## 1. Windows PowerShell 5.1 — передача обновлённого кода

```powershell
cd D:\study\diplom\rk3588_yolov8s_research
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\upload_preprocessing_code.ps1
```

Модель, датасет и результаты исследования разрешений не передаются и не изменяются.

## 2. RK3588 — окружение и фиксированный контрольный набор

```bash
ssh pi@192.168.3.72
cd /home/pi/rk3588_yolov8s_research
bash scripts/setup_board.sh
bash scripts/prepare_preprocessing_controls.sh
```

По умолчанию детерминированно выбирается по одному среднему кадру каждого сценария. Для нового, ещё не созданного набора можно задать `PER_SCENARIO=2`.

## 3. RK3588 — предварительная проверка параметров

Параметры разрешается оценивать только на отдельной валидационной выборке, не на 6439 тестовых изображениях:

```bash
.venv/bin/python tools/preview_preprocessing.py \
  --config configs/preprocessing_gamma.json \
  --images /path/to/validation/images \
  --output results/02_preprocessing/parameter_preview/gamma_v1 --limit 10
```

Аналогично можно указать CLAHE или DCP. Чтобы проверить другой вариант, создать копию JSON с новым именем и новый выходной каталог. После выбора зафиксировать параметры до полного тестирования.

## 4. RK3588 — smoke-тесты на одинаковых пяти кадрах

```bash
bash scripts/run_preprocessing_smoke.sh baseline
bash scripts/run_preprocessing_smoke.sh gamma
bash scripts/run_preprocessing_smoke.sh clahe
bash scripts/run_preprocessing_smoke.sh dcp
bash scripts/build_preprocessing_visuals.sh
```

Сравнения сохраняются в `results/02_preprocessing/comparisons/preprocessing` и `comparisons/detections`. Наличие `errors: []`, правильные формы входа/выходов и разумные рамки обязательны до полного запуска.

## 5. RK3588 — полные последовательные прогоны

Каждый метод запускается отдельно. Не запускать их параллельно.

Gamma:

```bash
nohup bash -lc 'bash scripts/run_preprocessing_full.sh gamma && bash scripts/evaluate_preprocessing.sh gamma' \
  > logs/preprocessing_gamma_driver.log 2>&1 &
echo $!
tail -f logs/preprocessing_benchmark_gamma.log
```

После завершения gamma — CLAHE:

```bash
nohup bash -lc 'bash scripts/run_preprocessing_full.sh clahe && bash scripts/evaluate_preprocessing.sh clahe' \
  > logs/preprocessing_clahe_driver.log 2>&1 &
echo $!
tail -f logs/preprocessing_benchmark_clahe.log
```

После завершения CLAHE — DCP:

```bash
nohup bash -lc 'bash scripts/run_preprocessing_full.sh dcp && bash scripts/evaluate_preprocessing.sh dcp' \
  > logs/preprocessing_dcp_driver.log 2>&1 &
echo $!
tail -f logs/preprocessing_benchmark_dcp.log
```

Проверка отдельного метода:

```bash
METHOD=gamma
grep '"status": "complete"' "results/02_preprocessing/$METHOD/benchmark/manifest.json"
test -f "results/02_preprocessing/$METHOD/metrics/metrics.json" && echo "$METHOD COMPLETE"
```

Для осознанной проверки воспроизводимости baseline предусмотрена команда `bash scripts/run_preprocessing_full.sh baseline`, но штатно она не требуется.

## 6. Windows — получение результатов

```powershell
cd D:\study\diplom\rk3588_yolov8s_research
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\fetch_preprocessing_results.ps1 `
  -Destination '.\results\board_preprocessing_20261214'
Move-Item -LiteralPath '.\results\board_preprocessing_20261214\02_preprocessing' `
  -Destination '.\results\02_preprocessing'
```

Команда `Move-Item` выполняется только если `results\02_preprocessing` ещё отсутствует. Скачанная копия и оригинал на плате не перезаписываются.

## 7. Windows — сводные CSV и компактный архив

```powershell
python .\tools\summarize_preprocessing.py --root . --output '.\reports\02_preprocessing'
python .\tools\build_preprocessing_archive.py --root . --output '.\04_PREPROCESSING_THESIS_DATA.zip'
```

При повторном осознанном формировании добавить `--force`. Сырые предсказания остаются в `results`, но не входят в Git и ZIP.
