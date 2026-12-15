# Пошаговый запуск

Все длительные команды ниже выполняет исследователь. В командах предполагаются существующие пути из предыдущего этапа.

## 1. Ubuntu VM — портирование 640 и 512

```bash
cd /home/kristina/rk3588_model_preparing
mkdir -p logs yolov8s/exports
if [[ ! -x yolov8s/.venv/bin/python ]]; then set -o pipefail; ./setup_rknn.sh 2>&1 | tee logs/setup_rknn.log; fi
./yolov8s/convert_640.sh Railways_v3_models/yolov8s_Railways_v3.pt yolov8s/exports 2>&1 | tee logs/yolov8s_640.log
./yolov8s/convert_512.sh Railways_v3_models/yolov8s_Railways_v3.pt yolov8s/exports 2>&1 | tee logs/yolov8s_512.log
sha256sum yolov8s/exports/*.rknn | tee yolov8s/exports/SHA256SUMS.txt
```

Сейчас в VM веса и `setup_rknn.sh` присутствуют, но виртуальное окружение `yolov8s/.venv` отсутствует, поэтому первая условная команда настройки действительно потребуется. Она может выполняться длительно. Скрипты не применяют INT8 и отказываются перезаписывать результат. Для осознанного повторного преобразования общий конвертер можно вызвать с `--force`.

## 2. Windows PowerShell 5.1 — получить модели из VM

```powershell
cd D:\study\diplom\rk3588_yolov8s_research
scp -P 2222 kristina@127.0.0.1:/home/kristina/rk3588_model_preparing/yolov8s/exports/yolov8s_Railways_v3_640.rknn .\models\
scp -P 2222 kristina@127.0.0.1:/home/kristina/rk3588_model_preparing/yolov8s/exports/yolov8s_Railways_v3_512.rknn .\models\
Copy-Item -LiteralPath 'D:\study\diplom\rk3588\rknn-benchmark\models\yolov8s_Railways_v3.rknn' -Destination '.\models\yolov8s_Railways_v3_768.rknn'
```

## 3. Windows PowerShell 5.1 — передать проект на RK3588

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\upload_to_board.ps1 `
  -Model512 .\models\yolov8s_Railways_v3_512.rknn `
  -Model640 .\models\yolov8s_Railways_v3_640.rknn `
  -Model768 .\models\yolov8s_Railways_v3_768.rknn
```

## 4. RK3588 — окружение и контрольные изображения

```bash
ssh pi@192.168.3.72
cd /home/pi/rk3588_yolov8s_research
bash scripts/setup_board.sh 2>&1 | tee logs/setup_board.log
bash scripts/run_smoke.sh 640
bash scripts/run_smoke.sh 512
```

Проверить изображения в `results/03_resolution/{640,512}/smoke/yolov8s/` и JSON. Если рамки или классы неверны, полный прогон не запускать. При необходимости число изображений задаётся, например `SMOKE_LIMIT=20 bash scripts/run_smoke.sh 640` до первого завершённого запуска.

## 5. RK3588 — полные последовательные прогоны

```bash
cd /home/pi/rk3588_yolov8s_research
bash scripts/run_full.sh 640
bash scripts/evaluate.sh 640
bash scripts/run_full.sh 512
bash scripts/evaluate.sh 512
```

Не запускать две модели параллельно. Прогресс выводится каждые 100 изображений и дублируется в `logs/`. При ошибке каталог сохраняется; перед новой попыткой переименовать его, например `mv results/03_resolution/640/benchmark results/03_resolution/640/benchmark_failed_YYYYMMDD_HHMM`.

## 6. Windows — получить результаты

```powershell
cd D:\study\diplom\rk3588_yolov8s_research
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\fetch_results.ps1 `
  -Destination '.\results\board_copy_20261214'
```

После проверки копии переместить каталоги `640` и `512` из `board_copy_...\03_resolution` в `results\03_resolution`. Скрипт назначения не перезаписывает существующий каталог.

## 7. Windows — переиспользовать 768, сформировать сводку и ZIP

```powershell
if (-not (Test-Path '.\results\03_resolution\768\benchmark\manifest.json')) {
  python .\tools\import_baseline.py `
    --benchmark-dir 'D:\study\diplom\RKNN_RESEARCH_PACKAGE_20261211\03_FULL_BENCHMARK\raw_results\full_20261211\yolov8s' `
    --metrics-dir 'D:\study\diplom\RKNN_RESEARCH_PACKAGE_20261211\04_METRICS_AND_ANALYSIS\yolov8s' `
    --output '.\results\03_resolution\768'
}
python .\tools\summarize_resolutions.py --results-root '.\results\03_resolution' --output '.\reports\03_resolution'
python .\tools\build_thesis_archive.py --output '.\03_RESOLUTION_THESIS_DATA.zip'
```

Компактная копия базы 768 уже подготовлена локально; условный блок оставлен для воспроизводимости после нового клонирования. Если системный Python не содержит зависимостей, эти команды можно выполнить в `.venv`; длительного инференса они не выполняют.
