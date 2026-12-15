# Запуск исследования INT8

Длительные команды запускает исследователь. Пути ниже соответствуют текущему
рабочему месту; VM доступна из Windows как `kristina@127.0.0.1:2222`.

## Короткий вариант

Поскольку исходный датасет хранится на Windows, полностью выполнить подготовку
только внутри VM невозможно без копирования всей train-выборки. Подготовка и
передача 300 кадров объединены в одну Windows-команду:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File `
  "D:\study\diplom\rk3588_yolov8s_research\scripts\stage_int8_calibration.ps1"
```

После её завершения в Ubuntu VM требуется ровно одна команда:

```bash
cd /home/kristina/rk3588_model_preparing
./yolov8s/build_int8_512.sh
```

Первый сценарий формирует и передаёт калибровку, второй выполняет экспорт ONNX и
INT8-сборку с журналом. Оба безопасно пропускают уже завершённый этап и не
перезаписывают частичный результат.

## 1. Windows — калибровочная выборка

```powershell
$Python = "D:\study\diplom\railways\marking\venv310\Scripts\python.exe"
$Preparing = "D:\study\diplom\rk3588\rknn_converter"
& $Python "$Preparing\tools\build_calibration_set.py" `
  --images "D:\study\diplom\Railways_v3.yolov8\train\images" `
  --labels "D:\study\diplom\Railways_v3.yolov8\train\labels" `
  --output "$Preparing\calibration\yolov8s_512_seed20261214" `
  --count 300 --seed 20261214
```

Каталог не перезаписывается. При ошибке сохраните его для диагностики и задайте
новый `--output`. Проверьте `manifest.json`, `statistics.json` и наличие всех
четырёх классов. Тестовая выборка в команду не передаётся.

Скопируйте компактные сведения в исследовательский репозиторий; изображения не
копируются и не попадают в Git:

```powershell
$CalibrationReport = "D:\study\diplom\rk3588_yolov8s_research\experiments\03_quantization\calibration"
New-Item -ItemType Directory -Force -Path $CalibrationReport | Out-Null
Copy-Item "$Preparing\calibration\yolov8s_512_seed20261214\manifest.json", `
  "$Preparing\calibration\yolov8s_512_seed20261214\statistics.json", `
  "$Preparing\calibration\yolov8s_512_seed20261214\selected_images.csv", `
  "$Preparing\calibration\yolov8s_512_seed20261214\dataset.txt" `
  -Destination $CalibrationReport
```

## 2. Windows — передача калибровки и исходных весов в Ubuntu VM

```powershell
scp -P 2222 -r "D:\study\diplom\rk3588\rknn_converter\calibration\yolov8s_512_seed20261214" `
  kristina@127.0.0.1:/home/kristina/rk3588_model_preparing/calibration/
scp -P 2222 "D:\study\diplom\Railways_v3_models\yolov8s_Railways_v3.pt" `
  kristina@127.0.0.1:/home/kristina/rk3588_model_preparing/Railways_v3_models/
```

## 3. Ubuntu VM — портирование

```bash
cd /home/kristina/rk3588_model_preparing
./yolov8s/.venv/bin/python -c 'import importlib.metadata as m; assert m.version("rknn-toolkit2")=="2.5.0"'
chmod +x yolov8s/pt_to_rknn.sh yolov8s/pt_to_rknn_int8_512.sh
./yolov8s/pt_to_rknn_int8_512.sh \
  Railways_v3_models/yolov8s_Railways_v3.pt \
  calibration/yolov8s_512_seed20261214/dataset.txt \
  yolov8s/exports/yolov8s_Railways_v3_512_int8.rknn
```

Это длительная команда. Она выводит прогресс и сохраняет рядом `.conversion.log`,
`.conversion.json`, ONNX и RKNN. Существующие FP16-файлы не затрагиваются. Если
команда прервалась, не удаляйте журнал; выберите другой выходной путь или после
осознанного сохранения неудачных файлов используйте общий конвертер с `--force`.

После завершения:

```bash
sha256sum yolov8s/exports/yolov8s_Railways_v3_512_int8.*
grep -Ei 'warning|fallback|float|quant' yolov8s/exports/yolov8s_Railways_v3_512_int8.conversion.log > \
  yolov8s/exports/yolov8s_Railways_v3_512_int8.warnings.txt || true
```

## 4. Windows — получение модели и передача проекта на RK3588

```powershell
scp -P 2222 kristina@127.0.0.1:/home/kristina/rk3588_model_preparing/yolov8s/exports/yolov8s_Railways_v3_512_int8.rknn `
  "D:\study\diplom\rk3588_yolov8s_research\models\"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File `
  "D:\study\diplom\rk3588_yolov8s_research\scripts\upload_quantization.ps1" `
  -ModelInt8 "D:\study\diplom\rk3588_yolov8s_research\models\yolov8s_Railways_v3_512_int8.rknn"
```

Скопируйте `.conversion.json` и `.warnings.txt` в
`experiments/03_quantization/conversion/`, а полный `.conversion.log` — в
локальный `logs/`. Они не нужны плате; `.log` исключён из Git и компактного ZIP.

## 5. RK3588 — smoke FP16/INT8

```bash
ssh pi@192.168.3.72
cd /home/pi/rk3588_yolov8s_research
bash scripts/run_quantization_smoke.sh
bash scripts/build_quantization_visuals.sh
```

Проверить:

```bash
grep '"errors": \[\]' results/03_quantization/smoke/smoke_results.json
cat results/03_quantization/smoke/tensor_comparison.json
```

До полного прогона визуально просмотрите пять JPG в
`results/03_quantization/comparisons`. Runtime запрашивает float32-выходы через
`want_float=1`; scale/zero point вручную применять нельзя.

## 6. RK3588 — полный последовательный прогон

```bash
nohup bash -lc 'bash scripts/run_quantization_full.sh && bash scripts/evaluate_quantization.sh' \
  > logs/quantization_driver.log 2>&1 &
echo $!
tail -f logs/quantization_benchmark_int8.log
```

`Ctrl+C` завершает только просмотр `tail`. Проверка результата:

```bash
grep '"status": "complete"' results/03_quantization/int8/benchmark/manifest.json
test -f results/03_quantization/int8/metrics/metrics.json && echo 'INT8 COMPLETE'
```

## 7. Windows — получение результатов

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File `
  "D:\study\diplom\rk3588_yolov8s_research\scripts\fetch_quantization_results.ps1"
```

## 8. Windows — сводные таблицы и архив

```powershell
$Python = "D:\study\diplom\railways\marking\venv310\Scripts\python.exe"
cd D:\study\diplom\rk3588_yolov8s_research
& $Python tools\import_quantization_result.py `
  --source results\board_quantization_copy\03_quantization
& $Python tools\summarize_quantization.py
& $Python tools\build_quantization_archive.py
```

Ни один этап не перезаписывает завершённый результат без явного `--force`.
