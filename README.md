# YOLOv8s research on RK3588

Воспроизводимое исследование YOLOv8s на FriendlyELEC CM3588-Plus (Rockchip RK3588). Выполнены сравнение входных разрешений, исследование предварительной обработки и INT8-квантования. Эксперимент `04_roi` исследует пространственную связь обнаружений `train` и `rails` без кадрирования полного кадра.

## Структура

- `core/` — RKNN Runtime, letterbox, DFL-декодирование, benchmark и COCOeval;
- `configs/` — по одной конфигурации на разрешение;
- `experiments/03_resolution/` — описание эксперимента;
- `scripts/` — подготовка RK3588, контрольный и полный прогоны, обмен с Windows;
- `tools/` — импорт результата 768, сводные CSV и компактный ZIP;
- `docs/` — протокол и пошаговый запуск;
- `results/`, `logs/`, `models/` — локальные артефакты, исключённые из Git;
- `reports/` — компактные сводные таблицы, которые можно хранить в Git.

Команды исследования разрешений приведены в [docs/RUNBOOK.md](docs/RUNBOOK.md), предварительной обработки — в [docs/RUNBOOK_PREPROCESSING.md](docs/RUNBOOK_PREPROCESSING.md), квантования — в [docs/RUNBOOK_QUANTIZATION.md](docs/RUNBOOK_QUANTIZATION.md), динамического пространственного ограничения — в [docs/RUNBOOK_ROI.md](docs/RUNBOOK_ROI.md), диагностического GT ROI — в [docs/RUNBOOK_ROI_GT.md](docs/RUNBOOK_ROI_GT.md). Скрипты длительных операций запускает исследователь. При повторном запуске завершённый каталог пропускается, а неполный сохраняется для диагностики.

Ключевые условия: `maxDets=300`, NPU core mask `7`, 10 прогревочных инференсов, quality confidence `0.001`, performance confidence `0.25`, NMS IoU `0.70`. Порядок классов: `person, rails, train, vehicle`.

Быстрый синтаксический контроль не требует платы:

```bash
python3 -m compileall -q core tools
python3 tools/summarize_resolutions.py --help
python3 tools/build_thesis_archive.py --help
```
