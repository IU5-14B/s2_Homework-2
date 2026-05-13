# Обработка медицинской диаграммы

Python-реализация задания для изображения `0006pic001.jpg`.

## Запуск

Полный запуск проекта одной командой:

```bash
./run.sh
```

Для обработки конкретного изображения:

```bash
./run.sh 0006pic001.jpg
```

Скрипт создаёт `.venv` при необходимости, устанавливает зависимости из `requirements.txt`, очищает предыдущие сгенерированные результаты, запускает основной pipeline и строит демонстрационные графики.

Ручной запуск основного pipeline:

```bash
python3 python/main.py
```

Если в корне лежит несколько изображений, скрипт выводит список и берёт первое по имени. Конкретный файл можно передать явно:

```bash
python3 python/main.py 0006pic001.jpg
```

## Результаты

- `results/result.csv` — итоговый временной ряд с шагом 1 секунда.
- `results/first_graph_timeseries.csv` — восстановленный первый график.
- `results/second_graph_timeseries.csv` — восстановленный второй график.
- `results/final_report.md` — размерность изображения, длительность и итоговые выводы.
- `results/debug/` — проверочные маски, линии сетки и overlay-графики.
- `demonstration plots/` — отдельные демонстрационные графики по аналогии с проектом `s2_project2`.

## Демонстрационные графики

После основного запуска:

```bash
python3 "demonstration plots/make_demonstration_plots.py"
```

Будут созданы `first_trace_from_coordinates.png`, `second_trace_from_coordinates.png`, `first_trace_overlay.png`, `second_trace_overlay.png`, `calibrated_timeseries.png` и `demonstration_summary.png`.

Алгоритм выполняет выравнивание по линиям сетки, определяет размер изображения и длительность по вертикальной сетке, выделяет два графика, переводит пиксельные координаты в значения шкал и сохраняет CSV.
