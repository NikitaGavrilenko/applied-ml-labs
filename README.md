# Прикладные задачи машинного обучения

Общий репозиторий лабораторных. Каждая работа находится в своей папке со своими зависимостями, данными, кодом, результатами и инструкцией запуска.

| Работа | Тема и инструкция | Итоговый отчёт |
|---|---|---|
| 01 | [LLM и MIRACL ru](labs/lab01-llm-miracl/README.md) | [Word](labs/lab01-llm-miracl/report/Lab1_MIRACL_final.docx), [PDF](labs/lab01-llm-miracl/report/Lab1_MIRACL_final.pdf) |
| 02 | [Мультимодальный финансовый прогноз](labs/lab02-multimodal/README.md) | [Word](labs/lab02-multimodal/report_lab2.docx) |
| 03 | [Мультиагентное обучение для поиска](labs/lab03-marl-agentic-search/README.md) | [Word](labs/lab03-marl-agentic-search/report_lab3.docx) |
| 04 | [Методы оптимизации и стохастические процессы](labs/lab04-stochastic-optimization/README.md) | [Word](labs/lab04-stochastic-optimization/report_lab4.docx) |
| Семинар 1 | [Геокодирование, H3 и OpenStreetMap](seminars/seminar01-geospatial/README.md) | [Ноутбук](seminars/seminar01-geospatial/seminar01_geospatial.ipynb), [карта](seminars/seminar01-geospatial/results/kepler_map.html) |

## Структура

```text
applied-ml-labs/
  README.md
  labs/
    lab01-llm-miracl/
    lab02-multimodal/
    lab03-marl-agentic-search/
    lab04-stochastic-optimization/
  seminars/
    seminar01-geospatial/
```

Внутри каждой работы находятся README, requirements.txt, исходный код и артефакты. Имена готовых отчётов сохранены. Методички находятся рядом со своей работой в локальной копии.

## Запуск

Для лабораторных № 1–3 перейдите в папку работы, установите зависимости и выполните `python run_all.py`. Команды для лабораторной № 4 и семинара приведены в их README. Для проверки готовых результатов не обязательно повторять обучение.

## Следующие работы

Создавайте `labs/lab05-<topic>` и далее; добавляйте строку в таблицу выше. Для каждой работы нужны отдельные README, зависимости, код и результаты. Общие данные и универсальный ML-пайплайн заранее не создаются. Новая работа не вкладывается в предыдущую и не содержит собственного Git-репозитория.

Git-команды выполняются из корня `applied-ml-labs`. Большие веса, окружения, сырые архивы и временные файлы исключаются через `.gitignore` соответствующей работы. Для данных сохраняются источники, версии, лицензии и контрольные суммы.
