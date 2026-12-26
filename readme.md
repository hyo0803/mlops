# Курс MLOps
Это учебный проект, направленный на создание модели машинного обучения для прогнозирования цен на жилье. 
Папка с [лекциями курса](https://drive.google.com/drive/folders/1HsI7IYoc-BrBrA6SRhxm1tzyCLtwnKht?usp=sharing).  
Модель использует различные характеристики объектов недвижимости для предсказания их рыночной стоимости.

## Защита семинаров

Отчет по семинарам сдается в личной беседе.  
Сделайте форк репозитория или заведите свой. 
Под каждую тему заводите отдельную ветку, merge в main через pull request. 
Ветки после PR не удалять! 
После прохождения курса ваш репо помимо main должен содержать следующие dev ветки: 
1. Разработка дизайн документа
2. Внедрение DVC
3. Внедрение MLflow
4. Внедрение дашборда мониторинга, CI/CD github actions
5. Внедрение чата Haystack + Ollama


### Архитектура сервиса 
![](img/arch.png)


### Первый запуск

Нужны Python 3.12 и Docker Desktop.
```bash
git clone https://github.com/hyo0803/mlops.git && cd mlops
./start.sh
./start.sh stop       # остановить
```
Скрипт сам создаёт venv, `.env` с токеном API (токен покажется в окне), скачивает данные из DVC,
запускает Docker, поднимает сервис, MLflow, Prometheus и Grafana, а при пустом MLflow обучает модель.
Повторный запуск ничего не пересоздаёт.

Хранилище DVC — локальная папка `../dvc-storage` рядом с репозиторием, в git её нет. На другом компьютере
её нужно скопировать, иначе `dvc pull` не найдёт данные и модель. Тестам (`pytest`) данные не нужны.

- сервис: http://127.0.0.1:8000, журнал запросов: http://127.0.0.1:8000/dashboard
- Grafana: http://127.0.0.1:3000 (admin / admin), Prometheus: http://127.0.0.1:9090
- MLflow: http://127.0.0.1:5001

Без Docker: `python scripts/init_env.py && python -m service.app` → http://127.0.0.1:5050.
Для RAG-чата нужна [Ollama](https://ollama.com): `ollama pull nomic-embed-text && ollama pull qwen2.5:3b`.

Запрос к API без формы:
```bash
curl -X POST http://127.0.0.1:5050/api/numbers \
  -H "Authorization: Bearer $(grep APP_TOKEN .env | cut -d= -f2)" \
  -H "Content-Type: application/json" \
  -d '{"date":"2026-12-01","geo_lat":55.75,"geo_lon":37.6,"building_type":2,"object_type":1,
       "level":7,"levels":17,"rooms":2,"area":54,"kitchen_area":10}'
```

### Что где
| Тема | Ветка | Описание |
|---|---|---|
| Дизайн-документ | `sem1-design-doc` | [design_doc.md](design_doc.md) |
| DVC | `sem2-dvc` | [docs/sem2-dvc.md](docs/sem2-dvc.md) |
| MLflow | `sem3-mlflow` | [docs/sem3-mlflow.md](docs/sem3-mlflow.md) |
| Мониторинг, CI/CD | `sem4-monitoring-ci` | [docs/sem4-monitoring-ci.md](docs/sem4-monitoring-ci.md) |
| RAG-чат | `sem5-rag` | [docs/sem5-rag.md](docs/sem5-rag.md) |
| Автообновление модели | `auto-retrain` | [docs/auto-retrain.md](docs/auto-retrain.md) |
| Новый сбор данных, оценка на свежем рынке | `temporal-eval` | [docs/temporal-eval.md](docs/temporal-eval.md) |

## Содержание курса

### Тема 1. Введение в MLOps
* Введение в MLOps
* Бизнес анализ
* Дизайн документ

### Тема 2 Data Ops
* Форматы и модели данных
* Настройка конвеера сбора данных
* Отбор и разметка данных. Несбалансированные выборки
* Аугментация данных
* Предварительная обработка  признаков

### Тема 3 Model Ops

* Разделение выборки и утечка данных
* Постановка задачи ML
* Виды моделей ML и рекомендации по выбору
* Выбор функции потерь
* Ансамбли моделей
* Разработка, трекинг и логирование
* Mlflow: сценарии, архитектура, альтернативы
* Auto ML
* Распределенное обучение
* Офлайн оценка
* Оценка подмножеств (срезов) данных

### Тема 4 Dev Ops
* Разработка моделей предиктивной аналитики и оценка метрик
* Внедрение моделей в бизнес
* Инфраструктура инференса моделей


### Тема 5 LLM Ops

* Модель, промпты и данные
* RAG и оценка качества
* Развертывание и мониторинг

## Лицензирование
Этот проект распространяется под лицензией MIT. 
Смотрите файл LICENSE для деталей.

## Контакты
Для вопросов и предложений обращайтесь:
* Email: ailabintsev@fa.ru
