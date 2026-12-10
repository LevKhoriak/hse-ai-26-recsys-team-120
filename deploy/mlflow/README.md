# Общий MLflow

Локальные эксперименты не требуют MLflow. Для публикации получите командный логин и пароль у Льва. Настройте `MLFLOW_TRACKING_URI=https://mlflow.leokh.dev`, `MLFLOW_TRACKING_USERNAME` и `MLFLOW_TRACKING_PASSWORD` в локальном `.env` или окружении. Не сохраняйте пароль в Git.

```bash
# Новый прогон: сначала все локальные файлы, затем отправка сводки
uv run --frozen --extra tracking python -m recsys.yearly_eval -v --mlflow
# Отправить существующий прогон (в том числе повторить после сетевой ошибки)
uv run --frozen --extra tracking python -m recsys.tracking data/runs/<run_id>
```

Эксперимент `yearly-eval` содержит параметры, nDCG@50/100, время и отчёты: `manifest.json`, `metrics.json` (включая сегменты и, для нескольких фолдов, `by_year`), `timing.json`, `config.json` (если есть). Для TopPopular в **Logged models** сохраняем загружаемый pyfunc (код ранжирования и таблица популярности). URI записан в теге `ranking_model_uri` (для нескольких фолдов — `ranking_model_uri.<год>`): `mlflow.pyfunc.load_model(uri).predict(pd.DataFrame({"limit": [100]}))` возвращает упорядоченных кандидатов без фильтра истории. Общие правила итоговой выдачи применяет `recsys.serving.assemble`. Выдачу, историю и тестовые цели по пользователям не выгружаем. Тег `training_entrypoint` указывает исходный пайплайн, а `Source` может показывать скрипт импорта.

Привязка — тег `local_run_id` на сервере и `mlflow.json` в локальной папке. Повторная последовательная отправка того же завершённого прогона использует его ID и добавляет пакет модели, если его не было.

## Сервер

Стек в `~/recsys-mlflow` на `leokh.dev`: SQLite и артефакты на постоянном диске `state/`, без S3 и отдельного Postgres. MLflow не публикует порт хоста. Все запросы к нему снаружи контейнерной сети идут через Caddy с Basic Auth (`gateway`). Внешний Caddy обслуживает TLS и передаёт `mlflow.leokh.dev` на `recsys-mlflow-gateway:8080` через сеть `app_default`. Для сертификата нужна DNS-запись поддомена на этот сервер.

- Проверить состояние: `cd ~/recsys-mlflow && docker compose ps`. Обновить: `docker compose up -d`. В `.env` на сервере только `TEAM_HASH` (bcrypt в одинарных кавычках); пароль распространяется отдельно. Каталог `state/` должен быть доступен UID 1000.
- Администрирование до появления DNS: `ssh -N -L 15050:127.0.0.1:5050 leo@leokh.dev`, затем `MLFLOW_TRACKING_URI=http://127.0.0.1:15050`. Через туннель тоже нужна авторизация.
- Для согласованного бэкапа остановите `tracking`, скопируйте весь `state/` в защищённое хранилище и запустите `tracking` снова. Автоматический бэкап не настроен.
