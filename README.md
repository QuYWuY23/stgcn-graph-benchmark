# STGCN на PeMSD7(M)

[Отчёт, 2 страницы](STGCN_final.pdf) · [Сравнение графов](comparison/report.md) · [Промышленные данные](industrial/report.md)

Модель прогнозирует скорость на 228 датчиках по последнему часу измерений. Для сравнения с таблицей 2 [статьи Yu, Yin и Zhu](https://ijcai.org/proceedings/2018/0505.pdf) использованы две конфигурации. Первая повторяет настройки авторского репозитория. Во второй выходы слоёв обоих блоков имеют 64/16/64 канала. Календарные границы выборок по CSV восстановить нельзя.

## Проверка графов без обучения

Из корня проекта в окружении с NumPy и SciPy выполните

~~~sh
python check_graphs.py
~~~

Скрипт строит полиномы Чебышёва для трёх матриц и сравнивает их с сохранёнными операторами. Данные о скорости и GPU для этой проверки не нужны.

## Код и результаты

- [Модель 64/16/64](paper64/external/models/base_model.py) принимает симметричную матрицу смежности через аргумент adjacency. [Проверка на одном окне](paper64/audit.py) и [результаты](paper64/audit.json) показывают, как замена матрицы влияет на оба пространственных блока.
- [Исходная конфигурация с внешним графом](step3/agent3/source) использовалась для [девяти обучений](comparison/runs.csv). Для каждого из трёх графов использованы seed 2026, 2027 и 2028. Случайная матрица одна на всю серию.
- [Пилот](industrial/pilot.py) охватывает фрагменты MetroPT-3 и HAI. Для него нужны отдельные данные, описанные в отчёте о переносе.
- Для сборки PDF запустите в Windows команду `python build_final.py` с установленными ReportLab, Arial и Consolas.

## Данные и окружение

Исходный код основан на [VeritasYin/STGCN_IJCAI-18](https://github.com/VeritasYin/STGCN_IJCAI-18/tree/4ab75ab69af354d6a0ab86aefa082d389b187127) ([BSD 2-Clause](step3/agent3/source/LICENSE)). Чтобы подготовить данные и пакет для GPU, выполните из корня проекта

~~~sh
git clone https://github.com/VeritasYin/STGCN_IJCAI-18.git upstream/STGCN_IJCAI-18
git -C upstream/STGCN_IJCAI-18 checkout 4ab75ab69af354d6a0ab86aefa082d389b187127
python -m zipfile -e upstream/STGCN_IJCAI-18/dataset/PeMSD7_Full.zip data/PeMSD7-M
python paper64_pack.py
~~~

Сверьте два CSV для 228 датчиков с [контрольными суммами](step1/agent2/data-manifest.json). Для запуска распакуйте paper64.zip в отдельный каталог Linux. В job.sh укажите путь envdir к окружению TensorFlow 2.15 с GPU, NumPy, pandas и SciPy. Скрипт запускается из каталога распаковки на выделенном GPU. Он выполняет пробную эпоху и полное обучение. Для исходного CPU-запуска использовались Python 3.7.9 и [TensorFlow 1.15](step1/agent2/requirements.txt).

В репозитории сохранены код и сводные результаты. Полные журналы серии, прогнозы, веса, локальные файлы приёмки и окружения в него не входят. Скриптам аудита обучения и сборки очереди нужны эти материалы. Для paper64/audit.py нужны paper64.zip, каталог full из запуска в paper64/full и окружение TensorFlow 1.15. Скрипт заново создаёт копии кода в paper64/author и paper64/external.
