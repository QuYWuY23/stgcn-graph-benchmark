"""Verify exported baseline evidence and write the agent2 report/handoff."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'step2/agent2'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', default='baseline-seed2026')
    name = parser.parse_args().run_name
    assert re.fullmatch(r'[A-Za-z0-9_-]+', name)
    run = OUT / name
    result, manifest = read(run / 'result.json'), read(run / 'manifest.json')
    assert result['status'] == 'completed_full_repository_baseline'
    assert manifest['status'] == 'completed'
    assert result['completed_epochs'] == 50 and result['global_step'] == 9150
    assert result['parameters'] == 333604
    assert digest(run / 'execution-driver.py') == manifest['driver_sha256']
    assert digest(run / 'reference-config.json') == manifest['reference_config_sha256']
    assert digest(run / 'requirements-lock.txt') == manifest['dependency_lock_sha256']
    for item in read(run / 'source-manifest.json')['files'] + manifest['data_manifest']['files']:
        assert digest(ROOT / item['path']) == item['sha256'], item['path']
    epochs = [json.loads(line) for line in (run / 'epochs.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [item['epoch'] for item in epochs] == list(range(1, 51))
    saves = [json.loads(line) for line in (run / 'saves.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [item['step'] for item in saves] == [1830, 3660, 5490, 7320, 9150]
    checkpoint = ROOT / result['checkpoint']
    assert checkpoint.name == 'STGCN-9150'
    for suffix in ['.meta', '.index', '.data-00000-of-00001']:
        assert Path(str(checkpoint) + suffix).stat().st_size > 0
    raw = pd.read_csv(str(ROOT / 'data/PeMSD7-M/PeMSD7_V_228.csv'), header=None).values
    mean, std = manifest['normalization']['mean'], manifest['normalization']['std']
    metric_differences = {}
    for split, first_day in [('val', 34), ('test', 39)]:
        export = np.load(str(run / (split + '-predictions.npz')))
        np.testing.assert_array_equal(export['steps'], [2, 5, 8])
        expected_truth = np.array([raw[day * 288 + start + np.array([14, 17, 20])]
                                   for day in range(first_day, first_day + 5) for start in range(268)])[:, :, :, None]
        expected_truth = (expected_truth - mean) / std
        np.testing.assert_array_equal(export['truth_normalized'], expected_truth)
        predictions = export['prediction_normalized']
        assert predictions.shape == (3, 1340, 228, 1) and np.isfinite(predictions).all()
        truth = np.swapaxes(expected_truth, 0, 1) * std + mean
        predicted = predictions * std + mean
        error = predicted - truth
        axes = (1, 2, 3)
        independent_metrics = np.stack([np.mean(np.abs(error) / (truth + 1e-5), axis=axes),
                                        np.mean(np.abs(error), axis=axes),
                                        np.sqrt(np.mean(error ** 2, axis=axes))], axis=1)
        measured = np.array([[row['MAPE_fraction'], row['MAE'], row['RMSE']] for row in result['metrics'][split]])
        np.testing.assert_allclose(independent_metrics, measured, rtol=0, atol=1e-12)
        metric_differences[split] = float(np.max(np.abs(independent_metrics - measured)))
    probe = np.load(str(run / 'equivalence-input.npz'))
    expected_probe = np.array([raw[34 * 288 + start:34 * 288 + start + 13] for start in range(3)])[:, :, :, None]
    np.testing.assert_array_equal(probe['input'], (expected_probe - mean) / std)
    assert probe['prediction'].shape == (3, 228, 1)
    assert result['restore']['all_global_variable_hashes_equal']
    assert result['restore']['global_variable_count'] == 76
    log_path = OUT / (name + '.log')
    log_bytes = log_path.read_bytes()
    # Windows PowerShell 5.1 native redirection writes UTF-16LE.
    log = log_bytes.decode('utf-16') if log_bytes.startswith(b'\xff\xfe') else log_bytes.decode('utf-8-sig')
    test_log = log.split('>> Loading saved model from ')[-1].split('Testing model finished!')[0]
    printed = re.findall(r'Time Step (\d+): MAPE\s+(\d+\.\d+)%; MAE\s+(\d+\.\d+); RMSE\s+(\d+\.\d+)\.', test_log)
    assert len(printed) == 3
    for actual, row in zip(printed, result['metrics']['test']):
        assert int(actual[0]) * 5 == row['horizon_minutes']
        np.testing.assert_allclose([float(value) for value in actual[1:]],
                                   [row['MAPE_percent'], row['MAE'], row['RMSE']], atol=0.00051, rtol=0)
    training_times = [float(value) for value in re.findall(r'Epoch\s+\d+ Training Time ([\d.]+)s', log)]
    assert len(training_times) == 50
    checks = {'status': 'passed', 'epochs': 50, 'optimizer_steps': 9150,
              'parameters': 333604, 'independent_metric_max_abs_difference': metric_differences,
              'raw_csv_truth_and_equivalence_probe_match': True,
              'author_test_batch1340_matches_export_batch50_to_print_precision': True,
              'author_stdout_metric_tolerance': 0.00051,
              'source_data_driver_and_lock_hashes_match': True,
              'summed_author_training_loop_seconds_from_rounded_log': sum(training_times),
              'restore': result['restore']}
    save(run / 'verification.json', checks)
    with (OUT / 'metrics.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['split', 'horizon_minutes', 'MAE', 'RMSE', 'MAPE_fraction', 'MAPE_percent', 'checkpoint', 'seed'])
        writer.writeheader()
        for split in ['val', 'test']:
            for row in result['metrics'][split]:
                writer.writerow(dict(row, split=split, checkpoint=result['checkpoint'], seed=manifest['seed']))
    rows = '\n'.join('| {} | {:.6f} | {:.6f} | {:.6f} |'.format(row['horizon_minutes'], row['MAE'], row['RMSE'], row['MAPE_percent'])
                     for row in result['metrics']['test'])
    mem_train, mem_all = result['memory_before_final_test'], result['memory_after_all_evaluation']
    report = '''# Агент 2 — полное исходное обучение, step2

Выполнен repository baseline STGCN(Cheb) на полном PeMSD7(M): **50 эпох,
9150 optimizer-step**, seed 2026. Это исходная конфигурация репозитория,
с итоговым latest checkpoint после 50-й эпохи, как принято координатором
в `step1/coordinator/review.md`. Метрики не выбирались по тесту.

## Результат

| Горизонт, минут | MAE | RMSE | MAPE, % |
| --- | ---: | ---: | ---: |
{rows}

Все 1340 test-окон, шаги 3/6/9 авторегрессии, исходный inverse Z-score,
MAPE с делителем `truth+1e-5` без маски. В JSON MAPE хранится и долей,
и процентом. Полная машинная таблица с val/test: [metrics.csv](metrics.csv).
Это измерения одной модели с одним seed; оценка разброса между seed
и сравнение графов здесь не выполняются. Сопоставление со статьёй относится
к агенту 1; отличия конфигурации описаны в `step1/agent1/settings.md`.

## Воспроизводимость

- Commit: `{commit}`. Tracked-checkout проверен чистым до запуска.
- Исполненный неизменённый код: `{run}/source/`; файл хешей — `source-manifest.json`.
- Драйвер: `{run}/execution-driver.py`, SHA256 `{driver}`.
- Конфиг: `{run}/reference-config.json`; seed задаётся через NumPy и TF до построения графа.
- Данные: исходные V/W с проверенными SHA256 из manifest; train/val/test 34/5/5 дней,
  9112/1340/1340 окон. Сокращения данных нет.
- Нормализация по train-окнам: mean `{mean}`, std `{std}`.
- Checkpoint: `{checkpoint}` (meta/index/data); latest после 50 эпох, не validation-best.
- Команды и методы измерения: [commands.md](commands.md).
- Stdout/stderr: `{log}`, `{stderr}`; `epochs.jsonl` и `saves.jsonl` фиксируют завершение эпох и сохранений.

Обёртки build/inference/save только наблюдают результаты и вызывают исходные
функции; математические операции, оптимизатор, расписание lr и исходный
выбор checkpoint сохранены. Снимок кода изолирован от будущей адаптации.

## Проверка артефактов

Исходный `model_test` восстановил итоговый checkpoint и оценил test одним
batch=1340, как `main.py`. Дополнительно выполнен экспорт прогнозов исходным
`multi_pred` с batch=50; значения совпадают с исходным выводом в пределах
его округления. NumPy-проверка пересчитала метрики по экспортированным
прогнозам и исходным CSV, проверила truth-индексы и точный вход для эквивалентности.
Подтверждены 50 эпох и шаги сохранения 1830/3660/5490/7320/9150.
Результаты: `{run}/verification.json`.

Все 76 global variables, включая optimizer slots и global step, восстановились
с совпадением SHA256. Прогноз и loss до/после сохранения: максимальная разница
прогноза `{prediction_diff}`, loss `{loss_before}` → `{loss_after}`;
допуск 1e-6 для CPU float32. Вход и эталон — `{run}/equivalence-input.npz`.

## Измеренные затраты

- CPU: {cpu}; {cpus} логических CPU, используется 2 intra-op и 2 inter-op потока.
- RAM компьютера: {ram_gib:.3f} GiB. Python 3.7.9, TensorFlow 1.15.0, CPU.
- Обучаемые параметры: **{parameters}** (сумма размеров trainable variables).
- Полный trainer с validation/test-мониторингом и сохранениями: **{training:.3f} с**.
- Сумма исходных training-loop интервалов из округлённого stdout: {loops:.3f} с.
- Исходная финальная оценка: {test_seconds:.3f} с; весь драйвер: {total:.3f} с.
- Пик Working Set до финальной оценки: {train_ws:.3f} GiB;
  lifetime пик после всех оценок: **{all_ws:.3f} GiB**.
- Пик commit процесса после всех оценок (PeakPagefileUsage): {all_commit:.3f} GiB.

Время измерено `perf_counter`; память — Windows `GetProcessMemoryInfo`,
high-water marks всего процесса, включая импорты, данные и сессии.
Working Set означает резидентную память; PeakPagefileUsage — commit процесса,
не объём чтения/записи pagefile. GPU не используется, GPU-память неприменима.

## Передача и ограничения

Агенту 1 доступны метрики, predictions, checkpoint, конфиг и логи для проверки
оценки и сравнения со статьёй. Агенту 3 переданы восстановимый checkpoint,
точный нормализованный вход, прогноз/loss и исходные adjacency/supports.
Подробности: [handoff.md](handoff.md). Передача выполнена файлами проекта;
это не подтверждение, что другие агенты уже их прочитали.

Авторские покомпонентные validation-минимумы из epochs.jsonl не представляют
один checkpoint. Итоговые числа выше вычислены только для STGCN-9150.
Включение baseline в будущую сравнительную серию требует совместимости
с ещё не закреплённым единым правилом validation-selection.
Ограничения происхождения данных и конфликт LayerNorm со строгим контролем
без межузлового обмена сохраняются; архитектура здесь не изменялась.

Общие gate/state агент 2 не изменял. Завершена исполнительская часть step2;
приёмка всей волны требует проверок агента 1 и координатора.
'''.format(rows=rows, commit=manifest['upstream_commit'], run=run.relative_to(ROOT).as_posix(),
           driver=manifest['driver_sha256'], mean=mean, std=std, checkpoint=result['checkpoint'],
           log=log_path.relative_to(ROOT).as_posix(), stderr='step2/agent2/' + name + '.stderr.log',
           prediction_diff=result['restore']['prediction_max_abs_difference'],
           loss_before=result['restore']['loss_before'], loss_after=result['restore']['loss_after'],
           cpu=manifest['hardware']['cpu'], cpus=manifest['hardware']['logical_cpus'],
           ram_gib=manifest['hardware']['physical_memory_bytes'] / 2**30, parameters=result['parameters'],
           training=result['seconds']['trainer_including_validation_and_saves'], loops=sum(training_times),
           test_seconds=result['seconds']['author_final_test'], total=result['seconds']['total_driver'],
           train_ws=mem_train['peak_working_set_bytes'] / 2**30, all_ws=mem_all['peak_working_set_bytes'] / 2**30,
           all_commit=mem_all['peak_pagefile_usage_bytes'] / 2**30)
    (OUT / 'report.md').write_text(report, encoding='utf-8')
    handoff = '''# Передача результатов агента 2, step2

Статус: полное исходное обучение и проверки завершены. Приёмка волны
принадлежит координатору. Общие gate/state не менялись.

## Агенту 1

- Манифест: `{run}/manifest.json`; измерения: `{run}/result.json`.
- Таблица: `step2/agent2/metrics.csv`, val/test, MAPE в долях и процентах.
- Прогнозы: `{run}/val-predictions.npz`, `test-predictions.npz`.
  `prediction_normalized`: [3,1340,228,1]; `truth_normalized`: [1340,3,228,1].
  Шаги zero-based [2,5,8], горизонты 15/30/45 минут. Mean/std внутри NPZ.
- Итоговый checkpoint: `{checkpoint}`. Latest после 50 эпох; не validation-best.
- Stdout/stderr: `step2/agent2/{name}.log`, `{name}.stderr.log`.
- Проверки: `{run}/verification.json`; протокол/конфиг: `reference-config.json`.
- Test-числа не использовались для выбора или настройки. Покомпонентные
  минимумы в epochs.jsonl не считать результатом одного checkpoint.

## Агенту 3

- Восстановление: `tf.train.import_meta_graph(checkpoint + '.meta')`, затем
  `saver.restore(sess, checkpoint)` в отдельном `tf.Graph`.
- Checkpoint: `{checkpoint}`, файлы `.meta`, `.index`, `.data-00000-of-00001`.
- Вход: `{run}/equivalence-input.npz`, ключ `input`, форма [3,13,228,1],
  первые три validation-окна исходного split. NumPy float64, TF feed приводит к float32.
  Ключ `prediction` — эталон [3,228,1], `loss` — исходный one-step L2 loss.
- TF feed: `data_input:0`, `keep_prob:0=1.0`; output collection `y_pred`.
- Loss tensor: `{loss_tensor}`; допуск baseline restore 1e-6, разница прогноза {diff}.
- `{run}/original-graph.npz`: `adjacency` — после авторского Gaussian,
  `supports` — фактически поданные float32 полиномы Чебышёва [228,684].
  Готовую adjacency не обрабатывать повторно как расстояния.
- Неизменённые исходники: `{run}/source/`; все 76 переменных восстановлены точно.

## Координатору

Отчёт: `step2/agent2/report.md`. Контрольные суммы: `step2/agent2/evidence-hashes.json`.
До принятия нужно содержательно проверить baseline_complete, baseline_cost,
а с агентом 1 — baseline_metrics и baseline_review. Не менять принятые evidence step1.
Новая архитектура и сравнения ожидают соответствующих переходов.
'''.format(run=run.relative_to(ROOT).as_posix(), checkpoint=result['checkpoint'], name=name,
           loss_tensor=result['restore']['loss_tensor'], diff=result['restore']['prediction_max_abs_difference'])
    (OUT / 'handoff.md').write_text(handoff, encoding='utf-8')
    files = [path for path in OUT.rglob('*') if path.is_file() and '__pycache__' not in path.parts
             and path.name != 'evidence-hashes.json' and not path.name.endswith('.tmp')]
    save(OUT / 'evidence-hashes.json', {'run': name, 'files': [
        {'path': path.relative_to(ROOT).as_posix(), 'sha256': digest(path), 'bytes': path.stat().st_size}
        for path in sorted(files)]})
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
