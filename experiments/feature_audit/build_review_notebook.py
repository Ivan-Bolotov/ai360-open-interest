"""Write the executed, model-free review notebook for the delivered audit tables."""
from pathlib import Path

import nbformat as nb
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

cells = [
    ('markdown', """# AI360 · проверка признаков открытого интереса

**NG, NR, BR · 9 декабря 2026 года**

Аудит данных, временного порядка и взаимодействий. Обучение торговых моделей не требуется. Постановка, определения групп и воспроизведение приведены в README. По итогам 2026 года выделены кандидаты на отложенный тест, поскольку этот период уже изучен."""),
    ('code', """from pathlib import Path

import pandas as pd
from IPython.display import Image, display

results = Path('results')
figures = Path('figures')
roles = pd.read_csv(results / 'column_roles.csv')
columns = roles.loc[roles.role.eq('feature'), 'column'].tolist()
features = pd.read_parquet(results / 'oi_prepared_features.parquet')
print(f'{len(features):,} наблюдений, {len(columns)} доступных признаков')
display(features.groupby('ticker').size().rename('наблюдения'))
assert not set(columns) & {'entry_open', 'exit_open', 'target_bps', 'target_5m_bps', 'target_60m_bps'}"""),
    ('markdown', """## 1. Временной порядок и пять минут

Контраст — средняя доходность верхнего квинтиля изменения OI минус средняя в нижнем квинтиле. Цена до окна показывает диагностическую обратную связь. Цена после публикации относится к потенциально доступному сигналу. Временной порядок сам по себе не устраняет общие причины."""),
    ('code', """timing = pd.read_csv(results / 'timing_effects.csv')
selection = timing.query('feature == "fiz_people_delta_5m" and horizon_mins == 5 and window == "after"')
display(selection[['ticker', 'effect_bps', 'ci_lo_bps', 'ci_hi_bps', 'p_holm',
                   'stratified_effect_bps']].round(4))
display(Image(filename=str(figures / 'oi_timing.png')))
checks = pd.read_csv('independent_timing_checks.csv')
display(checks.round(4))"""),
    ('markdown', """## 2. Взаимодействия и величина движения

Взаимодействие — разность двух контрастов OI между верхней и нижней группами рыночного контекста. Визуализация показывает будущий модуль доходности и число наблюдений. Ни одно взаимодействие для направления 15-минутной доходности не прошло поправку Холма. Размер движения и знак полезно проверять раздельно."""),
    ('code', """interactions = pd.read_csv(results / 'interactions.csv')
selection = interactions.loc[interactions.target.eq('abs_target_bps') & interactions.p_holm.lt(.05)]
display(selection[['ticker', 'oi_feature', 'context', 'effect_bps', 'p_holm',
                   'min_cell_n', 'effect_15min_grid_bps']].round(5))
display(Image(filename=str(figures / 'oi_interactions.png')))"""),
    ('markdown', """## 3. Пропуски, хвосты, смена масштаба

Сырые счётчики позволяют отличить рост числителя от уменьшения знаменателя. Пропуски в локальной нормировке отражают нехватку последовательных наблюдений или вырожденный масштаб. Сравнение распределений по времени показывает, почему оценки нормировки нужно фиксировать по доступному прошлому."""),
    ('code', """coverage = pd.read_csv(results / 'feature_coverage.csv')
selection = coverage[coverage.field.isin(['past_log_volume_15m', 'past_rv_15m',
                                        'fiz_people_robust_z', 'target_60m_bps'])]
display(selection.pivot(index='field', columns='ticker', values='missing_pct').round(2))
display(Image(filename=str(figures / 'oi_distributions.png')))"""),
]
path = Path(__file__).resolve().parent
shell = InteractiveShell.instance()
import os
os.chdir(path)
book = nb.v4.new_notebook(metadata={'kernelspec': {'name':'python3', 'display_name':'Python 3', 'language':'python'}})
for kind, source in cells:
    if kind == 'markdown':
        book.cells.append(nb.v4.new_markdown_cell(source))
        continue
    cell = nb.v4.new_code_cell(source)
    with capture_output() as captured:
        execution = shell.run_cell(source)
    execution.raise_error()
    cell.execution_count = sum(c.cell_type == 'code' for c in book.cells) + 1
    if captured.stdout:
        cell.outputs.append(nb.v4.new_output('stream', name='stdout', text=captured.stdout))
    cell.outputs.extend(nb.v4.new_output('display_data', data=out.data, metadata=out.metadata)
                        for out in captured.outputs)
    book.cells.append(cell)
nb.validate(book)
nb.write(book, path / '05_oi_feature_audit.ipynb')
