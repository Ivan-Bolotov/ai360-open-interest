"""Render the four-page AI360 data-stage memo from the exported diagnostics."""
from pathlib import Path
import argparse

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent
FONT = Path('/usr/share/fonts/truetype/dejavu')
pdfmetrics.registerFont(TTFont('DV', str(FONT / 'DejaVuSans.ttf')))
pdfmetrics.registerFont(TTFont('DVB', str(FONT / 'DejaVuSans-Bold.ttf')))
pdfmetrics.registerFontFamily('DV', normal='DV', bold='DVB')
INK, MUTED, TEAL, STROKE = map(colors.HexColor, ('#152C3C', '#465B68', '#146766', '#D6E3E7'))
SKY = colors.HexColor('#EFF6F7')
WIDTH = 174 * mm
STYLES = {
    'title': ParagraphStyle('title', fontName='DVB', fontSize=26, leading=31, textColor=INK, spaceAfter=12),
    'deck': ParagraphStyle('deck', fontName='DV', fontSize=10.4, leading=16, textColor=MUTED, spaceAfter=14),
    'h2': ParagraphStyle('h2', fontName='DVB', fontSize=16, leading=21, textColor=INK, spaceBefore=4, spaceAfter=9),
    'h3': ParagraphStyle('h3', fontName='DVB', fontSize=11.2, leading=16, textColor=TEAL, spaceBefore=9, spaceAfter=4),
    'body': ParagraphStyle('body', fontName='DV', fontSize=9.4, leading=14.5, textColor=INK, spaceAfter=8),
    'note': ParagraphStyle('note', fontName='DV', fontSize=8.2, leading=12.4, textColor=MUTED, spaceAfter=8),
    'cell': ParagraphStyle('cell', fontName='DV', fontSize=8.2, leading=12.1, textColor=INK, alignment=TA_LEFT),
    'header': ParagraphStyle('header', fontName='DVB', fontSize=8.1, leading=11.6, textColor=TEAL),
}


def p(text, style='body'):
    return Paragraph(text, STYLES[style])


def grid(headers, rows, width):
    data = [[p(str(s), 'header') for s in headers]] + [[p(str(s), 'cell') for s in row] for row in rows]
    table = Table(data, colWidths=[d * mm for d in width], hAlign='LEFT', repeatRows=1)
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), SKY),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 8), ('RIGHTPADDING', (0, 0), (-1, -1), 7),
        ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LINEBELOW', (0, 0), (-1, -1), .45, STROKE),
    ]))
    return table


def chart(filename, max_height=96):
    image = ROOT / 'figures' / filename
    with PILImage.open(image) as pix:
        w, h = pix.size
    width = min(WIDTH, max_height * mm * w / h)
    display = Image(str(image), width=width, height=width * h / w)
    display.hAlign = 'CENTER'
    return display


def small_space():
    return Spacer(1, 7)


def number(value, digits=2):
    return f'{value:.{digits}f}'.replace('.', ',').replace('-', '−')


def frame(canvas, doc):
    w, h = A4
    canvas.setStrokeColor(STROKE)
    canvas.setLineWidth(.6)
    canvas.line(18 * mm, h - 17 * mm, w - 18 * mm, h - 17 * mm)
    canvas.setFont('DVB', 8)
    canvas.setFillColor(TEAL)
    canvas.drawString(18 * mm, h - 12 * mm, 'AI360  /  ОТКРЫТЫЙ ИНТЕРЕС')
    canvas.setFont('DV', 8)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(w - 18 * mm, h - 12 * mm, '9 декабря 2026')
    canvas.line(18 * mm, 15 * mm, w - 18 * mm, 15 * mm)
    canvas.drawString(18 * mm, 10.1 * mm, 'Подготовка данных и признаков')
    canvas.drawRightString(w - 18 * mm, 10.1 * mm, str(doc.page))


def build(output):
    result = ROOT / 'results'
    times = pd.read_csv(result / 'timing_effects.csv')
    interaction = pd.read_csv(result / 'interactions.csv')
    main = pd.read_csv(result / 'main_effects.csv')
    coverage = pd.read_csv(result / 'feature_coverage.csv')
    dist = pd.read_csv(result / 'distributions.csv')
    counts = coverage[coverage.field.eq('target_bps')].set_index('ticker').n.to_dict()
    count_text = ' · '.join(f'{name} {counts[name]:,}'.replace(',', ' ') for name in ('NG', 'NR', 'BR'))
    details = []
    for market in ('NG', 'NR', 'BR'):
        r = times.query('ticker == @market and feature == "fiz_people_delta_5m" and horizon_mins == 5 and window == "after"').iloc[0]
        details.append((market, number(r.effect_bps), f'{number(r.ci_lo_bps)} … {number(r.ci_hi_bps)}',
                        number(r.p_holm, 4), number(r.stratified_effect_bps)))
    significant = interaction[(interaction.target == 'abs_target_bps') & (interaction.p_holm < .05)]
    lookup = {
        ('NR', 'fiz_people_delta_5m'): 'NR · изменение отношения физлиц × прошлое движение цены',
        ('NR', 'fiz_people_robust_z'): 'NR · отклонение отношения физлиц от локальной нормы × прошлое движение цены',
        ('BR', 'yur_contracts_delta_5m'): 'BR · изменение отношения юрлиц по контрактам × прошлый объём',
    }
    tests = [(lookup[(r.ticker, r.oi_feature)], number(r.effect_bps), number(r.p_holm, 5),
              f'{r.min_cell_n:,}'.replace(',', ' ')) for r in significant.itertuples()]
    dist_rows = []
    for ticker in ('NG', 'NR', 'BR'):
        d = dist.query('ticker == @ticker and feature == "target_bps"').set_index('period')
        rv = coverage.query('ticker == @ticker and field == "past_rv_15m"').missing_pct.iloc[0]
        z = coverage.query('ticker == @ticker and field == "fiz_people_robust_z"').missing_pct.iloc[0]
        dist_rows.append((ticker, number(d.loc['2025','std'], 1), number(d.loc['2026','std'], 1),
                          number(d.loc['2026','excess_kurtosis'], 1), number(rv, 1), number(z, 1)))
    flow = [
        p('Открытый интерес перед<br/>движением цены', 'title'),
        p('Расширенный аудит признаков на фьючерсах NG, NR и BR.<br/>Цель этапа — проверить качество данных, направление связи во времени и пригодность признаков для будущего прогноза.', 'deck'),
        grid(['Проверка', 'Результат', 'Решение'], [
            ('Краткосрочное направление', 'После больших пятиминутных изменений log(лонг/шорт) физлиц доходность на следующих пяти минутах ниже примерно на <b>2,2 б.п.</b> у NG и NR.', 'Кандидат для проверки на новом периоде. На Brent сопоставимый эффект отсутствовал.'),
            ('Величина движения', 'Три взаимодействия OI прошли поправку Холма для модуля 15-минутной доходности. Для знаковой 15-минутной доходности таких взаимодействий не было.', 'Сохранить признаки для будущего теста прогноза волатильности или размера движения.'),
            ('Временной порядок', 'Связи с ценой заметны до окна изменения OI, в самом окне и местами после публикации. У NG для пятиминутного примера в самом окне +23,21 б.п., после него −2,20 б.п.', 'Причинное влияние OI остаётся неопределённым. Раздельно изучать реакцию и опережение.'),
        ], [43, 82, 49]), small_space(),
        p('Данные и правила сравнения', 'h2'),
        p(f'<b>164 116 наблюдений.</b> {count_text}. Из кэша MOEX восстановлено 1 050 465 уникальных минутных свечей по выбранным сериям. Контракт определяется заранее по прошлой торговой информации. Метки публикации, вход, выход и исходные цены сверены с кэшем.'),
        p('Признаки рассчитывались по информации до условного входа. Лаги и окна прерываются на пропусках или смене контракта. Границы квантилей для каждого месяца определяются по предыдущим месяцам. В диагностике 2026 года использованы 5-дневные блоки торговых дней и поправка Холма отдельно для трёх семейств сравнений.'),
        p(f'{len(main)} одномерных контраста, {len(interaction)} взаимодействия, {len(times)} сравнения до/внутри/после. Конфигурации используют один архивный период, поэтому это разведочный анализ. Результат требует проверки на новых данных. Прогнозные модели здесь не обучались.', 'note'),
        PageBreak(),
        p('Цена и OI. Что движется раньше', 'h2'),
        p('Высокий и низкий квантили пятиминутного изменения log(лонг/шорт) физлиц. Для каждой строки сравнения три ценовых окна строятся на общей выборке и по одной серии. Окно «до» заканчивается перед началом изменения OI, а окно «после» начинается в первую полную минуту после публикации.'),
        chart('oi_timing.png', 95), small_space(),
        grid(['Рынок', 'Следующие 5 мин, б.п.', '95% БИ, б.п.', 'p Холма', 'В сопоставимых группах, б.п.'], details, [18, 38, 48, 28, 42]), small_space(),
        p('БИ получены блочным бутстрэпом и показаны для отдельных контрастов. В последней колонке приведена описательная проверка внутри групп по месяцу, времени суток, недавней волатильности и движению цены в самом окне OI. Она использует подвыборку.' , 'note'),
        p('У NG и NR знак отрицательный в 10 из 10 месяцев, в обеих половинах периода и при ограничении хвостов цели. При фиксированных порогах 2025 года и 10-дневных блоках контрасты равны −2,22 и −2,24 б.п. При равном весе торговых дней NG сохранил −1,61 б.п. [−2,49; −0,74], а у NR интервал для −0,67 б.п. включил ноль. Доходности NG и NR на 30 987 общих отметках коррелируют на 0,963.'),
        p('На горизонтах 15, 30 и 60 минут контрасты будущего движения не прошли поправку этого теста. Даже на пяти минутах у NG обе группы имеют нулевую медиану доходности. Экономический эффект после спреда и комиссий пока не проверен.', 'note'),
        p('Наблюдаемую картину могут порождать реакция OI на прежнюю цену, общая причина и кратковременный разворот цены после движения. Для отдельной оценки причинного влияния нужен правдоподобно внешний источник изменения OI и проверяемые предпосылки. Для оценки ценности признака достаточно честной проверки прогноза на будущем периоде.'),
        PageBreak(),
        p('Когда OI связан с размером движения', 'h2'),
        p('Разбили OI и рыночный контекст на три группы по порогам, известным до месяца. В ячейках средний модуль доходности следующих 15 минут. Контраст взаимодействия показывает, насколько разница между высоким и низким OI меняется при переходе из нижней группы контекста в верхнюю.'),
        chart('oi_interactions.png', 100), small_space(),
        grid(['Проверенная связка', 'Контраст, б.п.', 'p Холма', 'Минимум строк в углу'], tests, [98, 25, 23, 28]), small_space(),
        p('На NR для изменения OI и прошлого движения контраст отрицательный в 9 из 10 месяцев. Для Brent эффект с объёмом отрицательный во всех пяти месяцах с достаточным числом наблюдений в крайних ячейках. В остальных пяти месяцах покрытие хуже. Аналог NR на NG дал −11,46 б.п., но p после поправки составило 0,0625.', 'body'),
        p('<b>Проверка по обычному объёму этого времени.</b> На общих строках BR замена сырого объёма отклонением от медианы в тот же 15-минутный интервал за предыдущие сессии дала контраст −3,42 б.п. (Holm p = 0,044 в дополнительном семействе из 24 тестов). Сопоставимые группы доступны во всех десяти месяцах, в восьми эффект отрицателен. Это дополнительная проверка на том же архиве.', 'note'),
        p('Прошлые объём и реализованная волатильность сами связаны с размером будущего движения на всех трёх рынках. В будущем тесте они нужны в базовой группе признаков, чтобы измерить добавку OI. Величина движения и его направление требуют разных целевых переменных.', 'note'),
        PageBreak(),
        p('Какие преобразования оставить', 'h2'),
        grid(['Рынок', 'Разброс 2025, б.п.', 'Разброс 2026, б.п.', 'Эксцесс 2026', 'Пропуск RV, %', 'Пропуск лок. OI, %'],
             dist_rows, [19, 34, 34, 27, 29, 31]), small_space(),
        p('Разброс — стандартное отклонение 15-минутной доходности. Эксцесс нормального распределения равен нулю. Пропуски считаются на всём сохранённом ряду. 2025 год представлен доступным фрагментом.', 'note'),
        chart('oi_distributions.png', 82), small_space(),
        p('<b>Исходные счётчики и отношение.</b> У верхних 5% отношения физлиц на NG медиана числителя 13 187 против 7 965 в остальной выборке, а медиана знаменателя 1 342 против 2 627. Хвост отражает обе стороны отношения; необычные наблюдения остаются в данных.'),
        p('<b>Ранги и локальное состояние.</b> Лог уменьшил асимметрию уровня отношения NG в 2026 году примерно с 1,07 до −0,39. Для ранговых тестов строго монотонное преобразование сохраняет порядок. Хвосты изменений и доходностей остались тяжёлыми. Локальная нормировка учтёт смену масштаба, но на NR требует явно работать с пропусками.'),
        p('<b>Для следующей версии датасета.</b> Сохранить сырой уровень, исходные счётчики, изменения за 5/15/30 минут, локальное отклонение и его исторический ранг. Окна объёма и волатильности считать по закрытым минутам. В Parquet есть метки горизонтов и отдельная таблица ролей столбцов, чтобы признаки можно было подать отдельно от будущих цен.', 'body'),
        p('Код, все таблицы включая отрицательные результаты, помесячные проверки, обзор внешних подходов и подготовленные признаки находятся в воспроизводимом архиве.', 'note'),
    ]
    doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=18*mm, rightMargin=18*mm,
                            topMargin=22*mm, bottomMargin=20*mm,
                            title='Открытый интерес перед движением цены')
    doc.build(flow, onFirstPage=frame, onLaterPages=frame)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    build(parser.parse_args().output)
