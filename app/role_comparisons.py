import math
import re


NUMBER = r'[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?'
MEASUREMENT = rf'(?:\s*[,=:—–-]?\s*{NUMBER}\s*(?:МГц|MHz))?'
PREDICATE_GAP = r'\s+(?:[—–-]\s+)?'
RANGE_COORDINATION = (rf'(?:(?:лежит|находится)\s+(?:внутри|в|в\s+пределах)\s+(?:зарегистрированн\w*\s+)?'
                      rf'диапазон\w*\s+(?:от\s+)?{NUMBER}\s*(?:[–—-]|до)\s*{NUMBER}\s*(?:МГц|MHz)\s+и\s+)?')
LAST = (r'последн\w*\s+(?:значени\w*|измерени\w*|наблюдени\w*|отсч[её]т\w*|замер\w*|прогноз\w*)'
        r'(?:\s+(?:ряда|foF2))?')
PERIOD_MEDIAN = r'медиан\w*(?:\s+(?:измерени\w*|наблюдени\w*|foF2))?\s+(?:за\s+)?(?:период|показанн\w*\s+период)\w*'
MINIMUM = r'минимум\w*(?:\s+(?:периода|ряда|foF2))?'
MAXIMUM = r'максимум\w*(?:\s+(?:периода|ряда|foF2))?'
UNQUALIFIED_END = rf'(?!\s+(?:(?!на\s+{NUMBER})[а-яё]|30-дневн))'
FORECAST = (r'(?:(?:выбранн|ближайш)\w*\s+)?прогноз\w*(?:\s+foF2)?'
            r'(?:\s+на\s+(?:(?:выбранный|ближайший|целевой)\s+интервал|время\s+задачи))?')
PREVIOUS = (r'(?:предыдущ|исходн|предшествующ)\w*\s+'
            r'(?:измерени\w*|наблюдени\w*|замер\w*|измеренн\w*\s+значени\w*)')
MONTH = r'(?:месяц\w*|(?:30|тридцать)\s+(?:дн\w*|суток))'
FALLING = r'(?:опустил|снизил|упал|уменьшил|понизил)'
RISING = r'(?:поднял|вырос|увеличил|повысил)'
REFERENCE = (rf'(?:(?:фонов|опорн|30-дневн)\w*\s+медиан\w*|30-дневн\w*\s+фон\w*'
             rf'|медиан\w*\s+за\s+{MONTH}|фон\w*\s+за\s+{MONTH})')
NON_ASSERTION = re.compile(
    r'\b(?:если|когда|проверьте|неизвестно|неясно|неверно|нельзя\s+(?:сказать|утверждать))'
    r'(?:\s*,?\s+что)?\s*,?\s*$',re.I)
OTHER_FORECAST = re.compile(r'\b(?:последн|предыдущ|архивн|сохран[её]нн)\w*\s*$',re.I)
PERIOD_MONTH = re.compile(
    rf'\b(?:месячн\w*\s+{PERIOD_MEDIAN}|{PERIOD_MEDIAN}\s+за\s+{MONTH}|за\s+{MONTH}\s+{PERIOD_MEDIAN})\b',re.I)
MONTHLY_VALUE = re.compile(
    rf'\b(?:месячн\w*\s+медиан\w*|медиан\w*\s+за\s+{MONTH}|за\s+{MONTH}\s+медиан\w*)'
    rf'\s*(?:составля\w*|состави\w*|[:=—–-])?\s*({NUMBER})\s*(?:МГц|MHz)\b',re.I)


def pair(first, second, start='', end='', coordinated_range=''):
    return re.compile(
        rf'{start}\b(?:{first})\b{MEASUREMENT}{PREDICATE_GAP}{coordinated_range}(?:к\s+тому\s+же\s+)?'
        rf'(?:(?:оказал\w*|находится|было|был|была)\s+)?'
        rf'(?:на\s+{NUMBER}\s*(?:МГц|MHz|%)\s+)?'
        rf'(не\s+)?(выше|ниже|превышает|уступает|равн(?:о|а|ы)|равен|совпадает\s+с'
        rf'|{FALLING}\w*\s+(?:ниже|относительно)|{RISING}\w*\s+(?:выше|относительно))\s+(?:{second})\b{end}',re.I)


PAIR_CHECKS = {
    'period_median': (pair(LAST, PERIOD_MEDIAN, coordinated_range=RANGE_COORDINATION), pair(PERIOD_MEDIAN, LAST)),
    'bare_median': (pair(LAST, r'медиан\w*', end=UNQUALIFIED_END), pair(r'медиан\w*', LAST, start=r'^\s*')),
    'minimum': (pair(LAST, MINIMUM, end=UNQUALIFIED_END), pair(MINIMUM, LAST, start=r'^\s*')),
    'maximum': (pair(LAST, MAXIMUM, end=UNQUALIFIED_END), pair(MAXIMUM, LAST, start=r'^\s*')),
    'previous': (pair(FORECAST, PREVIOUS), pair(PREVIOUS, FORECAST)),
    'forecast_reference': (pair(FORECAST, REFERENCE), pair(REFERENCE, FORECAST)),
    'last_reference': (pair(LAST, REFERENCE), pair(REFERENCE, LAST)),
}
MEASURED_MEDIAN = re.compile(
    rf'\bfoF2\s+({NUMBER})\s*(?:МГц|MHz)\s+(?:к\s+тому\s+же\s+)?(выше|ниже)\s+{PERIOD_MEDIAN}\b',re.I)
RANGE_CLAIM = re.compile(
    rf'\b{LAST}\b{MEASUREMENT}{PREDICATE_GAP}(?:(?:находится|лежит|оказал\w*|выходит|входит)\s+)?'
    rf'(ниже|выше|вне|за\s+пределами|за\s+пределы|внутри|в\s+пределах|в)\s+диапазон\w*'
    rf'(?:\s+(?:foF2|периода|ряда))?\b{UNQUALIFIED_END}',re.I)
DEVIATION_CLAIM = re.compile(
    rf'\bотклонени\w*\s+от\s+(?:{REFERENCE})\b{PREDICATE_GAP}(?:является\s+)?'
    r'(положительн\w*|отрицательн\w*|нулев\w*)\b',re.I)
OPPOSITE = {'выше':'ниже','ниже':'выше','равно':'равно'}
FACT_LABELS = {
    'period_median':'Последнее значение ряда относительно медианы измерений периода',
    'range':'Последнее значение ряда относительно границ диапазона',
    'previous':'Выбранный прогноз относительно исходного измерения',
    'reference':'Значение, для которого дано отклонение, относительно 30-дневного фона',
}


def relation(value, baseline):
    if value is None or baseline is None or not math.isfinite(value):
        return None
    if value > baseline:
        return 'выше'
    if value < baseline:
        return 'ниже'
    return 'равно'


def compute_comparisons(context, outlook):
    last = context.last_value_mhz
    comparisons = {
        'period_median':relation(last, context.observed_period_median_mhz),
        'minimum':relation(last, context.minimum_mhz),
        'maximum':relation(last, context.maximum_mhz),
        'previous':relation(outlook.forecast_minus_observed_mhz, 0) if outlook else None,
        'reference':relation(context.deviation_percent, 0),
    }
    minimum, maximum = comparisons['minimum'], comparisons['maximum']
    if minimum and maximum and context.minimum_mhz <= context.maximum_mhz:
        comparisons['range'] = {
            ('ниже','ниже'):'ниже диапазона',
            ('выше','выше'):'выше диапазона',
            ('равно','ниже'):'на нижней границе',
            ('выше','равно'):'на верхней границе',
            ('равно','равно'):'на обеих границах',
            ('выше','ниже'):'внутри диапазона',
        }[minimum,maximum]
    return comparisons


def comparison_facts(comparisons):
    return {label:comparisons[key] for key,label in FACT_LABELS.items() if comparisons.get(key)}


def stated_direction(word):
    word = word.lower()
    if re.match(FALLING,word):
        return 'ниже'
    if re.match(RISING,word):
        return 'выше'
    return {'выше':'выше','превышает':'выше','ниже':'ниже','уступает':'ниже'}.get(word,'равно')


def contradicts(match, direction):
    stated = stated_direction(match[2])
    return stated == direction if match[1] else stated != direction


def matches_value(text, value):
    return value is not None and float(text.replace(',','.')) in (value,round(value,2),round(value,3))


def asserted_matches(pattern, sentence, other_subject=None):
    for match in pattern.finditer(sentence):
        prefix = sentence[:match.start()]
        if not NON_ASSERTION.search(prefix) and not (other_subject and other_subject.search(prefix)):
            yield match


def comparison_problem(text, context, comparisons):
    if context.observed_period_median_mhz is not None and (
            PERIOD_MONTH.search(text) or any(
                matches_value(match[1], context.observed_period_median_mhz)
                and not matches_value(match[1], context.reference_median_mhz)
                for match in MONTHLY_VALUE.finditer(text))):
        return 'Упоминай месяц только при описании 30-дневного фона. Медиану показанного периода опиши отдельно'
    expected = {key:comparisons[key] for key in ('period_median','minimum','maximum','previous')}
    if context.reference_median_mhz is None:
        expected['bare_median'] = comparisons['period_median']
    if context.kind in ('forecast','weekly'):
        expected['forecast_reference'] = comparisons['reference']
    if context.kind != 'weekly':
        expected['last_reference'] = comparisons['reference']
    problem = 'Исправь сравнение по готовым соотношениям во входных данных или опусти его'
    for sentence in re.split(r'(?<=[!?;])|(?<!\d)\.|\.(?!\d)|\n',text):
        if sentence.endswith('?'):
            continue
        for key, direction in expected.items():
            if direction is None:
                continue
            forward, reverse = PAIR_CHECKS[key]
            other_subject = OTHER_FORECAST if key in ('previous','forecast_reference') else None
            if (any(contradicts(match,direction) for match in asserted_matches(forward,sentence,other_subject))
                    or any(contradicts(match,OPPOSITE[direction]) for match in asserted_matches(reverse,sentence))):
                return problem
        if context.kind == 'observations' and comparisons['period_median']:
            for match in asserted_matches(MEASURED_MEDIAN,sentence):
                if (matches_value(match[1], context.last_value_mhz)
                        and stated_direction(match[2]) != comparisons['period_median']):
                    return problem
        position = comparisons.get('range')
        if position:
            for match in asserted_matches(RANGE_CLAIM,sentence):
                claim = match[1].lower()
                outside = position.startswith(('ниже','выше'))
                if claim in ('ниже','выше'):
                    if not position.startswith(claim):
                        return problem
                elif claim.startswith(('вне','за')) != outside:
                    return problem
        if comparisons['reference']:
            for match in asserted_matches(DEVIATION_CLAIM,sentence):
                sign = {'п':'выше','о':'ниже','н':'равно'}[match[1][0].lower()]
                if sign != comparisons['reference']:
                    return problem
    return None
