import unittest
from app.schemas import DatasetRequest, HfOutlook
from app.role_advice import validate_advice
from app.provider import InvalidProviderResponse
from app.role_advice import generate
import httpx


class GenerationTests(unittest.IsolatedAsyncioTestCase):
    async def test_retry_names_missing_field_without_echoing_provider_input(self):
        import json
        calls=[]
        advice=dict(meaning='Наблюдения описывают слой ионосферы.',
            action_id='inspect_receiver_solution',action='Проверьте журнал приёмника.',
            reason='Причина состояния решения не установлена.',
            verification='Сопоставьте поступление поправок и состояние решения.',
            not_accounted_for=['Телеметрия не передана.'])
        async def handler(request):
            payload=json.loads(request.content)
            calls.append(payload)
            answer=advice.copy()
            if len(calls)==1:
                answer.pop('verification')
            else:
                self.assertIn('verification: missing',payload['messages'][0]['content'])
            return httpx.Response(200,json={'choices':[{'finish_reason':'stop',
                'message':{'content':json.dumps(answer,ensure_ascii=False)}}]})
        context=DatasetRequest(station='TR169',role='geodesist',kind='observations',
            data_status='current',sample_count=1,allowed_actions=['inspect_receiver_solution'])
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await generate(client,context,'fake','test',10,'polza','https://test.invalid')
        self.assertEqual(len(calls),2)

    async def test_all_roles_and_dataset_kinds_reach_model_with_correct_time_context(self):
        import json
        for role in ('hf_operator','geodesist','drone_pilot','aviation_emergency'):
            for kind in ('observations','archive','forecast','weekly'):
                with self.subTest(role=role,kind=kind):
                    future=kind in ('forecast','weekly')
                    action='review_forecast_window' if future else 'obtain_fresh_data'
                    context=DatasetRequest(station='TR169',role=role,kind=kind,
                        data_status='current' if future else 'historical',sample_count=2,
                        last_value_mhz=7,allowed_actions=[action],
                        profile={'communication_mode':'nvis','allowed_channels_mhz':[3.5],
                                 'solution':'FLOAT','satellites':19},
                        forecast_outlook={'selection':'session','predicted_mhz':5.4,
                            'observed_interval_mhz':5.1,'forecast_minus_observed_mhz':0.3,
                            'minutes_before_target_end':1440} if future else None,
                        space_weather={'timing_relation':'current_monitoring_only_not_historical_reconstruction_or_weekly_prediction',
                            'metrics':{'kp':{'status':'current','value':2,'age_minutes':15,'minutes_before_target_end':1455},
                                       'roti':{'status':'no_coverage','value':99}}})
                    async def handler(request):
                        payload=json.loads(request.content)
                        self.assertEqual(payload['reasoning'],{'enabled':False})
                        facts=json.loads(payload['messages'][1]['content'])
                        self.assertEqual(facts['role'],role)
                        self.assertEqual(facts['kind'],kind)
                        if role=='hf_operator':
                            self.assertNotIn('solution',facts['profile'])
                            self.assertNotIn('satellites',facts['profile'])
                        else:
                            self.assertNotIn('communication_mode',facts['profile'])
                            self.assertNotIn('allowed_channels_mhz',facts['profile'])
                        self.assertEqual(facts['dataset_value_kind'],
                            'observed_fof2' if kind=='observations' else
                            'saved_prediction' if kind=='archive' else 'predicted_fof2')
                        self.assertEqual(facts['space_weather']['metrics']['kp']['value'],2)
                        self.assertEqual(facts['space_weather']['metrics']['kp']['age_minutes'],15)
                        self.assertEqual(facts['space_weather']['metrics']['kp']['minutes_before_target_end'],1455)
                        self.assertNotIn('value',facts['space_weather']['metrics']['roti'])
                        self.assertIn('не реконструкция архива',payload['messages'][0]['content'])
                        system=payload['messages'][0]['content']
                        self.assertIn('Kp',system)
                        self.assertIn('Для ROTI отсутствие покрытия',system)
                        for name in ('coverage_percent','space_weather','current','stale','no_coverage',
                                     'quality_flag','coordinate_basis','not_assessed','applicability',
                                     'assumed_profile_fields',
                                     'forecast_outlook','predicted_mhz','minutes_before_target_end',
                                     'next_interval','no_matching_interval','past_session',
                                     'forecast_minus_observed_mhz','reference_median_mhz','deviation_percent'):
                            self.assertNotIn(name,system)
                        self.assertNotIn('GloTEC',system)
                        self.assertNotIn('D-RAP',system)
                        self.assertNotIn('P.533',system)
                        if role in ('geodesist','drone_pilot'):
                            self.assertIn('GNSS',system)
                            self.assertNotIn('NVIS',system)
                        else:
                            self.assertIn('NVIS',system)
                            self.assertNotIn('GNSS',system)
                        self.assertEqual('ICAO' in system,role=='aviation_emergency')
                        if future and role in ('hf_operator','aviation_emergency'):
                            self.assertIn('для сценария ближней связи',system)
                        else:
                            self.assertNotIn('для сценария ближней связи',system)
                        if future:
                            self.assertEqual(facts['forecast_outlook']['minutes_before_target_end'],1440)
                            self.assertEqual(facts['forecast_outlook']['predicted_mhz'],5.4)
                            self.assertIn('в минутах до конца интервала',system)
                            if role in ('geodesist','drone_pilot'):
                                self.assertIn('FIX/FLOAT',system)
                        else:
                            self.assertNotIn('forecast_outlook',system)
                        advice=dict(meaning='Прогноз описывает слой ионосферы.' if future else 'Набор описывает прошлый период.',
                            action_id=action,action='Сверьте новые данные перед работой.',
                            reason='Применимость зависит от времени задачи.',
                            verification='Сопоставьте измерения с журналом оборудования.',
                            not_accounted_for=['Телеметрия оборудования не передана.'])
                        return httpx.Response(200,json={'choices':[{'finish_reason':'stop',
                            'message':{'content':json.dumps(advice,ensure_ascii=False)}}]})
                    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                        result=await generate(client,context,'fake','test',10,'polza','https://test.invalid')
                    self.assertEqual(result.action_id,action)

    async def test_optional_sections_follow_path_weather_and_advisory_inputs(self):
        import json
        context=DatasetRequest(station='TR169',role='hf_operator',kind='forecast',
            data_status='current',sample_count=1,allowed_actions=['provide_channel_list'])
        prompts=[]

        async def handler(request):
            prompts.append(json.loads(request.content)['messages'][0]['content'])
            advice=dict(meaning='Прогноз описывает слой ионосферы.',
                action_id='provide_channel_list',action='Уточните список каналов.',
                reason='Условия сеанса требуют уточнения.',verification='Сверьтесь с планом связи.',
                not_accounted_for=['Параметры трассы не переданы.'])
            return httpx.Response(200,json={'choices':[{'finish_reason':'stop',
                'message':{'content':json.dumps(advice,ensure_ascii=False)}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            context.path_calculation={'status':'unavailable'}
            await generate(client,context,'fake','test',10,'polza','https://test.invalid')
            context.path_calculation={'status':'available','channels':[]}
            context.space_weather={'advisories':[{'status':'test'}],
                                   'metrics':{'drap':{'status':'current','value':3}}}
            await generate(client,context,'fake','test',10,'polza','https://test.invalid')

        for label in ('P.533','D-RAP','ICAO','Мониторинг космической погоды'):
            self.assertNotIn(label,prompts[0])
            self.assertIn(label,prompts[1])
        for prompt in prompts:
            self.assertNotIn('forecast_outlook',prompt)

    async def test_stale_monitoring_prompt_requires_a_qualitative_freshness_label(self):
        import json
        context=DatasetRequest(station='TR169',role='geodesist',kind='observations',
            data_status='current',sample_count=1,allowed_actions=['inspect_receiver_solution'],
            space_weather={'metrics':{'tec':{'status':'stale','value':12,'age_minutes':75}}})

        async def handler(request):
            system=json.loads(request.content)['messages'][0]['content']
            self.assertIn('назови его устаревшим',system)
            self.assertNotIn('age_minutes',system)
            self.assertNotIn('отметь его давность',system)
            advice=dict(meaning='Последнее значение TEC — 12, оно устарело.',
                action_id='inspect_receiver_solution',action='Проверьте журнал приёмника.',
                reason='Причина состояния решения не установлена.',
                verification='Сопоставьте поступление поправок и состояние решения.',
                not_accounted_for=['Телеметрия не передана.'])
            return httpx.Response(200,json={'choices':[{'finish_reason':'stop',
                'message':{'content':json.dumps(advice,ensure_ascii=False)}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await generate(client,context,'fake','test',10,'polza','https://test.invalid')

    async def test_future_context_reaches_model_with_explicit_observation_lag(self):
        import json
        context=DatasetRequest(station='TR169',role='hf_operator',kind='weekly',
            data_status='current',sample_count=2,last_value_mhz=7,
            reference_median_mhz=4,reference_samples=25,deviation_percent=35,
            allowed_actions=['review_forecast_window'],hf_outlook={
                'selection':'session','predicted_mhz':5.4,'observed_interval_mhz':5.1,
                'forecast_minus_observed_mhz':0.3,'minutes_before_target_end':1440})
        async def handler(request):
            payload=json.loads(request.content)
            system=payload['messages'][0]['content']
            facts=json.loads(payload['messages'][1]['content'])
            self.assertIn('Для прогноза начинай с рассчитанного результата',system)
            self.assertNotIn('last_value_mhz',facts)
            self.assertEqual(facts['period_last_prediction_mhz'],7)
            self.assertEqual(facts['hf_outlook']['predicted_mhz'],5.4)
            self.assertEqual(facts['hf_outlook']['minutes_before_target_end'],1440)
            self.assertEqual(facts['reference_median_mhz'],4)
            advice=dict(meaning='Прогноз выше фона для времени сеанса.',
                action_id='review_forecast_window',action='Сверьте прогноз ближе к сеансу.',
                reason='Исходное наблюдение предшествует прогнозному интервалу.',
                verification='Проверьте новые измерения перед сеансом.',
                not_accounted_for=['Будущее поглощение неизвестно.'])
            return httpx.Response(200,json={'choices':[{'finish_reason':'stop',
                'message':{'content':json.dumps(advice,ensure_ascii=False)}}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result=await generate(client,context,'fake-key','test',10,'polza','https://test.invalid')
        self.assertEqual(result.action_id,'review_forecast_window')

    async def test_relations_are_sent_as_russian_facts_and_use_the_supplied_signs(self):
        import json
        context=DatasetRequest(station='GM037',role='geodesist',kind='weekly',
            data_status='current',sample_count=671,last_value_mhz=5.9,minimum_mhz=2.8,maximum_mhz=7.9,
            observed_period_median_mhz=3.783,reference_median_mhz=7,deviation_percent=0,
            allowed_actions=['review_forecast_window'],forecast_outlook={
                'selection':'next_interval','predicted_mhz':6.2,'observed_interval_mhz':5.9,
                'forecast_minus_observed_mhz':-0.3})

        async def handler(request):
            facts=json.loads(json.loads(request.content)['messages'][1]['content'])
            self.assertEqual(facts['comparisons'],{
                'Последнее значение ряда относительно медианы измерений периода':'выше',
                'Последнее значение ряда относительно границ диапазона':'внутри диапазона',
                'Выбранный прогноз относительно исходного измерения':'ниже',
                'Значение, для которого дано отклонение, относительно 30-дневного фона':'равно',
            })
            advice=dict(meaning='Показан ближайший доступный прогноз.',action_id='review_forecast_window',
                action='Сверьте прогноз ближе к сеансу.',reason='Время задачи не задано.',
                verification='Проверьте новые измерения.',not_accounted_for=['Будущие измерения неизвестны.'])
            return httpx.Response(200,json={'choices':[{'finish_reason':'stop',
                'message':{'content':json.dumps(advice,ensure_ascii=False)}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await generate(client,context,'fake','test',10,'polza','https://test.invalid')

    async def test_internal_identifier_retries_with_plain_russian_instruction(self):
        import json
        calls=[]
        context=DatasetRequest(station='GM037',role='geodesist',kind='forecast',
            data_status='current',sample_count=1,allowed_actions=['review_forecast_window'])

        async def handler(request):
            calls.append(json.loads(request.content)['messages'][0]['content'])
            advice=dict(meaning='Показан ближайший доступный прогноз.',action_id='review_forecast_window',
                action='Сверьте прогноз ближе к сеансу.',reason='Время задачи не задано.',
                verification='Проверьте новые измерения.',not_accounted_for=[
                    'ROTI no_coverage: возмущение по ячейке не подтверждено.' if len(calls)==1
                    else 'Для ROTI нет покрытия по ячейке.'])
            return httpx.Response(200,json={'choices':[{'finish_reason':'stop',
                'message':{'content':json.dumps(advice,ensure_ascii=False)}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await generate(client,context,'fake','test',10,'polza','https://test.invalid')
        self.assertEqual(len(calls),2)
        self.assertIn('Используй обычные русские слова',calls[1])
        self.assertNotIn('no_coverage',calls[1])

    async def test_invalid_provider_output_is_retried_once_then_rejected(self):
        calls=[]
        async def handler(request):
            calls.append(request)
            import json
            reasoning=json.loads(request.content)['reasoning']
            self.assertFalse('effort' in reasoning and 'max_tokens' in reasoning)
            return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'content':'{}'}}]})
        context=DatasetRequest(station='TR169',role='geodesist',kind='observations',
            data_status='current',sample_count=1,allowed_actions=['inspect_receiver_solution'])
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with self.assertRaises(InvalidProviderResponse):
                await generate(client,context,'fake-key','test',10,'polza','https://test.invalid')
        self.assertEqual(len(calls),2)

    async def test_rejection_warnings_label_retry_and_fallback_without_echoing_profile(self):
        import json
        context=DatasetRequest(station='TR169',role='geodesist',kind='observations',
            data_status='current',sample_count=1,allowed_actions=['inspect_receiver_solution'],
            profile={'route':'Приватный маршрут 876543'})
        responses=[
            {'Приватный маршрут 876543':'значение'},
            dict(meaning='Данные относятся к точке 876543.',
                 action_id='inspect_receiver_solution',action='Проверьте журнал приёмника.',
                 reason='Причина состояния решения не установлена.',
                 verification='Сопоставьте данные.',not_accounted_for=['Телеметрия не передана.']),
        ]

        async def handler(request):
            return httpx.Response(200,json={'choices':[{'finish_reason':'stop',
                'message':{'content':json.dumps(responses.pop(0),ensure_ascii=False)}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with self.assertLogs('app.role_advice',level='WARNING') as logs:
                with self.assertRaises(InvalidProviderResponse):
                    await generate(client,context,'fake','test',10,'polza','https://test.invalid')
        self.assertIn('role=geodesist kind=observations outcome=retry',logs.output[0])
        self.assertIn('role=geodesist kind=observations outcome=fallback',logs.output[1])
        self.assertIn('meaning: missing',logs.output[0])
        self.assertIn('Number was not supplied',logs.output[1])
        self.assertNotIn('876543',' '.join(logs.output))


class RoleAdviceTests(unittest.TestCase):
    def setUp(self):
        self.context=DatasetRequest(station='TR169',role='geodesist',kind='observations',
            data_status='current',sample_count=1,allowed_actions=['inspect_receiver_solution'])
        self.advice=dict(meaning='По foF2 причина FLOAT не установлена.',action_id='inspect_receiver_solution',
            action='Проверьте поступление поправок и статус решения.',
            reason='При FLOAT нельзя подтвердить требуемую точность по одной ионосферной величине.',
            verification='Сопоставьте журнал поправок с телеметрией приёмника.',
            not_accounted_for=['Нет региональных TEC и ROTI.'])

    def test_structured_russian_advice_is_accepted(self):
        self.assertEqual(validate_advice(self.advice,self.context).action_id,'inspect_receiver_solution')

    def test_internal_fields_and_status_codes_are_rejected_in_all_prose_fields(self):
        for field, value in (
            ('meaning','Для ближайшего доступного интервала прогноза predicted_mhz=6.2, '
             'а исходное наблюдение 5.9 МГц предшествует интервалу за 30 минут до его конца; '
             'переданная разность forecast_minus_observed_mhz=0.3.'),
            ('action','Проверьте forecast_outlook перед сеансом.'),
            ('reason','Время задачи не предоставлено, а прогноз относится к next_interval, '
             'поэтому нужно убедиться, что интервал подходит к моменту проверки связи.'),
            ('verification','Сверьте minutes_before_target_end с журналом.'),
            ('not_accounted_for',['ROTI no_coverage: возмущение по ячейке не подтверждено.']),
            ('reason','Применимость бюллетеня — not_assessed.'),
            ('meaning','Данные имеют статус historical.'),
            ('meaning','Kp current, значение индекса передано.'),
            ('meaning','Значение TEC имеет статус _stale_.'),
            ('verification','Проверьте SOME_NEW_FIELD и статус.'),
        ):
            with self.subTest(value=value), self.assertRaisesRegex(InvalidProviderResponse,'обычные русские слова'):
                validate_advice({**self.advice,field:value},self.context)

    def test_derived_status_words_are_rejected_in_prose(self):
        with self.assertRaises(InvalidProviderResponse):
            validate_advice({**self.advice,'meaning':'Статус availability неизвестен.'},self.context)

    def test_public_technical_terms_and_station_codes_are_allowed_in_prose(self):
        for station in ('GM037','DEMO_A1'):
            self.context.station=station
            self.context.last_value_mhz=5.9
            text=f'Станция {station}: foF2 5.9 МГц. Для RTK/PPP важен статус FIX/FLOAT; Kp, TEC, ROTI, D-RAP и P.533 относятся к разным данным.'
            with self.subTest(station=station):
                validate_advice({**self.advice,'meaning':text},self.context)

    def test_latest_value_comparisons_with_period_median(self):
        self.context.last_value_mhz=5.9
        self.context.observed_period_median_mhz=3.783
        self.context.minimum_mhz=2.8
        self.context.maximum_mhz=7.9
        for sentence in ('Последнее значение 5.9 МГц выше медианы периода 3.783 МГц.',
                         'Медиана периода ниже последнего значения.',
                         'Последнее значение не ниже медианы периода.',
                         'Проверьте, ниже ли последнее значение медианы периода.',
                         'Если последнее значение ниже медианы периода, проверьте измерения.',
                         'Если последнее значение — ниже медианы периода, проверьте измерения.',
                         'Фоновая медиана выше последнего значения.',
                         'Последнее значение ниже медианы другого набора.'):
            with self.subTest(sentence=sentence):
                validate_advice({**self.advice,'meaning':sentence},self.context)
        for sentence in ('Последнее значение ниже медианы измерений периода 3.783 МГц.',
                         'Последнее значение ниже медианы.',
                         'Последнее значение 5,90 МГц лежит внутри зарегистрированного диапазона 2,80–7,90 МГц '
                         'и ниже медианы периода 3,783 МГц не оценивается как рост или падение.',
                         'foF2 5.9 МГц к тому же ниже медианы периода 3.783 МГц, '
                         'что не позволяет судить о пригодности канала по одному foF2.',
                         'Медиана периода выше последнего значения.',
                         'Последнее значение равно медиане периода.',
                         'Последнее значение опустилось ниже медианы периода.',
                         'Последнее значение снизилось ниже медианы периода.',
                         'Последнее значение упало относительно медианы периода.',
                         'Последнее значение не выше медианы периода.',
                         'Последнее значение не превышает медиану периода.'):
            with self.subTest(sentence=sentence), self.assertRaisesRegex(InvalidProviderResponse,'сравнение'):
                validate_advice({**self.advice,'meaning':sentence},self.context)

    def test_period_median_has_no_monthly_label(self):
        self.context.last_value_mhz=5.9
        self.context.observed_period_median_mhz=3.783
        self.context.reference_median_mhz=7.9
        for sentence in ('последнее значение ниже месячной медианы измерений периода 3.783 МГц',
                         'Медиана измерений периода за месяц составила 3.783 МГц.',
                         'Месячная медиана составила 3.783 МГц.',
                         'За месяц медиана составила 3.783 МГц.'):
            with self.subTest(sentence=sentence), self.assertRaisesRegex(InvalidProviderResponse,'30-дневного фона'):
                validate_advice({**self.advice,'meaning':sentence},self.context)
        for sentence in ('Медиана измерений периода 3.783 МГц, фоновая медиана за месяц 7.9 МГц.',
                         'Месячная опорная медиана — 7.9 МГц.',
                         'Медиана периода 3.783 МГц приведена рядом с месячным сценарием P.533.'):
            with self.subTest(sentence=sentence):
                validate_advice({**self.advice,'meaning':sentence},self.context)

    def test_latest_value_position_in_range(self):
        self.context.last_value_mhz=5.9
        self.context.minimum_mhz=2.8
        self.context.maximum_mhz=7.9
        for sentence in ('Последнее значение 5.9 МГц входит в диапазон 2.8–7.9 МГц.',
                         'Последнее значение ниже максимума периода.',
                         'Последнее значение вне диапазона частот передатчика.'):
            with self.subTest(sentence=sentence):
                validate_advice({**self.advice,'meaning':sentence},self.context)
        for sentence in ('Последнее значение вне диапазона.', 'Последнее значение выше максимума периода.',
                         'Последнее значение ниже минимума.', 'Максимум периода ниже последнего значения.',
                         'Последнее значение находится выше диапазона.'):
            with self.subTest(sentence=sentence), self.assertRaisesRegex(InvalidProviderResponse,'сравнение'):
                validate_advice({**self.advice,'meaning':sentence},self.context)
        self.context.last_value_mhz=7.9
        validate_advice({**self.advice,'meaning':'Последнее значение равно максимуму периода.'},self.context)

    def test_outlook_comparison_uses_supplied_difference_and_reference_deviation(self):
        self.context.kind='weekly'
        self.context.forecast_outlook=HfOutlook(selection='next_interval',predicted_mhz=6.2,
            observed_interval_mhz=5.9,forecast_minus_observed_mhz=0.3)
        self.context.last_value_mhz=8.1
        self.context.reference_median_mhz=7.9
        self.context.deviation_percent=-21.52
        for sentence in ('Прогноз foF2 6.2 МГц выше предыдущего измерения на 0.3 МГц.',
                         'Исходное наблюдение ниже прогноза.',
                         'Прогноз ниже предыдущего значения прогноза.',
                         'Прогноз ниже фоновой медианы за 30 суток.',
                         'Прогноз на 21.52 % ниже фоновой медианы за 30 суток.',
                         'Отклонение от 30-дневного фона отрицательное.',
                         'Последний прогноз выше 30-дневного фона.',
                         'Последнее значение ряда выше 30-дневного фона.'):
            with self.subTest(sentence=sentence):
                validate_advice({**self.advice,'meaning':sentence},self.context)
        for sentence in ('Прогноз 6.2 МГц ниже предыдущего измерения 5.9 МГц.',
                         'Прогноз на 0.3 МГц ниже предыдущего измерения.',
                         'Прогноз на выбранный интервал ниже исходного наблюдения.',
                         'Предыдущее наблюдение выше выбранного прогноза.',
                         'Прогноз превышает фоновую медиану за 30 суток.',
                         'Отклонение от 30-дневного фона положительное.'):
            with self.subTest(sentence=sentence), self.assertRaisesRegex(InvalidProviderResponse,'сравнение'):
                validate_advice({**self.advice,'meaning':sentence},self.context)
        self.context.forecast_outlook.forecast_minus_observed_mhz=None
        validate_advice({**self.advice,'meaning':'Прогноз ниже предыдущего измерения.'},self.context)

    def test_unapproved_action_is_rejected(self):
        with self.assertRaises(InvalidProviderResponse):
            validate_advice({**self.advice,'action_id':'approve_flight'},self.context)

    def test_invented_numeric_claim_is_rejected(self):
        with self.assertRaises(InvalidProviderResponse):
            validate_advice({**self.advice,'reason':'Точность составит 2 см.'},self.context)

    def test_channel_list_does_not_authorize_suitability_claim(self):
        self.context.profile.allowed_channels_mhz=[3.5]
        with self.assertRaises(InvalidProviderResponse):
            validate_advice({**self.advice,'meaning':'Канал 3,5 МГц пригоден для связи.'},self.context)

    def test_historical_measurements_are_not_model_calculations(self):
        with self.assertRaises(InvalidProviderResponse):
            validate_advice({**self.advice,'meaning':'Данные получены из модели, а не из прямых измерений.'},self.context)

    def test_empty_advisories_do_not_prove_absence_of_warnings(self):
        for text in ('Действующие предупреждения отсутствуют.','Официальных предупреждений нет.',
                     'Действующих предупреждений нет.','Официальные advisories отсутствуют.'):
            with self.subTest(text=text), self.assertRaises(InvalidProviderResponse):
                validate_advice({**self.advice,'meaning':text},self.context)

    def test_detected_role_and_provenance_hallucinations_are_rejected(self):
        for text in ('Для сценария ближней связи надёжность зависит от всей трассы.',
                     'Недельный прогноз модели IRI описывает ионосферу.'):
            with self.subTest(text=text), self.assertRaises(InvalidProviderResponse):
                validate_advice({**self.advice,'meaning':text},self.context)
        self.context.data_status='historical'
        self.context.allowed_actions=['obtain_fresh_data']
        with self.assertRaises(InvalidProviderResponse):
            validate_advice({**self.advice,'action_id':'obtain_fresh_data',
                'meaning':'Данные архивные — нет свежих наблюдений.'},self.context)

    def test_previous_measurement_is_not_the_forecast_error(self):
        context=DatasetRequest(station='DEMO',role='hf_operator',kind='forecast',data_status='current',
            sample_count=1,allowed_actions=['review_forecast_window'],hf_outlook={
                'selection':'next_interval','predicted_mhz':5.4,'observed_interval_mhz':5.1,
                'forecast_minus_observed_mhz':0.3})
        advice={**self.advice,'action_id':'review_forecast_window','meaning':'Прогноз выше предыдущего измерения на 0,3 МГц.'}
        validate_advice(advice, context)
        with self.assertRaises(InvalidProviderResponse):
            validate_advice({**advice,'meaning':'Модель завысила значение на 0,3 МГц.'}, context)

    def test_spelling_a_threshold_in_words_does_not_bypass_check(self):
        with self.assertRaises(InvalidProviderResponse):
            validate_advice({**self.advice,'reason':'Порог изменения — шесть десятых мегагерца.'},self.context)

    def test_sunspots_are_not_spelled_numbers(self):
        for text in ('Учитывается число солнечных пятен.', 'На Солнце наблюдаются пятна.'):
            with self.subTest(text=text):
                validate_advice({**self.advice,'meaning':text},self.context)
        for text in ('Порог задан пятью отсчётами.', 'Порог составляет пятьдесят процентов.',
                     'Выбран пятый канал.', 'Порог составляет пятьсот отсчётов.',
                     'Порог составляет сто отсчётов.', 'Порог составляет сорок отсчётов.',
                     'Порог составляет девяносто отсчётов.', 'Двести отсчётов использовано.'):
            with self.subTest(text=text), self.assertRaises(InvalidProviderResponse):
                validate_advice({**self.advice,'reason':text},self.context)

    def test_november_is_treated_like_other_months(self):
        for month in ('октябре','ноябре','декабре'):
            with self.subTest(month=month):
                validate_advice({**self.advice,'meaning':f'В профиле указана работа в {month}.'},self.context)
        self.context.sample_count=17
        with self.assertRaises(InvalidProviderResponse):
            validate_advice({**self.advice,'meaning':'Сеанс назначен на 17 ноября.'},self.context)

    def test_minimum_can_restate_a_supplied_profile_requirement(self):
        self.context.role='hf_operator'
        self.context.profile.required_reliability_percent=95
        self.context.coverage_percent=80
        for text in ('Требуемая надёжность — не менее 95 %.', 'Требуется надёжность не менее 95 %.',
                     'Надёжность не менее 95 % задана в профиле.'):
            with self.subTest(text=text):
                validate_advice({**self.advice,'reason':text},self.context)
        for text in ('Требуемая надёжность — не менее 96 %.',
                     'Требуемая надёжность — не менее 80 %.',
                     'Расчёт показал надёжность не менее 95 %.',
                     'Нужно не менее 95 спутников.',
                     'Требуемая надёжность — не менее заданной.'):
            with self.subTest(text=text), self.assertRaises(InvalidProviderResponse):
                validate_advice({**self.advice,'reason':text},self.context)

    def test_stale_monitoring_age_is_qualitative_but_outlook_lag_can_be_numeric(self):
        self.context.sample_count=75
        self.context.space_weather={'metrics':{'tec':{'status':'stale','value':12,'age_minutes':75}}}
        validate_advice({**self.advice,'meaning':'Последнее значение TEC — 12, оно устарело.'},self.context)
        for text in ('Давность значения TEC — 75 минут.', 'TEC получен 75 минут назад.',
                     'TEC получен 75 мин. назад.', 'TEC устарел на 75 минут.',
                     'TEC получен несколько дней назад.', 'TEC получен вчера.'):
            with self.subTest(text=text), self.assertRaises(InvalidProviderResponse):
                validate_advice({**self.advice,'meaning':text},self.context)
        self.context.forecast_outlook=HfOutlook(selection='session',minutes_before_target_end=75)
        validate_advice({**self.advice,'meaning':'Измерение предшествует концу интервала на 75 минут.'},self.context)

    def test_station_code_is_not_a_generated_numeric_claim(self):
        validate_advice({**self.advice,'meaning':'По данным TR169 причина FLOAT не установлена.'},self.context)

    def test_exact_input_value_can_be_repeated_but_not_rounded(self):
        self.context.last_value_mhz=4.82
        validate_advice({**self.advice,'meaning':'Последнее foF2 — 4,82 МГц.'},self.context)
        with self.assertRaises(InvalidProviderResponse):
            validate_advice({**self.advice,'meaning':'Последнее foF2 — 4,8 МГц.'},self.context)

    def test_historical_data_cannot_drive_current_check(self):
        self.context.data_status='historical'
        with self.assertRaises(InvalidProviderResponse):
            validate_advice(self.advice,self.context)
