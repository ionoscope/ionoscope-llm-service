import unittest
from app.schemas import DatasetRequest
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
                        if future:
                            self.assertEqual(facts['forecast_outlook']['minutes_before_target_end'],1440)
                            self.assertEqual(facts['forecast_outlook']['predicted_mhz'],5.4)
                            self.assertIn('не переноси переданные FIX/FLOAT',payload['messages'][0]['content'])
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
