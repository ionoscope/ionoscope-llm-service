import unittest
from app.schemas import DatasetRequest
from app.role_advice import validate_advice
from app.provider import InvalidProviderResponse
from app.role_advice import generate
import httpx


class GenerationTests(unittest.IsolatedAsyncioTestCase):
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
