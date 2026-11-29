import copy
import json
import unittest
from pathlib import Path

from pydantic import ValidationError

from app.policy import baseline
from app.schemas import ExplainRequest


EXAMPLE = json.loads((Path(__file__).parents[1] / "examples/forecast.json").read_text())


class ContextTests(unittest.TestCase):
    def test_role_matrix(self):
        # 24 deterministic cases: every role, each data state and missing context.
        for role in ("hf_operator", "geodesist", "drone_pilot", "aviation_emergency"):
            for scenario in ("fresh", "stale", "expired", "missing", "reference", "receiver"):
                with self.subTest(role=role, scenario=scenario):
                    data = copy.deepcopy(EXAMPLE)
                    data["role"] = role
                    if scenario in ("stale", "expired", "missing"):
                        data["forecast"]["freshness"] = scenario
                    if scenario == "reference":
                        data["quality"] = {"reference": {
                            "median_mhz": 8, "station": "TR169", "target_time": data["forecast"]["forecast_time"],
                            "time_matched": True, "sample_count": 25, "source": "test-reference-v1"}}
                    if scenario == "receiver":
                        data["profile"] = {"gnss_mode": "RTK", "solution": "FLOAT", "required_accuracy_m": 0.02}
                    result = baseline(ExplainRequest.model_validate(data))
                    self.assertEqual(result.ionosphere.prediction_mhz, 6.4)
                    self.assertTrue(result.actions)
                    if scenario in ("stale", "expired", "missing"):
                        self.assertEqual(result.actions[0].code, "refresh_data")
                    if scenario == "reference":
                        self.assertEqual(result.ionosphere.deviation_percent, -20)
                        self.assertTrue(any("ICAO" in item for item in result.limitations))
                    if scenario == "receiver" and role in ("geodesist", "drone_pilot"):
                        self.assertEqual(result.actions[0].code, "check_receiver_solution")
                        self.assertNotIn("gnss_mode", result.missing_inputs)
                    if scenario == "fresh" and role == "aviation_emergency":
                        self.assertEqual(result.actions[0].code, "consult_official_advisories")

    def test_forecast_comparison_and_age_are_explicit(self):
        data = copy.deepcopy(EXAMPLE)
        data["quality"] = {
            "previous": {"value_mhz": 7, "observed_at": "2026-11-26T14:45:00Z", "station": "TR169"},
            "observation_time": "2026-11-26T14:45:00Z", "issued_at": "2026-11-26T15:00:00Z",
            "station_distance_km": 150, "evaluation_mae_mhz": 0.8, "evaluation_id": "holdout-v1"}
        result = baseline(ExplainRequest.model_validate(data))
        self.assertEqual(result.ionosphere.forecast_change_mhz, -0.6)
        self.assertEqual(result.ionosphere.change_kind, "forecast_vs_observation")
        self.assertEqual(result.ionosphere.observation_age_at_issue_minutes, 15)
        self.assertIsNone(result.quality.interval)

    def test_rejects_mismatched_reference_and_inverted_interval(self):
        contexts = [
            {"reference": {"median_mhz": 8, "station": "OTHER", "target_time": EXAMPLE["forecast"]["forecast_time"],
                           "time_matched": True, "sample_count": 30, "source": "test"}},
            {"interval": {"lower_mhz": 8, "upper_mhz": 4, "coverage": 0.9, "method": "test"}},
            {"evaluation_mae_mhz": 0.8},
            {"issued_at": "2026-11-26T16:00:00Z"},
        ]
        for context in contexts:
            with self.subTest(context=context), self.assertRaises(ValidationError):
                ExplainRequest.model_validate({**EXAMPLE, "quality": context})

    def test_nvis_does_not_require_second_endpoint_or_choose_channel(self):
        request = ExplainRequest.model_validate({**EXAMPLE, "profile": {
            "communication_mode": "nvis", "allowed_channels_mhz": [3.5, 7]}})
        result = baseline(request)
        self.assertNotIn("tx_coordinates", result.missing_inputs)
        self.assertNotIn("allowed_channels", result.missing_inputs)
        self.assertIn("absorption_assessment", result.missing_inputs)
        self.assertEqual(result.actions[0].code, "verify_nvis_context")


if __name__ == "__main__":
    unittest.main()
