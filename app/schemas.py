from typing import Literal, Annotated

from pydantic import BaseModel, ConfigDict, Field, AwareDatetime, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Forecast(StrictModel):
    forecast_id: str = Field(min_length=1, max_length=100)
    station: str = Field(pattern=r"^[A-Z0-9_-]{1,20}$")
    parameter: Literal["foF2"] = "foF2"
    prediction: float = Field(gt=0, le=100)
    unit: Literal["MHz"] = "MHz"
    forecast_time: AwareDatetime
    freshness: Literal["fresh", "stale", "expired", "missing"]


class Reference(StrictModel):
    median_mhz: float = Field(gt=0, le=100)
    window_days: Literal[30] = 30
    station: str = Field(pattern=r"^[A-Z0-9_-]{1,20}$")
    target_time: AwareDatetime
    # Upstream must compare the same UTC time slot, not all hours pooled.
    time_matched: Literal[True]
    sample_count: int = Field(ge=1, le=30)
    source: str = Field(min_length=1, max_length=150)


class PreviousObservation(StrictModel):
    value_mhz: float = Field(gt=0, le=100)
    observed_at: AwareDatetime
    station: str = Field(pattern=r"^[A-Z0-9_-]{1,20}$")


class PredictionInterval(StrictModel):
    lower_mhz: float = Field(gt=0, le=100)
    upper_mhz: float = Field(gt=0, le=100)
    coverage: float = Field(gt=0, lt=1)
    method: str = Field(min_length=1, max_length=150)

    @model_validator(mode="after")
    def ordered(self):
        if self.lower_mhz > self.upper_mhz:
            raise ValueError("Interval bounds must be ordered")
        return self


class QualityContext(StrictModel):
    observation_time: AwareDatetime | None = None
    issued_at: AwareDatetime | None = None
    station_distance_km: float | None = Field(default=None, ge=0, le=20040)
    reference: Reference | None = None
    previous: PreviousObservation | None = None
    evaluation_mae_mhz: float | None = Field(default=None, ge=0, le=100)
    evaluation_id: str | None = Field(default=None, min_length=1, max_length=150)
    interval: PredictionInterval | None = None


class UserProfile(StrictModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    communication_mode: Literal['nvis','long_distance'] | None = None
    allowed_channels_mhz: list[Annotated[float,Field(ge=1.6,le=30)]] = Field(default_factory=list,max_length=100)
    gnss_mode: Literal['RTK','PPP','static','standalone'] | None = None
    base_length_km: float | None = Field(default=None,ge=0,le=20040)
    receiver_frequencies: int | None = Field(default=None,ge=1,le=5)
    required_accuracy_m: float | None = Field(default=None,gt=0,le=10000)
    solution: Literal['FIX','FLOAT','NO_FIX','unknown'] | None = None
    satellites: int | None = Field(default=None,ge=0,le=200)
    location: str | None = Field(default=None,max_length=160)
    route: str | None = Field(default=None,max_length=200)
    session_time: AwareDatetime | None = None
    latitude: float | None = Field(default=None,ge=-90,le=90)
    longitude: float | None = Field(default=None,ge=-180,le=180)
    rx_latitude: float | None = Field(default=None,ge=-90,le=90)
    rx_longitude: float | None = Field(default=None,ge=-180,le=180)
    power_w: float | None = Field(default=None,ge=1,le=1_000_000)
    tx_antenna: Literal['isotropic'] | None = None
    rx_antenna: Literal['isotropic'] | None = None
    tx_gain_dbi: float | None = Field(default=None,ge=-30,le=60)
    rx_gain_dbi: float | None = Field(default=None,ge=-30,le=60)
    bandwidth_hz: float | None = Field(default=None,ge=1,le=1_000_000)
    required_snr_db: float | None = Field(default=None,ge=-30,le=200)
    smoothed_ssn: int | None = Field(default=None,ge=1,le=311)
    noise_environment: Literal['CITY','RESIDENTIAL','RURAL','QUIETRURAL','QUIET','NOISY'] | None = None
    modulation: Literal['ANALOG','DIGITAL'] | None = None
    required_reliability_percent: int | None = Field(default=None,ge=1,le=99)
    required_sir_db: float | None = Field(default=None,ge=-30,le=200)
    digital_amplitude_ratio_db: float | None = Field(default=None,ge=0,le=50)
    digital_time_window_ms: float | None = Field(default=None,ge=0,le=50)
    digital_frequency_window_hz: float | None = Field(default=None,ge=0,le=1000)
    digital_required_time_spread_ms: float | None = Field(default=None,ge=0,le=1000)
    digital_required_frequency_spread_hz: float | None = Field(default=None,ge=0,le=1000)
    @model_validator(mode='after')
    def coordinate_pairs(self):
        if (self.latitude is None)!=(self.longitude is None) or (self.rx_latitude is None)!=(self.rx_longitude is None):
            raise ValueError('Both coordinates required')
        return self


class ExplainRequest(StrictModel):
    forecast: Forecast
    role: Literal["hf_operator", "geodesist", "drone_pilot", "aviation_emergency"]
    quality: QualityContext = Field(default_factory=QualityContext)
    profile: UserProfile = Field(default_factory=UserProfile)

    @model_validator(mode="after")
    def consistent_context(self):
        f, q = self.forecast, self.quality
        if q.reference and (q.reference.station != f.station or q.reference.target_time != f.forecast_time):
            raise ValueError("Reference must match station and forecast time")
        if q.previous and (q.previous.station != f.station or q.previous.observed_at >= f.forecast_time):
            raise ValueError("Previous observation must precede forecast at the same station")
        if q.observation_time and q.issued_at and q.observation_time > q.issued_at:
            raise ValueError("Observation cannot follow issue time")
        if q.issued_at and q.issued_at > f.forecast_time:
            raise ValueError("Issue time cannot follow forecast time")
        if q.evaluation_mae_mhz is not None and not q.evaluation_id:
            raise ValueError("MAE requires evaluation provenance")
        return self


class Wording(StrictModel):
    meaning: str = Field(min_length=1, max_length=1200)


class HfOutlook(StrictModel):
    selection: Literal['session', 'next_interval', 'no_matching_interval', 'past_session']
    target_start: AwareDatetime | None = None
    target_end: AwareDatetime | None = None
    predicted_mhz: float | None = Field(default=None, gt=0, le=100)
    observed_interval_mhz: float | None = Field(default=None, gt=0, le=100)
    forecast_minus_observed_mhz: float | None = Field(default=None, ge=-100, le=100)
    observed_at: AwareDatetime | None = None
    minutes_before_target_end: float | None = Field(default=None, ge=0)


class DatasetRequest(StrictModel):
    forecast_outlook: HfOutlook | None = None
    hf_outlook: HfOutlook | None = None
    observed_period_median_mhz: float | None = Field(default=None, gt=0, le=100)
    space_weather: dict = Field(default_factory=dict)
    path_calculation: dict = Field(default_factory=dict)
    as_of: AwareDatetime | None = None
    station: str = Field(pattern=r'^[A-Z0-9_-]{1,32}$')
    role: Literal['hf_operator','geodesist','drone_pilot','aviation_emergency']
    kind: Literal['observations','archive','weekly','forecast']
    data_status: Literal['historical','stale','current','unavailable']
    period_start: AwareDatetime | None = None
    period_end: AwareDatetime | None = None
    generated_at: AwareDatetime | None = None
    sample_count: int = Field(ge=0, le=100000)
    minimum_mhz: float | None = Field(default=None, gt=0, le=100)
    maximum_mhz: float | None = Field(default=None, gt=0, le=100)
    last_value_mhz: float | None = Field(default=None, gt=0, le=100)
    coverage_percent: float | None = Field(default=None, ge=0, le=100)
    reference_median_mhz: float | None = Field(default=None, gt=0, le=100)
    reference_samples: int = Field(default=0, ge=0, le=30)
    deviation_percent: float | None = None
    trend_delta_mhz: float | None = None
    trend_kind: Literal['observed_step','forecast_span','unavailable'] = 'unavailable'
    assumed_profile_fields: list[str] = Field(default_factory=list, max_length=40)
    profile: UserProfile = Field(default_factory=UserProfile)
    missing_inputs: list[str] = Field(default_factory=list, max_length=30)
    allowed_actions: list[str] = Field(default_factory=list, max_length=10)


class RoleAdvice(StrictModel):
    meaning: str = Field(min_length=1, max_length=1500)
    action_id: str = Field(min_length=1, max_length=80)
    action: str = Field(min_length=1, max_length=700)
    reason: str = Field(min_length=1, max_length=1000)
    verification: str = Field(min_length=1, max_length=800)
    not_accounted_for: list[str] = Field(min_length=1, max_length=12)


class DatasetExplanation(StrictModel):
    meaning: str
    source: Literal['deepseek','template']
    provider: Literal['polza','deepseek'] | None = None
    model: str | None = None
    fallback_reason: Literal['not_configured','no_data','busy','provider_error','invalid_output'] | None = None
    advice: RoleAdvice | None = None


class Action(StrictModel):
    code: str
    text: str
    reason: str = ""
    verification: str = ""
    rule_id: str = ""


class IonosphereSummary(StrictModel):
    prediction_mhz: float
    reference_median_mhz: float | None = None
    deviation_percent: float | None = None
    reference_sample_count: int | None = None
    forecast_change_mhz: float | None = None
    # A forecast minus one observation is not an observed trend.
    change_kind: Literal["forecast_vs_observation", "unavailable"] = "unavailable"
    observation_age_at_issue_minutes: float | None = None
    station_distance_km: float | None = None


class ExplainResponse(StrictModel):
    forecast_id: str
    source: Literal["deepseek", "template"]
    provider: Literal["polza", "deepseek"] | None = None
    model: str | None = None
    prompt_version: str = "fof2-v2"
    policy_version: str = "context-v1"
    ionosphere: IonosphereSummary
    quality: QualityContext
    meaning: str
    actions: list[Action]
    missing_inputs: list[str]
    limitations: list[str]
