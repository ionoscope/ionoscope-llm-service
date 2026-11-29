from .schemas import Action, ExplainRequest, ExplainResponse, IonosphereSummary


def summarize(request: ExplainRequest) -> IonosphereSummary:
    f, q = request.forecast, request.quality
    result = IonosphereSummary(prediction_mhz=f.prediction, station_distance_km=q.station_distance_km)
    if q.reference:
        result.reference_median_mhz = q.reference.median_mhz
        result.reference_sample_count = q.reference.sample_count
        result.deviation_percent = round(100 * (f.prediction / q.reference.median_mhz - 1), 2)
    if q.previous:
        result.forecast_change_mhz = round(f.prediction - q.previous.value_mhz, 3)
        result.change_kind = "forecast_vs_observation"
    if q.observation_time and q.issued_at:
        result.observation_age_at_issue_minutes = (q.issued_at - q.observation_time).total_seconds() / 60
    return result


def baseline(request: ExplainRequest) -> ExplainResponse:
    """Actions are selected by code. foF2 alone cannot justify channel selection."""
    if request.role == "hf_operator":
        actions = [Action(code="provide_link_context", text=
            "Укажите координаты обоих пунктов связи, время сеанса и список разрешённых каналов для расчёта трассы.")]
        missing = ["tx_coordinates", "rx_coordinates", "session_time", "allowed_channels",
                   "validated_propagation_assessment"]
        limitations = ["По одному foF2 нельзя выбрать рабочую частоту для конкретной трассы."]
        if request.profile.communication_mode == "nvis":
            actions = [Action(code="verify_nvis_context", text=
                "Проверьте региональную применимость станции, поглощение и возможность пробного сеанса на разрешённых каналах.",
                reason="Для NVIS важна foF2, но она не описывает поглощение и характеристики антенны.",
                verification="Подтвердите условия по актуальным данным и результату пробного сеанса.",
                rule_id="HF-NVIS-CONTEXT-1")]
            missing = ["regional_representativeness", "absorption_assessment", "antenna_context", "validated_nvis_policy"]
            if not request.profile.allowed_channels_mhz:
                missing.append("allowed_channels")
    elif request.role == "aviation_emergency":
        actions = [Action(code="consult_official_advisories", text=
            "Сверьте актуальные официальные уведомления по маршруту и действующие процедуры связи и навигации.",
            reason="Локальный прогноз foF2 не заменяет авиационную консультацию по космической погоде.",
            verification="Проверьте время действия, область и вид воздействия в официальном уведомлении.",
            rule_id="AVIATION-OFFICIAL-1")]
        missing = ["route", "operation_type", "official_space_weather_advisories"]
        limitations = ["Сервис не выдаёт решения о выполнении полёта или смене авиационного канала."]
    else:
        actions = [Action(code="provide_navigation_context", text=
            "Укажите местоположение, требуемую точность и режим GNSS; проверьте показатели качества решения приёмника.")]
        missing = ["location", "required_accuracy", "gnss_mode", "receiver_quality", "tec_or_scintillation_data"]
        limitations = ["По одному foF2 нельзя оценить точность GNSS или безопасность полёта."]
        profile = request.profile
        if profile.gnss_mode is not None:
            missing.remove("gnss_mode")
        if profile.required_accuracy_m is not None:
            missing.remove("required_accuracy")
        if profile.solution in ("FLOAT", "NO_FIX"):
            actions = [Action(code="check_receiver_solution", text=
                "Проверьте качество решения приёмника, доступность поправок и условия приёма перед использованием результата.",
                reason="Телеметрия сообщает FLOAT или отсутствие фиксации; причина по foF2 не установлена.",
                verification="Сопоставьте контрольное измерение с требуемой точностью и процедурами вашей работы.",
                rule_id="GNSS-QUALITY-1")]
        if request.role == "drone_pilot":
            limitations.append("По foF2 не оценивается канал управления БПЛА; решение о полёте здесь не принимается.")
    q = request.quality
    if q.interval is None:
        limitations.append("Интервал неопределённости не предоставлен.")
    if q.evaluation_mae_mhz is not None:
        limitations.append("MAE — метрика проверки модели, а не доверительный или прогнозный интервал.")
    if q.reference is None:
        missing.append("time_matched_30_day_reference")
    else:
        limitations.append("Отклонение прогноза от медианы не является диагнозом шторма или официальной категорией ICAO.")
        if q.reference.sample_count < 30:
            limitations.append("Медиана построена по неполному набору суточных отсчётов.")
    if q.station_distance_km is None:
        missing.append("station_distance_km")
    limitations.append("foF2 относится к станции; пространственная применимость к задаче отдельно не подтверждена.")
    if request.forecast.freshness != "fresh":
        limitations.append("Данные не имеют статуса актуальных; оперативная рекомендация недоступна.")
        actions = [Action(code="refresh_data", text="Получите актуальные наблюдения и обновите прогноз.")]
    return ExplainResponse(
        forecast_id=request.forecast.forecast_id, source="template",
        ionosphere=summarize(request),
        quality=q,
        meaning="foF2 характеризует критическую частоту слоя F2 при вертикальном зондировании.",
        actions=actions, missing_inputs=missing, limitations=limitations,
    )
