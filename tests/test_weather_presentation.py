import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

from climate_app.forecast.domain import Location
from climate_app.forecast.analysis import daily_summary
from climate_app.ui.design import daily_cards, daily_weather_kind, hero_html, hourly_strip, weather_kind


class PresentationTests(unittest.TestCase):
    def test_upcoming_hours_are_a_time_window_when_a_model_has_gaps(self):
        now = pd.Timestamp.now(tz="UTC")
        frame = pd.DataFrame({"valid_time": [now + pd.Timedelta(hours=h) for h in (1, 13, 25, 37)],
                              "temperature": 12, "cloud_cover": 0, "precipitation": 0, "precip_probability": 0})
        with patch("climate_app.ui.design.st.markdown") as render:
            hourly_strip(frame, "Europe/Madrid")
        self.assertEqual(render.call_args.args[0].count('class="hour-cell"'), 2)

    def test_selected_day_keeps_all_25_hours_and_identifies_repeated_local_hours(self):
        times = pd.date_range("2026-10-25", "2026-10-26", tz="Europe/Madrid", freq="h", inclusive="left").tz_convert("UTC")
        frame = pd.DataFrame({"valid_time": times, "temperature": 12, "cloud_cover": 0, "precipitation": 0, "precip_probability": 0})
        with patch("climate_app.ui.design.st.markdown") as render:
            hourly_strip(frame, "Europe/Madrid", title="Domingo · 25/10", selected=True)
        html = render.call_args.args[0]
        self.assertEqual(html.count('class="hour-cell"'), 25)
        self.assertIn("02:00 CEST", html)
        self.assertIn("02:00 CET", html)

    def test_missing_conditions_do_not_invent_sun_or_rain(self):
        self.assertEqual(weather_kind({"cloud_cover": None, "precipitation": None})[0], "unknown")
        self.assertEqual(weather_kind({"cloud_cover": 0, "precipitation": 0, "precip_probability": 80})[0], "sun")

    def test_freezing_rain_is_not_presented_as_a_snow_forecast(self):
        self.assertEqual(weather_kind({"temperature": -1, "precipitation": .5})[0], "rain")

    def test_hourly_rain_requires_support_from_available_probability(self):
        sample = {"cloud_cover": 40, "precipitation": .4}
        self.assertEqual(weather_kind(dict(sample, precip_probability=10))[0], "partly")
        self.assertEqual(weather_kind(dict(sample, precip_probability=60))[0], "rain")
        self.assertEqual(weather_kind(sample)[0], "rain")

    def test_hourly_cloud_cover_distinguishes_clear_mixed_and_cloudy_skies(self):
        for cloud, expected in [(10, "sun"), (20, "partly"), (75, "partly"), (85, "cloud")]:
            with self.subTest(cloud=cloud):
                self.assertEqual(weather_kind({"cloud_cover": cloud, "precipitation": 0})[0], expected)
        night = pd.Timestamp("2026-11-16T23:00:00Z")
        self.assertEqual(weather_kind({"valid_time": night, "cloud_cover": 75})[0], "partly_night")

    def test_daily_icon_uses_local_daytime_instead_of_midpoint_or_cloudy_night(self):
        times = pd.date_range("2026-11-16", periods=24, freq="h", tz="Europe/Madrid")
        frame = pd.DataFrame({"valid_time": times.tz_convert("UTC"), "cloud_cover": 100,
                              "precipitation": 0, "precip_probability": 0})
        # Eight clear daytime hours and five overcast ones, including noon.
        frame.loc[[7, 8, 9, 10, 16, 17, 18, 19], "cloud_cover"] = 10
        self.assertEqual(daily_weather_kind(frame, "Europe/Madrid")[0], "partly")
        frame.loc[7:19, "cloud_cover"] = 10
        self.assertEqual(daily_weather_kind(frame, "Europe/Madrid")[0], "sun")
        frame.loc[7:19, "cloud_cover"] = 95
        self.assertEqual(daily_weather_kind(frame, "Europe/Madrid")[0], "cloud")

    def test_daily_icon_handles_remaining_night_and_missing_daytime_cloud_cover(self):
        frame = pd.DataFrame({"valid_time": pd.to_datetime(["2026-11-16T12:00:00Z", "2026-11-16T22:00:00Z"]),
                              "cloud_cover": [None, 75], "precipitation": None, "precip_probability": None})
        self.assertEqual(daily_weather_kind(frame, "Europe/Madrid")[0], "unknown")
        self.assertEqual(daily_weather_kind(frame.iloc[1:], "Europe/Madrid")[0], "partly_night")

    def test_daily_rows_keep_low_probabilities_without_a_rain_icon(self):
        times = pd.date_range("2026-11-28 09:00", "2026-12-01 14:00", freq="h", tz="Europe/Madrid")
        frame = pd.DataFrame({"valid_time": times, "temperature": 16, "humidity": 65,
                              "cloud_cover": 5, "precipitation": .05, "wind_speed": 10, "wind_gust": 15})
        probability = {28: 3, 29: 6, 30: 6, 1: 10}
        frame["precip_probability"] = frame.valid_time.dt.day.map(probability)
        frame.loc[frame.valid_time.dt.hour.eq(12), "precipitation"] = .3
        frame.loc[frame.valid_time.dt.day.ne(28), "cloud_cover"] = 40
        summary = daily_summary(frame, "Europe/Madrid")
        self.assertTrue(summary.precipitation.gt(.1).all())
        with patch("climate_app.ui.design.st.markdown") as render, patch("climate_app.ui.design.st.button"):
            daily_cards(summary, frame, "Europe/Madrid", on_select=lambda _: None)
        rows = [call.args[0] for call in render.call_args_list if 'class="day-row"' in call.args[0]]
        self.assertEqual(len(rows), 4)
        for row, chance, label in zip(rows, (3, 6, 6, 10), ("Cielo despejado", "Sol y nubes", "Sol y nubes", "Sol y nubes")):
            self.assertIn(f'aria-label="{label}"', row)
            self.assertIn(f'>{chance}%</span>', row)

        # A low maximum from other hours should not label rain with unknown odds.
        saturday = frame.head(7).copy()
        saturday.loc[0, "precip_probability"] = float("nan")
        saturday.loc[0, "precipitation"] = .8
        with patch("climate_app.ui.design.st.markdown") as render, patch("climate_app.ui.design.st.button"):
            daily_cards(daily_summary(saturday, "Europe/Madrid"), saturday, "Europe/Madrid", on_select=lambda _: None)
        row = next(call.args[0] for call in render.call_args_list if 'class="day-row"' in call.args[0])
        self.assertIn('aria-label="Cielo despejado · Lluvia en algunas horas"', row)
        self.assertIn(' mm</span>', row)

    def test_daily_rain_only_uses_probability_from_the_same_hour_and_distinguishes_brief_rain(self):
        frame = pd.DataFrame({"valid_time": pd.date_range("2026-11-28 10:00", periods=5, freq="h", tz="Europe/Madrid"),
                              "cloud_cover": 15, "precipitation": [1., 0., 0., 0., 0.],
                              "precip_probability": [5, 85, 0, 0, 0]})
        self.assertEqual(daily_weather_kind(frame, "Europe/Madrid")[0], "partly")
        frame.loc[0, "precip_probability"] = 70
        kind, label = daily_weather_kind(frame, "Europe/Madrid")
        self.assertEqual(kind, "partly_with_rain")
        self.assertIn("Lluvia en algunas horas", label)
        frame.loc[0:2, "precipitation"] = .5
        frame["precip_probability"] = None
        self.assertEqual(daily_weather_kind(frame, "Europe/Madrid")[0], "rain")

    def test_location_html_is_escaped_and_forecast_is_identified(self):
        when = datetime(2026, 10, 20, 12, tzinfo=timezone.utc)
        location = Location("test", '<img src=x onerror="alert(1)">', 40, -3)
        frame = pd.DataFrame([dict(valid_time=pd.Timestamp(when), temperature=20,
                                   temperature_p10=float("nan"), temperature_p90=float("nan"))])
        output = hero_html(location, frame.iloc[0], frame, "Consenso", when)
        self.assertIn("&lt;img", output)
        self.assertNotIn("<img", output)
        self.assertIn("PRÓXIMA HORA", output)
        self.assertNotIn("P10–P90", output)


if __name__ == "__main__":
    unittest.main()
