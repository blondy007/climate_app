"""Shared visual language. Weather illustrations are original, local SVGs."""
from __future__ import annotations

from html import escape
from pathlib import Path
import base64

import pandas as pd
import streamlit as st

from climate_app.ui.appearance import PALETTES, palette, sync_appearance

WEEKDAYS = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")
MONTHS = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre")
CLEAR_BELOW, CLOUDY_FROM = 15, 85
RAIN_FROM = 0.1  # mm
RAIN_PROBABILITY_FROM = 50  # %


def text(value):
    return escape(str(value), quote=True)


def value(number, suffix="", digits=0):
    return "—" if pd.isna(number) else f"{number:.{digits}f}{suffix}"


def icon(name, size=22):
    paths = {
        "wind": '<path d="M3 8h12a3 3 0 1 0-3-3M3 12h16a3 3 0 1 1-3 3M3 16h5a3 3 0 1 1-3 3"/>',
        "drop": '<path d="M12 3S5 11 5 15a7 7 0 0 0 14 0c0-4-7-12-7-12Z"/><path d="M8 15a4 4 0 0 0 4 4"/>',
        "rain": '<path d="M6 14a4 4 0 0 1 0-8 6 6 0 0 1 11-1 4.5 4.5 0 0 1 1 9M8 17l-1 3m6-3-1 3m6-3-1 3"/>',
        "chart": '<path d="M4 4v16h16M8 15l4-5 4 2 5-7"/>',
        "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
        "pin": '<path d="M19 10c0 6-7 11-7 11S5 16 5 10a7 7 0 1 1 14 0Z"/><circle cx="12" cy="10" r="2.5"/>',
        "layers": '<path d="m12 3 10 5-10 5L2 8l10-5Zm-9 9 9 5 9-5M3 16l9 5 9-5"/>',
        "arrow": '<path d="M4 12h15m-6-6 6 6-6 6"/>',
        "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
        "settings": '<circle cx="12" cy="12" r="3"/><path d="m9 3-1 3-3 1-2 3 2 2-1 4 3 2 3-1 3 3 3-2v-3l4-2-1-4-3-1-1-4Z"/>',
        "refresh": '<path d="M20 8a8 8 0 0 0-14-2L3 9m0-6v6h6M4 16a8 8 0 0 0 14 2l3-3m0 6v-6h-6"/>',
        "edit": '<path d="m15 4 5 5M4 20l5-1L21 7a2 2 0 0 0-5-5L4 14l-1 7Z"/>',
        "close": '<path d="m6 6 12 12M6 18 18 6"/>',
        "check": '<path d="m5 12 4 4L19 6"/>',
        "restore": '<path d="M4 4v6h6M4 10a8 8 0 1 1 1 8"/>',
    }
    return f'<svg xmlns="http://www.w3.org/2000/svg" class="line-icon" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{paths.get(name, paths["chart"])}</svg>'


def is_daytime(hour):
    return (hour >= 7) & (hour < 20)


def weather_kind(row, timezone="Europe/Madrid"):
    when = row.get("valid_time")
    hour = pd.Timestamp(when).tz_convert(timezone).hour if pd.notna(when) else 12
    if rain_expected(row.get("precipitation"), row.get("precip_probability")):
        return "rain", "Precipitación prevista"
    return sky_condition(row.get("cloud_cover"), is_daytime(hour))


def rain_expected(amount, probability):
    return (pd.notna(amount) and amount >= RAIN_FROM
            and (pd.isna(probability) or probability >= RAIN_PROBABILITY_FROM))


def sky_condition(cloud, daytime):
    if pd.notna(cloud) and cloud >= CLOUDY_FROM:
        return "cloud", "Cielo nuboso"
    if pd.notna(cloud) and cloud >= CLEAR_BELOW:
        return ("partly", "Sol y nubes") if daytime else ("partly_night", "Nubes y claros")
    if pd.isna(cloud):
        return "unknown", "Previsión local"
    return ("sun" if daytime else "night"), "Cielo despejado"


def daily_weather_kind(samples, timezone):
    local_hours = samples.valid_time.dt.tz_convert(timezone).dt.hour
    daytime = is_daytime(local_hours)
    has_daylight_hours = daytime.any()
    relevant = samples[daytime] if has_daylight_hours else samples
    rainy = pd.Series([rain_expected(amount, probability) for amount, probability in
                       zip(samples.precipitation, samples.precip_probability)], index=samples.index, dtype=bool)
    relevant_rain = rainy[daytime] if has_daylight_hours else rainy
    if relevant_rain.mean() >= .5:
        return "rain", "Lluvia en buena parte del día" if has_daylight_hours else "Lluvia en buena parte de la noche"

    cloud = relevant.cloud_cover.dropna()
    # Keep the mixed icon if at least a quarter of the known hours differ from
    # an otherwise clear or cloudy day. A lone noon forecast cannot decide it.
    representative = None
    if not cloud.empty:
        if cloud.lt(CLEAR_BELOW).mean() > .75:
            representative = 0
        elif cloud.ge(CLOUDY_FROM).mean() > .75:
            representative = 100
        else:
            representative = 50
    kind, condition = sky_condition(representative, has_daylight_hours)
    if rainy.any():
        label = "Lluvia en algunas horas" if relevant_rain.any() else "Lluvia fuera de las horas diurnas"
        return f"{kind}_with_rain", label if kind == "unknown" else f"{condition} · {label}"
    return kind, condition


def weather_svg(kind="partly", size=80, *, label=None):
    # No borrowed assets, fonts, external icon requests or image subscriptions.
    brief_rain = kind.endswith("_with_rain")
    kind = kind.removesuffix("_with_rain")
    sun = '<circle cx="49" cy="43" r="20" fill="#FFC95D"/><g stroke="#FFD57A" stroke-width="3" stroke-linecap="round"><path d="M49 13V7M49 79v-6M19 43h-6M85 43h-6M28 22l-4-4M74 68l-4-4M28 64l-4 4M74 18l-4 4"/></g>'
    cloud = '<path d="M26 76a18 18 0 0 1-1-36 27 27 0 0 1 51-2 19 19 0 0 1 0 38Z" fill="#F2F8FC" stroke="#91ACBF" stroke-width="1.5"/><path d="M26 76a18 18 0 0 1-15-8c15 4 31 1 44-8 12-8 22-8 36-7a19 19 0 0 1-15 23Z" fill="#DCEAF2"/>'
    moon = '<path d="M77 73A34 34 0 0 1 44 16a29 29 0 0 0 33 57Z" fill="#E8F2FF" stroke="#91ACBF" stroke-width="1.5" stroke-linejoin="round"/><path d="m79 20 2 6 6 2-6 2-2 6-2-6-6-2 6-2Z" fill="#FFC95D"/>'
    if kind == "sun":
        art = '<g transform="translate(11 12)">' + sun + '</g>'
    elif kind == "night":
        art = moon
    elif kind in ("partly", "partly_night"):
        behind = '<g transform="translate(10 4)">' + sun + '</g>' if kind == "partly" else moon
        art = behind + '<g transform="translate(0 26) scale(.78)">' + cloud + '</g>'
    elif kind == "unknown":
        art = '<circle cx="55" cy="52" r="30" fill="#DCEAF2"/><path d="M37 60h36M37 48h25M37 36h13" stroke="#5B819A" stroke-width="4" stroke-linecap="round"/>'
    else:
        art = cloud
        if kind == "rain":
            art += '<path d="m34 85-4 10m27-10-4 10m27-10-4 10" stroke="#7BCCFF" stroke-width="5" stroke-linecap="round"/>'
        elif kind == "snow":
            art += '<g fill="#9BD9FF"><circle cx="31" cy="91" r="3"/><circle cx="54" cy="88" r="3"/><circle cx="76" cy="94" r="3"/></g>'
    if brief_rain:
        art += '<path d="M80 78c-2 4-7 9-7 13a7 7 0 0 0 14 0c0-4-5-9-7-13Z" fill="#7BCCFF" stroke="#37719A" stroke-width="1.5"/>'
    accessible_name = label or {"sun": "Despejado", "night": "Noche despejada", "partly": "Sol y nubes",
                                "partly_night": "Noche con nubes y claros", "cloud": "Nuboso",
                                "rain": "Precipitación", "snow": "Nieve", "unknown": "Sin dato de nubosidad"}.get(kind, "Tiempo")
    return f'<svg class="weather-icon" width="{size}" height="{size}" viewBox="0 0 110 110" role="img" aria-label="{text(accessible_name)}">{art}</svg>'


def apply_design():
    mode = sync_appearance()
    css = Path(__file__).with_name("weather.css").read_text(encoding="utf-8")
    variables = lambda colors: ";".join(f"--{name}:{color}" for name, color in colors.items())
    css += f':root {{{variables(PALETTES["light"])};color-scheme:light;}}'
    dark = f':root {{{variables(PALETTES["dark"])};--accent:#77d1dc;--soft:#243e4b;--hover:#244451;--nav:#192d38f2;--table-filter:invert(.9) hue-rotate(180deg);color-scheme:dark;}}'
    if mode == "dark":
        css += dark
    elif mode == "auto":
        css += f'@media(prefers-color-scheme:dark) {{{dark}}}'
    for index, name in enumerate(("sun", "chart", "clock", "settings"), start=1):
        encoded = base64.b64encode(icon(name).encode()).decode()
        css += f'.element-container:has(.nav-anchor)+.element-container [data-baseweb="radio"]:nth-child({index})::before {{ mask-image:url("data:image/svg+xml;base64,{encoded}"); }}'
    settings_icon = base64.b64encode(icon("settings").encode()).decode()
    css += f'[data-testid="stHorizontalBlock"]:has(.location-toolbar-anchor) button::before {{mask-image:url("data:image/svg+xml;base64,{settings_icon}");}}'
    refresh_icon = base64.b64encode(icon("refresh").encode()).decode()
    css += f'.element-container:has(.hero-can-refresh)+.element-container button::before {{mask-image:url("data:image/svg+xml;base64,{refresh_icon}");}}'
    for name in ("edit", "close", "check", "restore"):
        encoded = base64.b64encode(icon(name).encode()).decode()
        css += f'.element-container:has(.place-action-{name})+.element-container button::before {{mask-image:url("data:image/svg+xml;base64,{encoded}");}}'
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def plot_chart(fig, **kwargs):
    """Give the historical charts the same typography and palette as forecasts."""
    colors = palette()
    fig.update_layout(template="plotly_dark" if colors == PALETTES["dark"] else "plotly_white",
                      paper_bgcolor=colors["surface"], plot_bgcolor=colors["surface"],
                      font=dict(family="Inter, Segoe UI, sans-serif", color=colors["ink"], size=11),
                      colorway=["#197d8b", "#c99a48", "#647ba8", "#bc7d8d", "#5c9e8a"],
                      legend=dict(orientation="h", y=-.3, yanchor="top", x=0, xanchor="left",
                                  entrywidth=210, font=dict(size=10)),
                      margin=dict(t=60, b=150, l=45, r=20))
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor=colors["grid"], zeroline=False)
    kwargs["config"] = {"displayModeBar": False, "responsive": True}
    kwargs["theme"] = None
    st.plotly_chart(fig, **kwargs)


def brand():
    st.markdown(f'<div class="app-brand"><div class="brand-name">{weather_svg("partly",40)}<span>climate<span class="brand-light">app</span><b class="brand-dot">.</b></span></div><span class="brand-tagline">Tu clima, con perspectiva.</span></div>', unsafe_allow_html=True)


def section(title, subtitle="", symbol="chart", *, anchor=None):
    target = f' id="{text(anchor)}"' if anchor else ""
    st.markdown(f'<div class="section-heading"{target}><span class="section-icon">{icon(symbol)}</span><div><h2>{text(title)}</h2>{f"<p>{text(subtitle)}</p>" if subtitle else ""}</div></div>', unsafe_allow_html=True)


def hero_html(location, upcoming, provider_label, updated, stale=False, refreshable=False):
    location_note = '<small>Ubicación aproximada · Solo durante esta visita</small>' if location.id.startswith("auto:") else ""
    kind, headline, details = "unknown", "Sin previsión en las próximas 24 h", ""
    if not upcoming.empty:
        first = upcoming.iloc[0]
        kind, condition = weather_kind(first, location.timezone)
        local = first.valid_time.tz_convert(location.timezone)
        headline = f"PRÓXIMA HORA · {WEEKDAYS[local.weekday()]} {local:%H:%M}"
        minimum, maximum = upcoming.temperature.min(), upcoming.temperature.max()
        feels = upcoming.get("feels_like", pd.Series(dtype=float))
        interval = ""
        if pd.notna(first.temperature_p10) and pd.notna(first.temperature_p90):
            interval = f'<span class="hero-range">P10–P90 {value(first.temperature_p10,"°",1)} – {value(first.temperature_p90,"°",1)}</span>'
        details = f'''<div class="hero-main"><div class="hero-temperature"><div class="hero-value">{value(first.temperature,"°")}<small>C</small></div><p class="hero-feels">Sensación <strong>{value(first.get("feels_like"),"°")}</strong><small>Estimada a la sombra</small></p></div><div class="hero-condition"><div class="hero-art">{weather_svg(kind,160)}</div><h1>{text(condition)}</h1></div></div>{interval}
<div class="hero-outlook"><p>Próximas 24 h</p><dl class="hero-extremes"><div><dt>Temperatura</dt><dd><span aria-label="Máxima">↑ {value(maximum,"°")}</span><span aria-label="Mínima">↓ {value(minimum,"°")}</span></dd></div><div><dt>Sensación <small>a la sombra</small></dt><dd><span aria-label="Sensación máxima">↑ {value(feels.max(),"°")}</span><span aria-label="Sensación mínima">↓ {value(feels.min(),"°")}</span></dd></div></dl></div>'''
    return f'''<section class="weather-hero sky-{kind}{" hero-can-refresh" if refreshable else ""}" aria-label="Previsión de {text(location.display_name)}">
<div class="hero-top"><div class="hero-location"><span>{icon("pin",16)} {text(location.display_name)}</span>{location_note}</div></div>
<div class="hero-context"><p class="hero-eyebrow">{text(headline)}</p><span class="source-chip">{text(provider_label)}</span></div>
{details}
<div class="hero-bottom"><span class="freshness {"stale" if stale else ""}"><i></i>{"Datos antiguos" if stale else "Actualizado"} {updated:%H:%M} · {updated:%d/%m}</span><span>Hora local · {text(location.timezone)}</span></div></section>'''


def weather_details(first, wind_direction):
    items = [("wind", "Viento", value(first.wind_speed,"",1), "km/h", wind_direction),
             ("drop", "Humedad", value(first.humidity), "%", "Humedad relativa"),
             ("rain", "Lluvia", value(first.precipitation,"",1), "mm", "Acumulación de esa hora"),
             ("layers", "Probabilidad", value(first.precip_probability), "%", "De lluvia en esa hora")]
    html = '<dl class="weather-details" aria-label="Detalles de la próxima hora prevista">'
    for symbol, label, number, unit, note in items:
        html += f'<div class="weather-detail"><dt class="detail-label">{icon(symbol)}{text(label)}</dt><dd class="detail-value">{text(number)} <small>{unit if number != "—" else ""}</small><span class="detail-note">{text(note if number != "—" else "Esta fuente no aporta el dato")}</span></dd></div>'
    st.markdown(html + '</dl>', unsafe_allow_html=True)


def hourly_strip(samples, timezone, title="Próximas horas", selected=False):
    cells = []
    repeated_hours = samples.valid_time.dt.tz_convert(timezone).dt.strftime("%H:%M").duplicated(keep=False) if selected else pd.Series(False, index=samples.index)
    for index, row in samples.iterrows():
        local = row.valid_time.tz_convert(timezone)
        hour = local.strftime("%H:%M %Z" if repeated_hours.loc[index] else "%H:%M")
        kind, _ = weather_kind(row, timezone)
        rain = value(row.precip_probability,"%") if pd.notna(row.precip_probability) else value(row.precipitation," mm",1)
        cells.append(f'<div class="hour-cell"><time>{text(hour)}</time>{weather_svg(kind,44)}<strong>{value(row.temperature,"°")}</strong><span class="hour-feels" title="Sensación térmica estimada a la sombra">Sens. {value(row.get("feels_like"),"°")}</span><span>{text(rain)}</span></div>')
    note = f"{len(samples)} horas disponibles · Desliza" if selected else "Desliza para explorar" if len(samples) else "Sin horas disponibles"
    empty = '<p class="card-footnote">Esta fuente no aporta horas dentro de las próximas 24 horas. Toca un día abajo para explorar las disponibles.</p>' if samples.empty else ""
    st.markdown('<section id="hourly-section" class="hourly-card"><div class="card-heading">' + icon("clock",18) + '<h2>' + text(title) + '</h2><span>' + note + '</span></div><div class="hourly-scroll" tabindex="0" role="region" aria-label="Previsión horaria, desplazamiento horizontal">' + ''.join(cells) + '</div>' + empty + '</section>', unsafe_allow_html=True)


def day_label(day, timezone):
    today = pd.Timestamp.now(tz=timezone).date()
    return "Hoy" if day == today else "Mañana" if (day - today).days == 1 else WEEKDAYS[day.weekday()].capitalize()


def daily_cards(daily, main, timezone, on_select, selected_day=None):
    if daily.empty:
        return
    low, high = daily.minimum.min(), daily.maximum.max()
    span = max(high - low, 1) if pd.notna(low) and pd.notna(high) else 1
    with st.container():
        st.markdown('<div class="daily-anchor card-heading">' + icon("layers",18) + '<h2>Los próximos días</h2><span>Toca un día para ver sus horas</span></div>', unsafe_allow_html=True)
        for _, day in daily.iterrows():
            label = day_label(day.date, timezone)
            samples = main[main.valid_time.dt.tz_convert(timezone).dt.date == day.date]
            kind, condition = daily_weather_kind(samples, timezone)
            start = max(0, min(100, 100 * (day.minimum - low) / span)) if pd.notna(day.minimum) and pd.notna(low) else 0
            width = max(3, min(100 - start, 100 * (day.maximum - day.minimum) / span)) if pd.notna(day.maximum) and pd.notna(day.minimum) else 0
            has_rain_icon = kind == "rain" or kind.endswith("_with_rain")
            # A rain icon alongside a low percentage means the rain came from
            # hours without probability data. Show the accumulation instead.
            show_probability = pd.notna(day.probability) and (not has_rain_icon or day.probability >= RAIN_PROBABILITY_FROM)
            rain = value(day.probability,"%") if show_probability else value(day.precipitation," mm",1)
            rain_label = "Probabilidad horaria máxima de lluvia" if show_probability else "Precipitación acumulada en las horas disponibles"
            rain_indicator = f'<span class="day-rain" title="{rain_label}">{text(rain)}</span>'
            with st.container():
                active = " selected-day" if selected_day == day.date.isoformat() else ""
                st.markdown(f'<div class="day-row{active}"><div><strong>{text(label)}</strong><small>{day.date:%d/%m}</small></div><span title="{text(condition)}">{weather_svg(kind,38,label=condition)}</span>{rain_indicator}<span class="day-low">{value(day.minimum,"°")}<small class="day-feels" title="Sensación mínima estimada">{value(day.feels_minimum,"°")}</small></span><span class="day-range"><span class="temperature-track"><i style="left:{start:.2f}%;width:{width:.2f}%"></i></span><small>Sensación</small></span><span class="day-high"><strong>{value(day.maximum,"°")}</strong><small class="day-feels" title="Sensación máxima estimada">{value(day.feels_maximum,"°")}</small></span></div>', unsafe_allow_html=True)
                st.button(f"Ver horas de {label}, {day.date:%d/%m}", key=f"forecast_day_{day.date.isoformat()}",
                          on_click=on_select, args=(day.date.isoformat(),), use_container_width=True)
        st.markdown('<p class="card-footnote">Temperatura arriba; sensación estimada a la sombra abajo. Mínima / máxima y lluvia de las horas disponibles. Hoy y el último día pueden estar incompletos. — indica que falta algún dato necesario.</p>', unsafe_allow_html=True)


def empty_state(title, description):
    st.markdown(f'<section class="empty-state">{weather_svg("partly",96)}<h2>{text(title)}</h2><p>{text(description)}</p><div class="empty-steps"><span>1. Guardamos previsiones</span><span>2. Recogemos observaciones</span><span>3. Medimos los aciertos</span></div></section>', unsafe_allow_html=True)
