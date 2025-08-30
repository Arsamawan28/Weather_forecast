import re
import requests
import pandas as pd

# Use a non-GUI backend for headless servers (Hugging Face Spaces)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gradio as gr

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# --- Weather code text/emoji (Open-Meteo WMO) ---
WMO = {
    0:  ("Clear sky", "☀️"),
    1:  ("Mainly clear", "🌤️"),
    2:  ("Partly cloudy", "⛅"),
    3:  ("Overcast", "☁️"),
    45: ("Fog", "🌫️"),
    48: ("Rime fog", "🌫️"),
    51: ("Drizzle (light)", "🌦️"),
    53: ("Drizzle (moderate)", "🌦️"),
    55: ("Drizzle (dense)", "🌧️"),
    56: ("Freezing drizzle (light)", "🌧️"),
    57: ("Freezing drizzle (dense)", "🌧️"),
    61: ("Rain (slight)", "🌧️"),
    63: ("Rain (moderate)", "🌧️"),
    65: ("Rain (heavy)", "🌧️"),
    66: ("Freezing rain (light)", "🌧️"),
    67: ("Freezing rain (heavy)", "🌧️"),
    71: ("Snow (slight)", "🌨️"),
    73: ("Snow (moderate)", "🌨️"),
    75: ("Snow (heavy)", "❄️"),
    77: ("Snow grains", "❄️"),
    80: ("Rain showers (slight)", "🌦️"),
    81: ("Rain showers (moderate)", "🌦️"),
    82: ("Rain showers (violent)", "🌧️"),
    85: ("Snow showers (slight)", "🌨️"),
    86: ("Snow showers (heavy)", "❄️"),
    95: ("Thunderstorm", "⛈️"),
    96: ("Thunderstorm (slight hail)", "⛈️"),
    99: ("Thunderstorm (heavy hail)", "⛈️"),
}

# ---------- Utilities ----------
def is_latlon(text: str):
    """Return (lat, lon) if text is 'lat,lon'."""
    m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*$", text or "")
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))

def geocode_place(q: str):
    """Return (lat, lon, display_name) using Open-Meteo geocoding (no key required)."""
    r = requests.get(
        GEOCODE_URL,
        params={"name": q, "count": 1, "language": "en", "format": "json"},
        timeout=15,
    )
    r.raise_for_status()
    data = r.json()
    if not data.get("results"):
        return None
    g = data["results"][0]
    lat, lon = g["latitude"], g["longitude"]
    display = ", ".join(x for x in [g.get("name"), g.get("admin1"), g.get("country")] if x)
    return lat, lon, display

def fetch_forecast(lat: float, lon: float, days: int):
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": ",".join([
            "weathercode",
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "precipitation_probability_max",
            "windspeed_10m_max",
            "sunrise",
            "sunset",
        ]),
        "forecast_days": int(days),
        "timezone": "auto",
    }
    r = requests.get(FORECAST_URL, params=params, timeout=20)
    r.raise_for_status()
    j = r.json()
    if "daily" not in j or "time" not in j["daily"]:
        raise ValueError("Unexpected API response.")
    return j

def to_dataframe(j: dict) -> pd.DataFrame:
    d = j["daily"]
    n = len(d["time"])

    def col(name, default=None):
        v = d.get(name)
        if v is None:
            return [default] * n
        return v

    df = pd.DataFrame({
        "date": pd.to_datetime(d["time"]),
        "weathercode": col("weathercode"),
        "tmax (°C)": col("temperature_2m_max"),
        "tmin (°C)": col("temperature_2m_min"),
        "precip (mm)": col("precipitation_sum"),
        "precip_prob (%)": col("precipitation_probability_max"),
        "wind_max (km/h)": col("windspeed_10m_max"),
        "sunrise": pd.to_datetime(col("sunrise")),
        "sunset": pd.to_datetime(col("sunset")),
    })

    # Human-readable conditions text
    cond = []
    for code in df["weathercode"]:
        text, emoji = WMO.get(int(code) if pd.notna(code) else -1, ("Unknown", "❔"))
        cond.append(f"{emoji} {text}")
    df["conditions"] = cond
    return df

def plot_temps(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4), dpi=140)
    ax.plot(df["date"], df["tmax (°C)"], marker="o", label="Tmax")
    ax.plot(df["date"], df["tmin (°C)"], marker="o", label="Tmin")
    ax.set_xlabel("Date")
    ax.set_ylabel("°C")
    ax.set_title("Daily Temperature Forecast")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    return fig

# ---------- Gradio callback ----------
def run_forecast(place: str, days: int):
    place = (place or "").strip()
    if not place:
        return "Please enter a city name or 'lat,lon'.", None, None

    latlon = is_latlon(place)
    if latlon:
        lat, lon = latlon
        display = f"{lat:.4f}, {lon:.4f}"
    else:
        geo = geocode_place(place)
        if not geo:
            return f"Could not find a location for: **{place}**", None, None
        lat, lon, display = geo

    try:
        data = fetch_forecast(lat, lon, days)
        df = to_dataframe(data)
        fig = plot_temps(df)
    except Exception as e:
        return f"Error fetching forecast: **{e}**", None, None

    head = df.iloc[0]
    prob = head["precip_prob (%)"]
    prob_text = "—" if pd.isna(prob) else f"{int(prob)}%"

    summary = (
        f"### Forecast for **{display}**  \n"
        f"**Day 1:** {head['conditions']} — "
        f"Tmax **{head['tmax (°C)']}°C**, Tmin **{head['tmin (°C)']}°C**, "
        f"Precip **{head['precip (mm)']} mm**, Prob **{prob_text}**."
    )
    show_cols = [
        "date", "conditions", "tmax (°C)", "tmin (°C)",
        "precip (mm)", "precip_prob (%)", "wind_max (km/h)",
        "sunrise", "sunset"
    ]
    return summary, df[show_cols], fig

# ---------- UI ----------
with gr.Blocks(title="Weather Forecast (Open-Meteo)") as demo:
    gr.Markdown("# ☁️ Weather Forecast\nEnter a **city** or **lat,lon**. Uses Open-Meteo (no API key).")
    with gr.Row():
        place = gr.Textbox(label="Location", placeholder="e.g., Islamabad or 33.72,73.06", value="Islamabad")
        days = gr.Slider(1, 16, value=7, step=1, label="Days")
    go = gr.Button("Get Forecast", variant="primary")
    out_md = gr.Markdown()
    out_df = gr.Dataframe(interactive=False)
    out_plot = gr.Plot()

    go.click(fn=run_forecast, inputs=[place, days], outputs=[out_md, out_df, out_plot])

if __name__ == "__main__":
    demo.launch()
