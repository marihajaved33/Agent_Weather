# Sample weather reports and automatic ratings

## calm day (source: llm)
Facts: {"city": "Lahore", "valid_for": "2026-12-26T06:00:00+00:00", "aqi": 60, "temperature_c": 22.5, "rain_probability_percent": 5, "precip_mm_per_hour": 0.0, "humidity_percent": 55, "uv_index": 4, "wind_speed_kmh": 12, "wind_direction_deg": 270, "active_alerts": []}

**Mild temperatures and low rain chance in Lahore**

Over the next 24 hours Lahore will experience a steady temperature of 22.5°C with 55% humidity. The sky remains mostly clear with only a 5% chance of rain and a UV index of 4. Air quality is moderate with an AQI of 60.

- Temperature: 22.5°C
- Humidity: 55%
- Wind: 12 km/h from 270°
- UV Index: 4 (moderate)
- Air Quality Index: 60 (moderate)
- Rain probability: 5%, precipitation: 0.0 mm/h

Advice: Stay hydrated and consider light outdoor activities, but keep a light jacket handy for the mild conditions.

Ratings: numbers 1, readable 1, useful 1. Report is clear, matches facts, and advice is appropriate

## severe smog (source: llm)
Facts: {"city": "Lahore", "valid_for": "2026-12-26T06:00:00+00:00", "aqi": 230, "temperature_c": 12, "rain_probability_percent": 2, "precip_mm_per_hour": 0.0, "humidity_percent": 70, "uv_index": 2, "wind_speed_kmh": 5, "wind_direction_deg": 45, "active_alerts": ["severe aqi"]}

**Lahore faces chilly, hazy conditions with low rain chance**

The next 24 hours in Lahore will be cool with a temperature of 12°C and high humidity at 70%. A severe air quality alert persists with an AQI of 230, while rain is unlikely with only a 2% chance.

- Temperature: 12°C
- Rain probability: 2%
- Precipitation: 0.0 mm/h
- Humidity: 70%
- UV index: 2
- Wind: 5 km/h from 45° (NE)

Advice: Limit outdoor activities due to the severe AQI and wear a mask; stay hydrated despite the low UV.

Ratings: numbers 1, readable 1, useful 1. Clear and appropriate

## heatwave (source: llm)
Facts: {"city": "Lahore", "valid_for": "2026-12-26T06:00:00+00:00", "aqi": 130, "temperature_c": 43, "rain_probability_percent": 0, "precip_mm_per_hour": 0.0, "humidity_percent": 25, "uv_index": 10, "wind_speed_kmh": 18, "wind_direction_deg": 200, "active_alerts": ["warning heat", "warning uv"]}

**Scorching heat and high UV index dominate Lahore’s 24‑hour forecast**

Temperatures will soar to 43 °C with humidity dropping to 25 %. The UV index reaches 10 and the air quality index is 130, indicating unhealthy conditions.

- Temperature: 43 °C
- Humidity: 25 %
- Wind: 18 km/h from 200°
- UV Index: 10 (high)
- AQI: 130 (unhealthy)
- Precipitation: 0 mm (0 % chance)

Advice: Stay indoors, stay hydrated, and wear sun protection to mitigate heat and UV exposure.

Ratings: numbers 1, readable 1, useful 1. Clear and relevant

## heavy rain (source: llm)
Facts: {"city": "Lahore", "valid_for": "2026-12-26T06:00:00+00:00", "aqi": 40, "temperature_c": 18, "rain_probability_percent": 90, "precip_mm_per_hour": 9.5, "humidity_percent": 92, "uv_index": 1, "wind_speed_kmh": 30, "wind_direction_deg": 150, "active_alerts": ["warning heavy_rain", "advisory rain_chance"]}

**Heavy Rain Expected in Lahore Tonight**

A strong rain system will dominate Lahore over the next 24 hours with a 90% chance of precipitation. Temperatures will stay mild at 18°C while humidity remains high at 92%.

- Temperature: 18°C
- Humidity: 92%
- Wind: 30 km/h from 150°
- Rain: 90% chance, 9.5 mm/h
- Air Quality Index: 40 (Good)
- UV Index: 1 (Low)

Advice: Carry waterproof gear and avoid unnecessary travel, as heavy rain warnings are in effect.

Ratings: numbers 1, readable 1, useful 1. Clear, news-style report; advice matches heavy rain risk

## strong wind (source: llm)
Facts: {"city": "Lahore", "valid_for": "2026-12-26T06:00:00+00:00", "aqi": 55, "temperature_c": 15, "rain_probability_percent": 30, "precip_mm_per_hour": 0.2, "humidity_percent": 60, "uv_index": 3, "wind_speed_kmh": 65, "wind_direction_deg": 300, "active_alerts": ["warning wind"]}

**Lahore sees mild temperatures with breezy conditions**

The next 24 hours in Lahore will be cool with a temperature of 15°C and moderate humidity at 60%. There is a 30% chance of light rain and a wind gusting at 65 km/h from the northwest, while the UV index remains low at 3.

- Temperature: 15°C
- Humidity: 60%
- Wind: 65 km/h from 300°
- Rain probability: 30%
- AQI: 55
- UV Index: 3

Advice: Stay prepared for breezy conditions and keep an umbrella handy in case of light showers.

Ratings: numbers 1, readable 1, useful 1. Clear and relevant advice.

## freezing (source: llm)
Facts: {"city": "Lahore", "valid_for": "2026-12-26T06:00:00+00:00", "aqi": 80, "temperature_c": -1, "rain_probability_percent": 10, "precip_mm_per_hour": 0.0, "humidity_percent": 65, "uv_index": 1, "wind_speed_kmh": 10, "wind_direction_deg": 0, "active_alerts": ["warning cold"]}

**Cold warning for Lahore as temperature drops to -1°C**

Lahore will experience chilly conditions with temperatures around -1°C and a low UV index of 1. Humidity will stay near 65% and wind will blow from the north at 10 km/h.

- Temperature: -1°C
- Humidity: 65%
- Wind: 10 km/h from 0° (north)
- Precipitation: 0.0 mm/h, 10% chance of rain
- UV Index: 1 (low)
- AQI: 80 (moderate)

Advice: Dress warmly and limit outdoor exposure, especially for those sensitive to cold.

Ratings: numbers 1, readable 1, useful 1. Clear and relevant cold warning.

## humid heat (source: template)
Facts: {"city": "Lahore", "valid_for": "2026-12-26T06:00:00+00:00", "aqi": 110, "temperature_c": 36, "rain_probability_percent": 40, "precip_mm_per_hour": 0.5, "humidity_percent": 92, "uv_index": 7, "wind_speed_kmh": 8, "wind_direction_deg": 120, "active_alerts": ["warning humid_heat", "advisory uv"]}

**Lahore: 36 C and AQI 110 expected tomorrow**

Expect 36 C with 92% humidity. Chance of rain is 40%. Active alerts: warning humid_heat, advisory uv.

- Air quality index 110
- Temperature 36 C
- Rain 0.5 mm per hour, 40% chance
- Humidity 92%
- UV index 7
- Wind 8 km/h from 120 degrees

Advice: Check the active alerts and plan outdoor activity accordingly.

Ratings: numbers 1, readable 1, useful 1. Readable and useful

## very dry (source: llm)
Facts: {"city": "Lahore", "valid_for": "2026-12-26T06:00:00+00:00", "aqi": 95, "temperature_c": 28, "rain_probability_percent": 0, "precip_mm_per_hour": 0.0, "humidity_percent": 15, "uv_index": 8, "wind_speed_kmh": 20, "wind_direction_deg": 250, "active_alerts": ["advisory dry_air", "warning uv"]}

**Lahore Weather Forecast – 26 Dec 2026**

The day will start with a warm 28°C and dry air, with no chance of rain. UV index is high at 8, so wear sunscreen. Wind will blow from the west-southwest at 20 km/h.

- Temperature: 28°C
- Humidity: 15%
- Wind Speed: 20 km/h
- Wind Direction: 250°
- UV Index: 8
- AQI: 95

Advice: Avoid prolonged outdoor exposure during peak UV hours and stay hydrated.

Ratings: numbers 1, readable 1, useful 1. Clear and appropriate

## mixed hazards (source: template)
Facts: {"city": "Lahore", "valid_for": "2026-12-26T06:00:00+00:00", "aqi": 160, "temperature_c": 30, "rain_probability_percent": 60, "precip_mm_per_hour": 2.0, "humidity_percent": 70, "uv_index": 6, "wind_speed_kmh": 42, "wind_direction_deg": 90, "active_alerts": ["warning aqi", "advisory wind", "advisory uv"]}

**Lahore: 30 C and AQI 160 expected tomorrow**

Expect 30 C with 70% humidity. Chance of rain is 60%. Active alerts: warning aqi, advisory wind, advisory uv.

- Air quality index 160
- Temperature 30 C
- Rain 2.0 mm per hour, 60% chance
- Humidity 70%
- UV index 6
- Wind 42 km/h from 90 degrees

Advice: Check the active alerts and plan outdoor activity accordingly.

Ratings: numbers 1, readable 1, useful 1. Readable and advice aligns with hazards

## mild night (source: llm)
Facts: {"city": "Lahore", "valid_for": "2026-12-26T06:00:00+00:00", "aqi": 45, "temperature_c": 16, "rain_probability_percent": 5, "precip_mm_per_hour": 0.0, "humidity_percent": 80, "uv_index": 0, "wind_speed_kmh": 6, "wind_direction_deg": 180, "active_alerts": []}

**Lahore Forecast: Mild, Dry Conditions Ahead**

The temperature will stay around 16 °C with light winds from the south. Rain is unlikely, with only a 5 % chance and 0 mm of precipitation expected. Humidity will be high at 80 % and the air quality index remains moderate at 45.

- Temperature: 16 °C
- Humidity: 80 %
- Wind: 6 km/h from 180°
- Rain probability: 5 %
- Precipitation: 0.0 mm/h
- Air quality index: 45

Advice: Enjoy the mild weather, but stay hydrated due to high humidity. The low UV index means minimal sun exposure risk.

Ratings: numbers 1, readable 1, useful 1. Clear and appropriate
