# Decisions
## Fusion
Open-Meteo is the backbone for weather and air quality. AQI = mean of Open-Meteo US AQI and AQICN when both exist.
AQICN gives only the current reading, so it is collected from the day the hourly job starts.
## Imputation
Interpolate gaps <= 3h; precip 0 if neighbours are 0; otherwise median of same hour and month; flags imp_<col>.