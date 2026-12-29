from src.store import hopsworks_io as hio

for n in ("weather_raw", "weather_features"):
    fg = hio.fs().get_feature_group(n, version=1)
    if fg is None:
        print(n, "does not exist")
    else:
        print(n, "| format =", getattr(fg, "time_travel_format", "?"), "| stream =", getattr(fg, "stream", "?"))
