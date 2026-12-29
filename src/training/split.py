def time_split(df, val=0.15, test=0.15, gap=24):
    """Chronological split with a gap so a training target (t+24h) never reaches the next set."""
    n = len(df)
    a, b = int(n * (1 - val - test)), int(n * (1 - test))
    return df.iloc[: a - gap], df.iloc[a : b - gap], df.iloc[b:]
