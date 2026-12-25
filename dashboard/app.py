import os
from pathlib import Path

import hopsworks
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
except Exception:
    pass

st.set_page_config(page_title='AgentWeather', page_icon='🌦️', layout='wide')
DIRS = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']


def secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name, default)


@st.cache_resource
def feature_store():
    return hopsworks.login(api_key_value=secret('HOPSWORKS_API_KEY')).get_feature_store()


@st.cache_data(ttl=600)
def load(name):
    try:
        df = feature_store().get_feature_group(name, version=1).read()
    except Exception:
        return pd.DataFrame()
    for c in ('ts', 'timestamp', 'made_at', 'target_time'):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], utc=True, errors='coerce')
    return df


def aqi_label(v):
    for limit, name in [(50, 'Good'), (100, 'Moderate'), (150, 'Unhealthy for sensitive groups'),
                        (200, 'Unhealthy'), (300, 'Very unhealthy')]:
        if v <= limit:
            return name
    return 'Hazardous'


st.title('🌦️ AgentWeather: 24-hour weather and air-quality forecast')
ledger, raw = load('forecast_ledger'), load('weather_raw')
tab_today, tab_report, tab_agents, tab_models = st.tabs(['Today', 'Weather report', 'Agent activity', 'Model insights'])

with tab_today:
    if ledger.empty:
        st.info('No forecasts yet. The hourly pipeline creates them.')
    else:
        made = ledger['made_at'].max()
        v = ledger[ledger['made_at'] == made].set_index('metric')['forecast'].to_dict()
        st.caption('Forecast issued %s UTC, valid 24 hours later' % made.strftime('%Y-%m-%d %H:%M'))
        c = st.columns(4)
        c[0].metric('AQI', '%.0f' % v['aqi'], aqi_label(v['aqi']), delta_color='off')
        c[1].metric('Temperature', '%.1f °C' % v['temperature'])
        c[2].metric('Rain', '%.1f mm/h' % v['precip'], '%.0f%% chance' % (v['rain_prob'] * 100), delta_color='off')
        c[3].metric('Humidity', '%.0f %%' % v['humidity'])
        c = st.columns(3)
        c[0].metric('UV index', '%.1f' % v['uv'])
        c[1].metric('Wind speed', '%.0f km/h' % v['wind_speed'])
        c[2].metric('Wind direction', '%s (%.0f°)' % (DIRS[int((v['wind_dir'] + 22.5) // 45) % 8], v['wind_dir']))
        metric = st.selectbox('History: observed versus forecast', ['temperature', 'aqi', 'humidity', 'wind_speed', 'uv', 'precip'])
        obs = raw.set_index('timestamp')[metric] if not raw.empty else pd.Series(dtype=float)
        fc = ledger[ledger['metric'] == metric].set_index('target_time')['forecast']
        chart = pd.concat({'observed': obs, 'forecast (made 24h earlier)': fc}, axis=1).sort_index()
        st.line_chart(chart[chart.index >= chart.index.max() - pd.Timedelta(days=7)])

with tab_report:
    rep = load('weather_reports')
    if rep.empty:
        st.info('No reports yet.')
    else:
        rep = rep.sort_values('ts', ascending=False)
        r = rep.iloc[0]
        st.header(r['headline'])
        st.write(r['summary'])
        for d in str(r['details']).split(' | '):
            st.markdown('- ' + d)
        st.success(r['advice'])
        st.caption('Written by %s · trigger: %s · %s UTC' % (r['source'], r['trigger_type'], r['ts'].strftime('%Y-%m-%d %H:%M')))
        with st.expander('Earlier reports'):
            st.dataframe(rep[['ts', 'headline', 'source', 'trigger_type']].head(30))

with tab_agents:
    alerts, drift_log = load('alerts'), load('drift_log')
    drift_m, calls = load('drift_metrics'), load('agent_call_log')
    st.subheader('Alerts')
    if alerts.empty:
        st.info('No alerts raised yet.')
    else:
        alerts = alerts.sort_values('ts', ascending=False)
        st.dataframe(alerts[['ts', 'rule', 'severity', 'value', 'threshold', 'target_time', 'source']].head(50))
        a = alerts.iloc[0]
        st.markdown('**Latest alert, three audiences**')
        st.write('General public: ' + str(a['general_public']))
        st.write('Sensitive groups: ' + str(a['sensitive_groups']))
        st.write('Outdoor workers: ' + str(a['outdoor_workers']))
    st.subheader('Drift events')
    if drift_log.empty:
        st.info('No drift events so far.')
    else:
        st.dataframe(drift_log.sort_values('ts', ascending=False))
    if not drift_m.empty:
        for t, title in (('data', 'Data drift score (PSI, threshold 0.25)'), ('model', 'Model drift (error ratio, threshold 1.5)')):
            d = drift_m[drift_m['drift_type'] == t]
            if not d.empty:
                st.markdown('**' + title + '**')
                st.line_chart(d.pivot_table(index='ts', columns='metric', values='score'))
    st.subheader('LLM calls')
    if calls.empty:
        st.info('No LLM calls logged yet.')
    else:
        ok = calls[calls['status'] == 'success']
        c = st.columns(4)
        c[0].metric('Calls', len(calls))
        c[1].metric('Success rate', '%.0f %%' % (100 * len(ok) / len(calls)))
        c[2].metric('Median latency', '%.0f ms' % ok['latency_ms'].median())
        c[3].metric('Template fallbacks', int((calls['status'] == 'fallback').sum()))
        st.markdown('**Failed calls**')
        st.dataframe(calls[calls['status'] != 'success'].sort_values('ts', ascending=False)[['ts', 'agent', 'model_name', 'status', 'error']].head(50))

with tab_models:
    fig = ROOT / 'docs' / 'figures'
    if (ROOT / 'reports' / 'model_scores.csv').exists():
        st.subheader('Model scores (RMSE, MAE, R2)')
        st.dataframe(pd.read_csv(ROOT / 'reports' / 'model_scores.csv'))
    if (fig / 'model_comparison.png').exists():
        st.image(str(fig / 'model_comparison.png'))
    promo = load('promotion_log')
    if not promo.empty:
        st.subheader('Model promotion decisions')
        st.dataframe(promo.sort_values('ts', ascending=False).head(30))
    for folder, title in (('eda', 'Exploratory data analysis'), ('shap', 'SHAP explanations')):
        files = sorted((fig / folder).glob('*.png'))
        if files:
            st.subheader(title)
            choice = st.selectbox('Figure', [f.name for f in files], key=folder)
            st.image(str(fig / folder / choice))