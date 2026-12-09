"""ดึง PM2.5 รายชั่วโมงของกรุงเทพฯ จาก Open-Meteo (ค่าประมาณจากแบบจำลอง CAMS) แล้วเฉลี่ยเป็นรายวัน"""
import pandas as pd
import requests

URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

def fetch(start, end, lat=13.7563, lon=100.5018):
    r = requests.get(URL, params={"latitude": lat, "longitude": lon, "hourly": "pm2_5",
                                  "start_date": str(start), "end_date": str(end),
                                  "timezone": "Asia/Bangkok"}, timeout=60)
    r.raise_for_status()
    h = r.json()["hourly"]
    s = pd.Series(h["pm2_5"], index=pd.to_datetime(h["time"]), dtype=float)
    day = s.resample("D")
    daily = day.mean().where(day.count() >= 18)  # วันที่ข้อมูลไม่ครบพอถือว่าขาดหาย
    valid = daily.dropna().index
    return daily.loc[valid.min():valid.max()].rename("pm25").rename_axis("date")
