"""Create a fresh, synthetic forecast database for local browser checks."""
import argparse
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from climate_app.forecast.domain import Forecast, utcnow
from climate_app.forecast.store import Store

parser = argparse.ArgumentParser()
parser.add_argument("database", type=Path, help="New database path; existing files are never overwritten")
path = parser.parse_args().database
if path.exists():
    parser.error("The database already exists; choose a fresh path")
store = Store(path)
store.seed()
now = utcnow()
for location in store.locations():
    points = [dict(valid_time=now + timedelta(hours=i), temperature=18+i % 7,
                   humidity=65, precipitation=0, wind_speed=12, wind_direction=180,
                   cloud_cover=30, precip_probability=5) for i in range(1, 200)]
    store.save_forecast(location.id, Forecast("climateapp", now, points))
