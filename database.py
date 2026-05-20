from sqlalchemy import create_engine, text
from datetime import datetime
import pandas as pd

engine = create_engine('sqlite:///detections.db')

with engine.connect() as conn:
    conn.execute(text('''
        CREATE TABLE IF NOT EXISTS detections (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp    TEXT,
            objects      TEXT,
            description  TEXT,
            danger_level TEXT,
            advice       TEXT,
            num_objects  INTEGER
        )
    '''))
    conn.commit()


def log_detection(result: dict, num_objects: int):
    with engine.connect() as conn:
        conn.execute(text('''
            INSERT INTO detections
              (timestamp, objects, description, danger_level, advice, num_objects)
            VALUES (:ts, :obj, :desc, :level, :advice, :n)
        '''), {
            'ts'    : datetime.now().isoformat(),
            'obj'   : result['objects'],
            'desc'  : result['description'],
            'level' : result['danger_level'],
            'advice': result['advice'],
            'n'     : num_objects
        })
        conn.commit()


def get_summary() -> str:
    df = pd.read_sql(
        'SELECT danger_level, COUNT(*) as count '
        'FROM detections GROUP BY danger_level',
        engine
    )
    return df.to_string(index=False) if not df.empty else 'No logs yet.'


def get_recent(n: int = 5) -> pd.DataFrame:
    return pd.read_sql(
        f'SELECT timestamp, danger_level, objects '
        f'FROM detections ORDER BY id DESC LIMIT {n}',
        engine
    )