"""
SQLite Database for Fingerprint Blood Group Detection.
Stores scan history with timestamps, predictions, and confidence scores.
"""
import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "blood_groups.db")


def get_connection():
    """Get a connection to the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize the database and create tables if they don't exist, and migrate if necessary."""
    conn = get_connection()
    
    # Create the table if it doesn't exist at all
    conn.execute("""
        CREATE TABLE IF NOT EXISTS scan_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            predicted_group TEXT NOT NULL,
            confidence REAL NOT NULL,
            cnn_prediction TEXT,
            xgb_prediction TEXT,
            model_used TEXT DEFAULT 'ResNet-50 + XGBoost',
            image_source TEXT DEFAULT 'upload',
            patient_name TEXT,
            patient_id TEXT
        )
    """)
    conn.commit()

    # Lightweight migration: Check if patient_id column exists, if not, add it
    try:
        conn.execute("SELECT patient_id FROM scan_history LIMIT 1")
    except sqlite3.OperationalError:
        # If the column doesn't exist, it throws an OperationalError, so we ALTR TABLE
        conn.execute("ALTER TABLE scan_history ADD COLUMN patient_name TEXT")
        conn.execute("ALTER TABLE scan_history ADD COLUMN patient_id TEXT")
        conn.commit()

    conn.close()


def save_scan(predicted_group, confidence, cnn_prediction=None, xgb_prediction=None, image_source="upload", patient_name=None, patient_id=None):
    """Save a scan result to the database."""
    conn = get_connection()
    conn.execute("""
        INSERT INTO scan_history (timestamp, predicted_group, confidence, cnn_prediction, xgb_prediction, image_source, patient_name, patient_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        predicted_group,
        round(confidence, 4),
        cnn_prediction,
        xgb_prediction,
        image_source,
        patient_name,
        patient_id
    ))
    conn.commit()
    conn.close()


def get_all_scans():
    """Retrieve all scan history, newest first."""
    conn = get_connection()
    rows = conn.execute("SELECT * FROM scan_history ORDER BY id DESC").fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_stats():
    """Get aggregate statistics."""
    conn = get_connection()
    total = conn.execute("SELECT COUNT(*) as cnt FROM scan_history").fetchone()["cnt"]
    avg_conf = conn.execute("SELECT AVG(confidence) as avg_c FROM scan_history").fetchone()["avg_c"]
    most_common = conn.execute("""
        SELECT predicted_group, COUNT(*) as c FROM scan_history 
        GROUP BY predicted_group ORDER BY c DESC LIMIT 1
    """).fetchone()
    conn.close()
    return {
        "total_scans": total,
        "avg_confidence": round(avg_conf, 4) if avg_conf else 0,
        "most_common": most_common["predicted_group"] if most_common else "N/A",
    }


def get_group_distribution():
    """Get count of each blood group."""
    conn = get_connection()
    rows = conn.execute("""
        SELECT predicted_group, COUNT(*) as count FROM scan_history 
        GROUP BY predicted_group ORDER BY count DESC
    """).fetchall()
    conn.close()
    return {row["predicted_group"]: row["count"] for row in rows}


# Initialize the database on import
init_db()
