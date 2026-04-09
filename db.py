# =============================================================================
# db.py
# PURPOSE: Handles ALL database operations.
#
# DEFAULT → SQLite  (zero setup, built into Python, works immediately)
# OPTIONAL → MySQL  (set USE_MYSQL = True after installing MySQL server)
#
# SQLite stores everything in a single file: attendance.db
# No server, no installation, no configuration needed.
# =============================================================================

import sqlite3
import csv
import os
from datetime import datetime

# ─── Choose your database backend ────────────────────────────────────────────
USE_MYSQL  = False    # True  → MySQL  (needs MySQL server installed)
                      # False → SQLite (works out of the box, default)

# ─── SQLite file (auto-created on first run) ──────────────────────────────────
SQLITE_FILE = "attendance.db"

# ─── MySQL settings (only used when USE_MYSQL = True) ────────────────────────
MYSQL_CONFIG = {
    "host":     "localhost",
    "user":     "root",
    "password": "your_password",   # ← change this if switching to MySQL
    "database": "attendance_db",
}

# ─── Folder to save unknown face snapshots ───────────────────────────────────
UNKNOWN_FACES_DIR = "unknown_faces"
ATTENDANCE_CSV    = "attendance.csv"   # also write CSV so it's always available


# =============================================================================
# INITIALISE SQLite tables (runs once automatically)
# =============================================================================

def _init_sqlite():
    """Create tables if they don't exist yet."""
    conn = sqlite3.connect(SQLITE_FILE)
    cur  = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id      INTEGER PRIMARY KEY AUTOINCREMENT,
            name    TEXT    NOT NULL,
            date    TEXT    NOT NULL,
            time    TEXT    NOT NULL,
            status  TEXT    DEFAULT 'Present'
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS unknown_faces (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            image_path TEXT,
            timestamp  TEXT
        )
    """)
    conn.commit()
    conn.close()

# Auto-initialise when db.py is imported
if not USE_MYSQL:
    _init_sqlite()


# =============================================================================
# PUBLIC API  (called by recognize.py and main.py)
# =============================================================================

def mark_attendance(name: str, marked_today: set) -> bool:
    """
    Record attendance for `name`.
    Returns True if newly marked, False if already marked this session.
    """
    if name in marked_today:
        return False

    now    = datetime.now()
    date   = now.strftime("%Y-%m-%d")
    time_s = now.strftime("%H:%M:%S")

    if USE_MYSQL:
        _mysql_insert(name, date, time_s)
    else:
        _sqlite_insert(name, date, time_s)

    # Always keep a CSV copy as well (easy to open in Excel)
    _csv_insert(name, date, time_s)

    marked_today.add(name)
    print(f"[ATTENDANCE] {name}  |  {date}  |  {time_s}")
    return True


def save_unknown_face(frame) -> str:
    """Save a cropped image of an unrecognised face."""
    import cv2
    os.makedirs(UNKNOWN_FACES_DIR, exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    img_path = os.path.join(UNKNOWN_FACES_DIR, f"unknown_{ts}.jpg")
    cv2.imwrite(img_path, frame)

    if not USE_MYSQL:
        conn = sqlite3.connect(SQLITE_FILE)
        conn.execute("INSERT INTO unknown_faces (image_path, timestamp) VALUES (?, ?)",
                     (img_path, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        conn.commit()
        conn.close()
    return img_path


def get_all_attendance():
    """
    Return all attendance records as a list of dicts.
    [ {"name": "Alice", "date": "2026-04-09", "time": "10:30:00", "status": "Present"}, ... ]
    """
    if USE_MYSQL:
        return _mysql_fetch_all()
    return _sqlite_fetch_all()


# =============================================================================
# SQLite helpers
# =============================================================================

def _sqlite_insert(name, date, time_s):
    conn = sqlite3.connect(SQLITE_FILE)
    conn.execute(
        "INSERT INTO attendance (name, date, time, status) VALUES (?, ?, ?, ?)",
        (name, date, time_s, "Present")
    )
    conn.commit()
    conn.close()


def _sqlite_fetch_all():
    conn = sqlite3.connect(SQLITE_FILE)
    conn.row_factory = sqlite3.Row          # lets us access columns by name
    cur  = conn.cursor()
    cur.execute("SELECT name, date, time, status FROM attendance ORDER BY date DESC, time DESC")
    rows = [dict(row) for row in cur.fetchall()]
    conn.close()
    return rows


# =============================================================================
# CSV helper  (always written as a bonus export)
# =============================================================================

def _csv_insert(name, date, time_s):
    file_exists = os.path.exists(ATTENDANCE_CSV)
    with open(ATTENDANCE_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Name", "Date", "Time", "Status"])
        writer.writerow([name, date, time_s, "Present"])


# =============================================================================
# MySQL helpers  (only used when USE_MYSQL = True)
# =============================================================================

def _get_mysql_conn():
    import mysql.connector
    return mysql.connector.connect(**MYSQL_CONFIG)


def _mysql_insert(name, date, time_s):
    conn = _get_mysql_conn()
    cur  = conn.cursor()
    cur.execute(
        "INSERT INTO attendance (name, date, time, status) VALUES (%s, %s, %s, %s)",
        (name, date, time_s, "Present")
    )
    conn.commit()
    cur.close()
    conn.close()


def _mysql_fetch_all():
    conn = _get_mysql_conn()
    cur  = conn.cursor(dictionary=True)
    cur.execute("SELECT name, date, time, status FROM attendance ORDER BY date DESC, time DESC")
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows
