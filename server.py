import os
import json
from datetime import datetime, date
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from db_neon import NeonAttendanceDB
import psycopg2

app = FastAPI(title="AI Face Attendance Dashboard")

# Initialize Neon DB instance
db = NeonAttendanceDB()

class DateTimeEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (datetime, date)):
            return obj.isoformat()
        return super().default(obj)

@app.get("/api/analytics")
def get_analytics():
    """Fetches high-level analytics, KPI metrics, and chart data."""
    conn = db.get_connection()
    try:
        with conn.cursor() as cur:
            # 1. Total Registered Users
            cur.execute("SELECT COUNT(*) FROM users;")
            total_users = cur.fetchone()[0] or 0

            # 2. Total Logs Today
            cur.execute("SELECT COUNT(*) FROM attendance_logs WHERE DATE(timestamp) = CURRENT_DATE;")
            logs_today = cur.fetchone()[0] or 0

            # 3. Unique Users Checked In Today
            cur.execute("SELECT COUNT(DISTINCT user_id) FROM attendance_logs WHERE DATE(timestamp) = CURRENT_DATE;")
            unique_today = cur.fetchone()[0] or 0

            # 4. Average Confidence Score
            cur.execute("SELECT AVG(confidence_score) FROM attendance_logs;")
            avg_score = cur.fetchone()[0]
            avg_confidence = round(float(avg_score * 100), 2) if avg_score else 0.0

            # 5. Hourly Activity Distribution (0..23)
            cur.execute("""
                SELECT EXTRACT(HOUR FROM timestamp)::INT AS hour, COUNT(*) AS count
                FROM attendance_logs
                GROUP BY hour
                ORDER BY hour;
            """)
            hourly_raw = dict(cur.fetchall())
            hourly_distribution = [hourly_raw.get(h, 0) for h in range(24)]

            # 6. Daily Attendance Trend (Last 14 days)
            cur.execute("""
                SELECT DATE(timestamp)::TEXT AS day, COUNT(*) AS count
                FROM attendance_logs
                GROUP BY day
                ORDER BY day DESC
                LIMIT 14;
            """)
            daily_trend = [{"day": r[0], "count": r[1]} for r in reversed(cur.fetchall())]

            # 7. Top Attendees
            cur.execute("""
                SELECT name, COUNT(*) AS count
                FROM attendance_logs
                GROUP BY name
                ORDER BY count DESC
                LIMIT 5;
            """)
            top_attendees = [{"name": r[0], "count": r[1]} for r in cur.fetchall()]

            # 8. Confidence Distribution
            cur.execute("""
                SELECT 
                    SUM(CASE WHEN confidence_score >= 0.85 THEN 1 ELSE 0 END) AS high_conf,
                    SUM(CASE WHEN confidence_score >= 0.65 AND confidence_score < 0.85 THEN 1 ELSE 0 END) AS med_conf,
                    SUM(CASE WHEN confidence_score < 0.65 THEN 1 ELSE 0 END) AS low_conf
                FROM attendance_logs;
            """)
            conf_res = cur.fetchone()
            confidence_dist = {
                "high": conf_res[0] or 0,
                "medium": conf_res[1] or 0,
                "low": conf_res[2] or 0
            }

        return {
            "total_users": total_users,
            "logs_today": logs_today,
            "unique_today": unique_today,
            "attendance_rate": round((unique_today / total_users * 100), 1) if total_users > 0 else 0,
            "avg_confidence": avg_confidence,
            "hourly_distribution": hourly_distribution,
            "daily_trend": daily_trend,
            "top_attendees": top_attendees,
            "confidence_dist": confidence_dist
        }
    finally:
        conn.close()

@app.get("/api/users")
def get_users():
    """Fetches all registered users with enrollment date, total check-ins, and last active timestamp."""
    conn = db.get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT u.user_id, u.name, u.created_at,
                       COUNT(l.log_id) AS total_logs,
                       MAX(l.timestamp) AS last_seen
                FROM users u
                LEFT JOIN attendance_logs l ON u.user_id = l.user_id
                GROUP BY u.user_id, u.name, u.created_at
                ORDER BY u.created_at DESC;
            """)
            rows = cur.fetchall()
            users = []
            for r in rows:
                users.append({
                    "user_id": r[0],
                    "name": r[1],
                    "created_at": r[2].strftime("%Y-%m-%d %H:%M:%S") if r[2] else "N/A",
                    "total_logs": r[3],
                    "last_seen": r[4].strftime("%Y-%m-%d %H:%M:%S") if r[4] else "Never"
                })
        return users
    finally:
        conn.close()

@app.get("/api/logs")
def get_logs(limit: int = Query(200, ge=1, le=1000), search: str = Query("", max_length=100)):
    """Fetches attendance log history with optional search filtering."""
    conn = db.get_connection()
    try:
        with conn.cursor() as cur:
            if search.strip():
                pattern = f"%{search.strip()}%"
                cur.execute("""
                    SELECT log_id, user_id, name, timestamp, confidence_score
                    FROM attendance_logs
                    WHERE name ILIKE %s OR user_id ILIKE %s
                    ORDER BY timestamp DESC
                    LIMIT %s;
                """, (pattern, pattern, limit))
            else:
                cur.execute("""
                    SELECT log_id, user_id, name, timestamp, confidence_score
                    FROM attendance_logs
                    ORDER BY timestamp DESC
                    LIMIT %s;
                """, (limit,))

            rows = cur.fetchall()
            logs = []
            for r in rows:
                logs.append({
                    "log_id": r[0],
                    "user_id": r[1],
                    "name": r[2],
                    "timestamp": r[3].strftime("%Y-%m-%d %H:%M:%S") if r[3] else "N/A",
                    "confidence_score": round(float(r[4]), 4)
                })
        return logs
    finally:
        conn.close()

# HTML Dashboard Page
@app.get("/", response_class=HTMLResponse)
def index():
    html_file = os.path.join(os.path.dirname(__file__), "static", "index.html")
    if os.path.exists(html_file):
        with open(html_file, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>Attendance Dashboard UI loading...</h1>"

if __name__ == "__main__":
    import uvicorn
    import socket

    def find_available_port(start_port=8000):
        for p in range(start_port, start_port + 20):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(('127.0.0.1', p)) != 0:
                    return p
        return start_port

    os.makedirs("static", exist_ok=True)
    port = find_available_port(8000)
    print(f"Starting Web Dashboard on http://localhost:{port} ...")
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
