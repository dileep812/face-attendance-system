import os
import psycopg2
import numpy as np
from dotenv import load_dotenv
from pgvector.psycopg2 import register_vector

# Automatically load environment variables from .env
load_dotenv()

NEON_DATABASE_URL = os.getenv("NEON_DATABASE_URL")

class NeonAttendanceDB:
    def __init__(self, connection_url=None):
        self.conn_url = connection_url or os.getenv("NEON_DATABASE_URL")
        if not self.conn_url:
            raise ValueError("[NeonDB Error] NEON_DATABASE_URL is not set in environment or .env file.")
        self._init_db()

    def get_connection(self):
        """Establishes connection to Neon PostgreSQL and registers pgvector type handler."""
        conn = psycopg2.connect(self.conn_url)
        register_vector(conn)
        return conn

    def _init_db(self):
        """Initializes tables and vector extensions in Neon PostgreSQL."""
        # Initial connection to enable pgvector extension before registering vector handler
        conn = psycopg2.connect(self.conn_url)
        with conn.cursor() as cur:
            # 1. Enable pgvector extension
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()

        # Now register vector handler
        register_vector(conn)

        with conn.cursor() as cur:
            # 2. Create Users / Employees Table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id VARCHAR(50) PRIMARY KEY,
                    name VARCHAR(100) NOT NULL,
                    embedding vector(512) NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # 3. Create Attendance Log Table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS attendance_logs (
                    log_id SERIAL PRIMARY KEY,
                    user_id VARCHAR(50) REFERENCES users(user_id),
                    name VARCHAR(100) NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    confidence_score FLOAT NOT NULL
                );
            """)

            # 4. Create HNSW Vector Index for ultra-fast Cosine similarity queries
            cur.execute("""
                CREATE INDEX IF NOT EXISTS users_embedding_idx 
                ON users USING hnsw (embedding vector_cosine_ops);
            """)

        conn.commit()
        conn.close()
        print("[NeonDB] Connected to Neon PostgreSQL & Database Tables initialized!")

    def register_user(self, user_id, name, mean_embedding):
        """Saves a user and their 512-D mean face embedding vector to Neon."""
        conn = self.get_connection()
        if isinstance(mean_embedding, np.ndarray):
            vec_list = mean_embedding.tolist()
        else:
            vec_list = list(mean_embedding)

        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO users (user_id, name, embedding)
                VALUES (%s, %s, %s)
                ON CONFLICT (user_id) DO UPDATE 
                SET name = EXCLUDED.name, embedding = EXCLUDED.embedding;
            """, (user_id, name, vec_list))

        conn.commit()
        conn.close()
        print(f"[NeonDB] User '{name}' ({user_id}) registered successfully!")

    def match_face(self, live_embedding, threshold=0.50):
        """
        Uses PostgreSQL pgvector cosine distance to find the nearest matching face.
        Cosine similarity = 1 - Cosine Distance
        """
        conn = self.get_connection()
        if isinstance(live_embedding, np.ndarray):
            vec_list = live_embedding.tolist()
        else:
            vec_list = list(live_embedding)

        with conn.cursor() as cur:
            cur.execute("""
                SELECT user_id, name, (1 - (embedding <=> %s::vector)) AS similarity
                FROM users
                ORDER BY embedding <=> %s::vector
                LIMIT 1;
            """, (vec_list, vec_list))

            result = cur.fetchone()

        conn.close()

        if result:
            matched_id, name, similarity = result
            if similarity >= threshold:
                return matched_id, name, float(similarity)
            return None, "Unknown", float(similarity)

        return None, "Unknown", 0.0

    def log_attendance(self, user_id, name, score, cooldown_seconds=300):
        """
        Logs attendance to Neon only if the user hasn't checked in 
        within the cooldown period (default: 5 minutes).
        """
        conn = self.get_connection()
        with conn.cursor() as cur:
            # Check recent check-in within cooldown period
            cur.execute("""
                SELECT timestamp FROM attendance_logs 
                WHERE user_id = %s 
                AND timestamp > (NOW() - INTERVAL '%s seconds')
                ORDER BY timestamp DESC LIMIT 1;
            """, (user_id, cooldown_seconds))

            recent_log = cur.fetchone()

            if recent_log:
                conn.close()
                return False  # Cooldown active, skip logging

            # Insert new attendance record
            cur.execute("""
                INSERT INTO attendance_logs (user_id, name, confidence_score)
                VALUES (%s, %s, %s);
            """, (user_id, name, float(score)))

        conn.commit()
        conn.close()
        print(f"[NeonDB] Attendance logged for: {name} ({user_id})")
        return True

if __name__ == "__main__":
    db = NeonAttendanceDB()
