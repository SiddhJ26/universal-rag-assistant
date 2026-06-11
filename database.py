import sqlite3

conn = sqlite3.connect(
    "rag.db",
    check_same_thread=False
)

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS websites (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    base_url TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")
cursor.execute("""
CREATE TABLE IF NOT EXISTS documents (

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    website_id INTEGER,

    url TEXT,

    content TEXT,

    FOREIGN KEY (website_id)
    REFERENCES websites(id)
)
""")
cursor.execute("""
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    website_id INTEGER,
    url TEXT,
    chunk_text TEXT,
    FOREIGN KEY (website_id)
    REFERENCES websites(id)
)
""")

conn.commit()

print("Database initialized!")