import sqlite3

conn = sqlite3.connect(
    "rag.db",
    check_same_thread=False
)

cursor = conn.cursor()


def create_website(
    name,
    base_url
):

    cursor.execute(
        """
        INSERT INTO websites
        (
            name,
            base_url
        )
        VALUES (?, ?)
        """,
        (
            name,
            base_url
        )
    )

    conn.commit()

    return cursor.lastrowid

def save_chunk(
    website_id,
    url,
    chunk_text
):

    cursor.execute(
        """
        INSERT INTO chunks
        (
            website_id,
            url,
            chunk_text
        )
        VALUES (?, ?, ?)
        """,
        (
            website_id,
            url,
            chunk_text
        )
    )

    conn.commit()