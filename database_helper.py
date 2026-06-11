import sqlite3

conn = sqlite3.connect(
    "rag.db",
    check_same_thread=False
)

cursor = conn.cursor()

def get_website_by_url(
    base_url
):

    cursor.execute(
        """
        SELECT id
        FROM websites
        WHERE base_url = ?
        """,
        (base_url,)
    )

    return cursor.fetchone()
def create_website(
    name,
    base_url
):

    existing = get_website_by_url(
        base_url
    )

    if existing:

        return existing[0]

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

def save_document(
    website_id,
    url,
    content
):

    cursor.execute(
        """
        INSERT INTO documents
        (
            website_id,
            url,
            content
        )
        VALUES (?, ?, ?)
        """,
        (
            website_id,
            url,
            content
        )
    )

    conn.commit()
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

def get_chunks_by_website(
    website_id
):

    cursor.execute(
        """
        SELECT
            url,
            chunk_text
        FROM chunks
        WHERE website_id = ?
        """,
        (website_id,)
    )

    rows = cursor.fetchall()

    chunks = []

    for row in rows:

        chunks.append({

            "url": row[0],

            "chunk": row[1]
        })

    return chunks
def get_all_websites():

    cursor.execute("""
        SELECT
            id,
            name,
            base_url
        FROM websites
        ORDER BY id DESC
    """)

    rows = cursor.fetchall()

    websites = []

    for row in rows:

        websites.append({
            "id": row[0],
            "name": row[1],
            "url": row[2]
        })

    return websites