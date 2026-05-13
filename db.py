import sqlite3
import json

DB_PATH = "research_brain.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS papers (
        id TEXT PRIMARY KEY,
        title TEXT,
        abstract TEXT,
        authors TEXT,
        pdf_url TEXT,
        source TEXT,
        url TEXT,
        pdf_path TEXT,
        processed INTEGER DEFAULT 0,
        ingested INTEGER DEFAULT 0,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS search_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        query TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )''')
    conn.commit()
    conn.close()

def save_paper(paper: dict):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''INSERT OR IGNORE INTO papers
                 (id, title, abstract, authors, pdf_url, source, url)
                 VALUES (?, ?, ?, ?, ?, ?, ?)''',
              (paper['id'], paper.get('title', ''), paper.get('abstract', ''),
               json.dumps(paper.get('authors', [])),
               paper.get('pdf_url'), paper.get('source'), paper.get('url')))
    conn.commit()
    conn.close()

def update_paper_pdf(paper_id: str, pdf_path: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('UPDATE papers SET pdf_path=?, processed=1 WHERE id=?', (pdf_path, paper_id))
    conn.commit()
    conn.close()

def mark_ingested(paper_id: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('UPDATE papers SET ingested=1 WHERE id=?', (paper_id,))
    conn.commit()
    conn.close()

def get_all_papers():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute('SELECT * FROM papers ORDER BY timestamp DESC LIMIT 200')
    papers = [dict(row) for row in c.fetchall()]
    conn.close()
    for p in papers:
        if p.get('authors'):
            try:
                p['authors'] = json.loads(p['authors'])
            except:
                p['authors'] = []
    return papers

def get_stats():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT COUNT(*) FROM papers')
    total = c.fetchone()[0]
    c.execute('SELECT COUNT(*) FROM papers WHERE processed=1')
    downloaded = c.fetchone()[0]
    c.execute('SELECT COUNT(*) FROM papers WHERE ingested=1')
    ingested = c.fetchone()[0]
    conn.close()
    return {'total': total, 'downloaded': downloaded, 'ingested': ingested}

def log_search(query: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('INSERT INTO search_history (query) VALUES (?)', (query,))
    conn.commit()
    conn.close()

def get_search_history():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute('SELECT DISTINCT query FROM search_history ORDER BY timestamp DESC LIMIT 20')
    rows = [r['query'] for r in c.fetchall()]
    conn.close()
    return rows
