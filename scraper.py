"""
Paper scraper — zero API keys required.

Sources:
  1. arXiv  (export.arxiv.org Atom API — public, no auth)
  2. Semantic Scholar  (api.semanticscholar.org — free tier, no key needed)
  3. Europe PMC  (free biomedical & life sciences open access)
"""

import urllib.parse
import xml.etree.ElementTree as ET
import aiohttp
import asyncio
import fitz          # PyMuPDF
from pathlib import Path

PAPERS_DIR = Path("papers")
PAPERS_DIR.mkdir(exist_ok=True)

HEADERS = {'User-Agent': 'ResearchBrain/1.0 (autonomous-research-tool)'}
TIMEOUT  = aiohttp.ClientTimeout(total=45)


# ------------------------------------------------------------------ #
#  Source: arXiv                                                       #
# ------------------------------------------------------------------ #

async def search_arxiv(query: str, max_results: int = 20) -> list[dict]:
    params = urllib.parse.urlencode({
        'search_query': f'all:{query}',
        'start': 0,
        'max_results': max_results,
        'sortBy': 'submittedDate',
        'sortOrder': 'descending',
    })
    url = f"http://export.arxiv.org/api/query?{params}"
    papers = []
    try:
        async with aiohttp.ClientSession(headers=HEADERS, timeout=TIMEOUT) as s:
            async with s.get(url) as r:
                content = await r.text()

        ns = {
            'atom':   'http://www.w3.org/2005/Atom',
            'arxiv':  'http://arxiv.org/schemas/atom',
        }
        root = ET.fromstring(content)
        for entry in root.findall('atom:entry', ns):
            raw_id  = entry.find('atom:id', ns).text
            paper_id = raw_id.split('/abs/')[-1].strip()
            title    = entry.find('atom:title', ns).text.strip().replace('\n', ' ')
            abstract = entry.find('atom:summary', ns).text.strip().replace('\n', ' ')
            authors  = [
                a.find('atom:name', ns).text
                for a in entry.findall('atom:author', ns)
                if a.find('atom:name', ns) is not None
            ][:6]

            pdf_url = f"https://arxiv.org/pdf/{paper_id}"
            for link in entry.findall('atom:link', ns):
                if link.get('type') == 'application/pdf':
                    pdf_url = link.get('href')
                    break

            # Published date
            pub_el = entry.find('atom:published', ns)
            year   = pub_el.text[:4] if pub_el is not None else '?'

            papers.append({
                'id':       paper_id,
                'title':    title,
                'abstract': abstract,
                'authors':  authors,
                'year':     year,
                'pdf_url':  pdf_url,
                'source':   'arxiv',
                'url':      f"https://arxiv.org/abs/{paper_id}",
            })
    except Exception as e:
        print(f"[arXiv] error: {e}")
    return papers


# ------------------------------------------------------------------ #
#  Source: Semantic Scholar                                            #
# ------------------------------------------------------------------ #

async def search_semantic_scholar(query: str, max_results: int = 10) -> list[dict]:
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {
        'query':  query,
        'limit':  min(max_results, 100),
        'fields': 'title,abstract,authors,year,openAccessPdf,externalIds,publicationDate',
    }
    papers = []
    try:
        async with aiohttp.ClientSession(headers=HEADERS, timeout=TIMEOUT) as s:
            async with s.get(url, params=params) as r:
                if r.status == 200:
                    data = await r.json()
                    for p in data.get('data', []):
                        pid     = p.get('paperId', '')
                        pdf_url = None
                        if p.get('openAccessPdf'):
                            pdf_url = p['openAccessPdf'].get('url')

                        papers.append({
                            'id':       f"s2_{pid}",
                            'title':    p.get('title') or '',
                            'abstract': p.get('abstract') or '',
                            'authors':  [a['name'] for a in p.get('authors', [])[:6]],
                            'year':     str(p.get('year') or '?'),
                            'pdf_url':  pdf_url,
                            'source':   'semantic_scholar',
                            'url':      f"https://semanticscholar.org/paper/{pid}",
                        })
                else:
                    print(f"[S2] status {r.status}")
    except Exception as e:
        print(f"[S2] error: {e}")
    return papers


# ------------------------------------------------------------------ #
#  Source: Europe PMC                                                  #
# ------------------------------------------------------------------ #

async def search_europe_pmc(query: str, max_results: int = 10) -> list[dict]:
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = {
        'query':      query,
        'format':     'json',
        'pageSize':   max_results,
        'resultType': 'core',
    }
    papers = []
    try:
        async with aiohttp.ClientSession(headers=HEADERS, timeout=TIMEOUT) as s:
            async with s.get(url, params=params) as r:
                if r.status == 200:
                    data = await r.json()
                    for p in data.get('resultList', {}).get('result', []):
                        # Only open-access with full text
                        if p.get('isOpenAccess') != 'Y':
                            continue
                        pid = p.get('pmcid') or p.get('pmid') or p.get('id', '')
                        pdf_url = None
                        if p.get('pmcid'):
                            pdf_url = f"https://europepmc.org/articles/{p['pmcid']}/pdf/render"

                        papers.append({
                            'id':       f"pmc_{pid}",
                            'title':    p.get('title') or '',
                            'abstract': p.get('abstractText') or '',
                            'authors':  [],
                            'year':     str(p.get('pubYear') or '?'),
                            'pdf_url':  pdf_url,
                            'source':   'europe_pmc',
                            'url':      f"https://europepmc.org/article/{p.get('source','MED')}/{p.get('id','')}",
                        })
    except Exception as e:
        print(f"[EuropePMC] error: {e}")
    return papers


# ------------------------------------------------------------------ #
#  PDF download                                                        #
# ------------------------------------------------------------------ #

async def download_pdf(paper: dict) -> str | None:
    if not paper.get('pdf_url'):
        return None
    safe_id  = str(paper['id']).replace('/', '_').replace(':', '_')
    pdf_path = PAPERS_DIR / f"{safe_id}.pdf"

    if pdf_path.exists() and pdf_path.stat().st_size > 2000:
        return str(pdf_path)

    try:
        async with aiohttp.ClientSession(headers=HEADERS, timeout=TIMEOUT) as s:
            async with s.get(paper['pdf_url'], allow_redirects=True) as r:
                if r.status == 200:
                    content = await r.read()
                    if len(content) > 2000 and content[:4] == b'%PDF':
                        with open(pdf_path, 'wb') as f:
                            f.write(content)
                        return str(pdf_path)
    except Exception as e:
        print(f"[PDF] {paper['id']}: {e}")
    return None


# ------------------------------------------------------------------ #
#  Text extraction                                                     #
# ------------------------------------------------------------------ #

def extract_text_from_pdf(pdf_path: str, max_pages: int = 30) -> str:
    """Extract text from PDF using PyMuPDF. Caps at max_pages for speed."""
    try:
        doc   = fitz.open(pdf_path)
        parts = []
        for i, page in enumerate(doc):
            if i >= max_pages:
                break
            parts.append(page.get_text())
        doc.close()
        text = ' '.join(parts)
        # Clean: remove excessive whitespace
        import re
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    except Exception as e:
        print(f"[PDF extract] {e}")
        return ""

def extract_text_from_abstract(paper: dict) -> str:
    title    = paper.get('title', '')
    abstract = paper.get('abstract', '')
    authors  = ', '.join(paper.get('authors', []))
    return f"{title}. {abstract}. Authors: {authors}."
