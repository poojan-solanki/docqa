"""Download the 12 real 10-K filings listed in resources/sec_edgar_10k/metadata.json as PDFs.

EDGAR serves 10-K primary documents as HTML, so each one is saved to a temp folder and printed
to PDF with headless Microsoft Edge (<script> tags stripped). Output:
    resources/sec_edgar_10k/pdfs/<company>_<date>_10k.pdf
    resources/sec_edgar_10k/pdfs/sources.json   (url, accession, size, page count)

Run: uv run python scripts/download_sec_pdfs.py [--force]
SEC fair-access rules: a descriptive User-Agent and at most 10 requests/second.
"""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import pypdfium2

ROOT = Path(__file__).resolve().parents[1]
SEC_DIR = ROOT / "resources" / "sec_edgar_10k"
OUT_DIR = SEC_DIR / "pdfs"
USER_AGENT = "docqa-assignment-research research@example.org"  # generic, no personal data
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
# EDGAR pages are laid out for Letter with no print margins. At 100% the last line (the page
# footer) spills onto an extra, almost empty PDF page after every filing page; 90% fits, so one
# PDF page = one filing page.
PRINT_CSS = "<style>body{zoom:0.9}</style>"


def sec_get(url: str) -> bytes:
    """GET a SEC URL with the required User-Agent; sleep keeps us far below 10 req/s."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        body = response.read()
    time.sleep(0.25)
    return body


def find_10k(cik: str, filing_date: str) -> tuple[str, str]:
    """Return (accession, primaryDocument) of the 10-K filed on filing_date."""
    base = "https://data.sec.gov/submissions/"
    data = json.loads(sec_get(f"{base}CIK{int(cik):010d}.json"))
    # "recent" holds the newest ~1000 filings; older ones live in extra paged files.
    pages = [data["filings"]["recent"]]
    pages += [json.loads(sec_get(base + f["name"])) for f in data["filings"].get("files", [])]
    for page in pages:
        for form, date, accession, doc in zip(
            page["form"], page["filingDate"], page["accessionNumber"], page["primaryDocument"]
        ):
            if form == "10-K" and date == filing_date:
                return accession, doc
    raise LookupError(f"no 10-K for CIK {cik} on {filing_date}")


def html_to_pdf(html: bytes, base_url: str, pdf_path: Path) -> None:
    """Print EDGAR HTML to PDF with headless Edge. <base> lets images load from sec.gov."""
    text = html.decode("utf-8", errors="replace")
    # Filings are static documents: drop any <script> instead of trusting it.
    text = re.sub(r"<script\b.*?</script>", "", text, flags=re.S | re.I)
    head = f'<base href="{base_url}">{PRINT_CSS}'
    text, found = re.subn(r"<head[^>]*>", lambda m: m.group(0) + head, text, count=1)
    if not found:  # no <head>: browsers still honour <base>/<style> at the very start
        text = head + text
    with tempfile.TemporaryDirectory() as tmp:
        html_path = Path(tmp) / "filing.html"
        html_path.write_text(text, encoding="utf-8")
        # Edge cannot write to every drive (e.g. mapped P:), so print into temp and move.
        tmp_pdf = Path(tmp) / "filing.pdf"
        subprocess.run(
            [
                str(EDGE),
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--user-data-dir={Path(tmp) / 'profile'}",  # do not touch the user's profile
                f"--print-to-pdf={tmp_pdf}",
                html_path.as_uri(),
            ],
            check=True,
            timeout=300,
            capture_output=True,
        )
        if not tmp_pdf.exists():
            raise RuntimeError(f"Edge did not write a PDF for {base_url}")
        shutil.move(tmp_pdf, pdf_path)


def slug(company: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", company.lower()).strip("_")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download existing PDFs")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = json.loads((SEC_DIR / "metadata.json").read_text(encoding="utf-8"))["records"]
    sources = []
    for rec in records:
        pdf_path = OUT_DIR / f"{slug(rec['company'])}_{rec['filing_date']}_10k.pdf"
        accession, doc = find_10k(rec["cik"], rec["filing_date"])
        folder = f"https://www.sec.gov/Archives/edgar/data/{int(rec['cik'])}/{accession.replace('-', '')}/"
        if args.force or not pdf_path.exists():
            html_to_pdf(sec_get(folder + doc), folder, pdf_path)
        pdf = pypdfium2.PdfDocument(str(pdf_path))
        pages = len(pdf)
        # Near-empty pages (< 80 chars) are normally cover/exhibit separators; many of them would
        # mean the print layout broke pages badly.
        low_text = sum(len(page.get_textpage().get_text_range().strip()) < 80 for page in pdf)
        pdf.close()
        print(f"{pdf_path.name}: {pages} pages, {low_text} low-text")
        sources.append({
            "filename": pdf_path.name,
            "company": rec["company"],
            "cik": rec["cik"],
            "filing_date": rec["filing_date"],
            "accession": accession,
            "url": folder + doc,
            "size_bytes": pdf_path.stat().st_size,
            "pages": pages,
            "low_text_pages": low_text,
            "note": "EDGAR HTML printed to PDF with headless Microsoft Edge at 90% zoom",
        })
    (OUT_DIR / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
