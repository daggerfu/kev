#!/usr/bin/env python3
"""Build the Kev textbook: Markdown -> HTML -> PDF (WeasyPrint).

Run from the repository root or from book/:

    uv run --no-project --with weasyprint --with markdown-it-py --with pygments \
        --with pyyaml python book/build.py

`--no-project` matters: without it uv resolves the Kev project and downloads
torch plus the CUDA wheels (~50 minutes) just to typeset a PDF.

The first draft only needs the files listed in book.yaml. Add chapters there as
they are written; the TOC, running headers and page numbers are generated.
"""
from __future__ import annotations

import html
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml
from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import TextLexer, get_lexer_by_name
from weasyprint import CSS, HTML

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
CONFIG = ROOT / "book.yaml"

TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "c", "ч": "ch", "ш": "sh", "щ": "sch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}

LANG_BY_SUFFIX = {
    ".py": "python", ".sh": "bash", ".bash": "bash", ".js": "javascript",
    ".mjs": "javascript", ".ts": "typescript", ".tsx": "tsx", ".json": "json",
    ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".sql": "sql",
    ".md": "markdown", ".html": "html", ".css": "css", ".txt": "text",
}


def slugify(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text).lower()
    text = "".join(TRANSLIT.get(ch, ch) for ch in text)
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text or "section"


def include_code(match: re.Match[str]) -> str:
    rel = match.group(1).strip()
    path = (ROOT / rel).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"included file not found: {rel}")
    code = path.read_text(encoding="utf-8").rstrip("\n")
    lang = LANG_BY_SUFFIX.get(path.suffix.lower(), "text")
    try:
        lexer = get_lexer_by_name(lang)
    except Exception:
        lexer = TextLexer()
    body = highlight(code, lexer, HtmlFormatter(nowrap=True))
    return f'<pre class="code-block"><code class="language-{lang}">{body}</code></pre>'


def include_markdown(match: re.Match[str]) -> str:
    """Inline a generated Markdown fragment (tables produced by a script)."""
    rel = match.group(1).strip()
    path = (ROOT / rel).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"included markdown not found: {rel}")
    return path.read_text(encoding="utf-8").rstrip("\n")


def _formula_card(match: re.Match[str]) -> str:
    kind = match.group(1).strip().lower()
    title = html.escape(match.group(2).strip())
    body = match.group(3).strip()
    # split optional caption/notes after a line starting with 'Note:' or '---'
    note = ""
    m = re.split(r"\n\s*(?:Note:|Примечание:)\s*", body, maxsplit=1)
    formula = m[0].strip()
    if len(m) > 1:
        note = m[1].strip()
    formula_html = html.escape(formula)
    note_html = f'<div class="formula-note">{render_markdown(note)}</div>' if note else ''
    return (
        f'<div class="formula formula-{kind}">'
        f'<div class="formula-title">{title}</div>'
        f'<pre class="math" data-latex="{html.escape(formula, quote=True)}">{formula_html}</pre>'
        f'{note_html}</div>'
    )


def preprocess_formulas(text: str) -> str:
    # Explicit formula cards: :::formula Title ... :::
    def repl_card(m: re.Match[str]) -> str:
        title = m.group(1).strip()
        body = m.group(2).strip()
        return _formula_card(type('M', (), {'group': lambda self, i: ['formula', title, body][i-1]})())
    text = re.sub(r"(?ms)^:::formula\s+(.+?)\n(.*?)\n:::\s*$", repl_card, text)

    # Display math $$...$$ -> readable static block (PDF-safe fallback; LaTeX kept in data-latex)
    def repl_display(m: re.Match[str]) -> str:
        formula = m.group(1).strip()
        return f'<div class="formula formula-display"><pre class="math" data-latex="{html.escape(formula, quote=True)}">{html.escape(formula)}</pre></div>'
    text = re.sub(r"(?ms)^\$\$\s*(.+?)\s*\$\$\s*$", repl_display, text)

    # Inline math $...$ (simple, avoid $$ and currency-like cases)
    def repl_inline(m: re.Match[str]) -> str:
        formula = m.group(1).strip()
        return f'<code class="math-inline" data-latex="{html.escape(formula, quote=True)}">{html.escape(formula)}</code>'
    text = re.sub(r"(?<!\$)\$(?!\$)([^\n$]+?)(?<!\$)\$(?!\$)", repl_inline, text)
    return text


def render_markdown(text: str) -> str:
    text = re.sub(r"<!--\s*snippet:\s*([^\s]+)\s*-->", include_markdown, text)
    text = re.sub(r"<!--\s*include:\s*([^\s]+)\s*-->", include_code, text)
    text = preprocess_formulas(text)
    md = MarkdownIt("commonmark", {"html": True, "typographer": True})
    md.enable("table")
    md.enable("strikethrough")
    return md.render(text)


def add_heading_ids(body: str, chapter_no: str, headings: list[dict]) -> str:
    used: set[str] = set()

    def repl(match: re.Match[str]) -> str:
        level, attrs, inner = match.group(1), match.group(2), match.group(3)
        base = f"ch-{chapter_no}" if level == "1" else f"ch-{chapter_no}-{slugify(inner)}"
        anchor, n = base, 2
        while anchor in used:
            anchor = f"{base}-{n}"
            n += 1
        used.add(anchor)
        headings.append({
            "level": int(level),
            "id": anchor,
            "text": re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html.unescape(inner))).strip(),
        })
        return f"<h{level}{attrs} id=\"{anchor}\">{inner}</h{level}>"

    return re.sub(r"<h([12])([^>]*)>(.*?)</h\1>", repl, body, flags=re.S)


def toc_html(parts: list[dict]) -> str:
    rows: list[str] = []
    for part in parts:
        rows.append(f'<tr class="toc-part"><td colspan="2">{html.escape(part["name"])}</td></tr>')
        for chapter in part["chapters"]:
            rows.append(
                '<tr class="toc-chapter">'
                f'<td class="toc-title"><a href="#ch-{chapter["number"]}">{html.escape(chapter["title"])}</a></td>'
                f'<td class="toc-page"><a href="#ch-{chapter["number"]}"></a></td>'
                "</tr>"
            )
            for heading in chapter.get("headings", []):
                # Only numbered sections go to the TOC: "1.1 ...", "2.4 ...".
                # Unnumbered h2s ("Упражнения") repeat in every chapter.
                if heading["level"] == 2 and heading["text"].startswith(chapter["number"] + "."):
                    rows.append(
                        '<tr class="toc-section">'
                        f'<td class="toc-title"><a href="#{heading["id"]}">{html.escape(heading["text"])}</a></td>'
                        f'<td class="toc-page"><a href="#{heading["id"]}"></a></td>'
                        "</tr>"
                    )
    return '<table class="toc-table">' + "".join(rows) + "</table>"


def _git_short() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT.parent, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "nogit"


def build_version() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"build {ts} · git {_git_short()}"


def cover_html(config: dict, version: str) -> str:
    return f"""
<section class="cover">
  <div class="cover-rule"></div>
  <div class="cover-kicker">Практический учебник</div>
  <h1>{html.escape(config["title"])}</h1>
  <p class="cover-subtitle">{html.escape(config["subtitle"])}</p>
  <div class="cover-meta">
    <div>{html.escape(config["author"])}</div>
    <div>{html.escape(config["date"])}</div>
    <div>{html.escape(config["edition"])}</div>
    <div class="cover-version">{html.escape(version)}</div>
  </div>
</section>
"""


def part_page_html(part: dict) -> str:
    return f"""
<section class="part-page">
  <div class="part-kicker">Часть</div>
  <h1>{html.escape(part["name"])}</h1>
</section>
"""


def build() -> Path:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    version = build_version()
    parts = config["parts"]
    rendered_parts: list[tuple[dict, str]] = []
    toc_parts: list[dict] = []

    for part in parts:
        part_chapters: list[dict] = []
        part_html = ""
        for chapter in part["chapters"]:
            src = ROOT / chapter["file"]
            body = render_markdown(src.read_text(encoding="utf-8"))
            headings: list[dict] = []
            body = add_heading_ids(body, chapter["number"], headings)
            # The chapter opener: number, then the title from the Markdown.
            kicker = chapter.get("kicker", f'Глава {chapter["number"]}')
            body = body.replace(
                "<h1",
                f'<div class="chapter-kicker">{html.escape(kicker)}</div><h1',
                1,
            )
            part_html += f'<section class="chapter">{body}</section>'
            part_chapters.append({**chapter, "headings": headings})
        rendered_parts.append((part, part_html))
        toc_parts.append({"name": part["name"], "chapters": part_chapters})

    pygments_css = HtmlFormatter(style="friendly").get_style_defs(".code-block")
    css = (ROOT / "theme" / "book.css").read_text(encoding="utf-8") + "\n" + pygments_css
    body = cover_html(config, version)
    body += f'<section class="toc"><div class="toc-kicker">Содержание</div>{toc_html(toc_parts)}</section>'
    for part, chapter_html in rendered_parts:
        body += part_page_html(part)
        body += chapter_html

    document = f"""<!doctype html>
<html lang="{config.get("lang", "ru")}">
<head>
<meta charset="utf-8">
<title>{html.escape(config["title"])}</title>
<meta name="author" content="{html.escape(config["author"])}">
<meta name="description" content="{html.escape(config["subtitle"])}">
</head>
<body>{body}</body>
</html>"""

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "kev-book.html").write_text(document, encoding="utf-8")
    pdf = OUT / "kev-book.pdf"
    HTML(string=document, base_url=str(ROOT)).write_pdf(
        pdf,
        stylesheets=[CSS(string=css)],
        custom_metadata=True,
    )
    # Set PDF metadata including build version when pikepdf is available.
    try:
        import pikepdf
        with pikepdf.open(pdf, allow_overwriting_input=True) as doc:
            with doc.open_metadata() as meta:
                meta["dc:title"] = config["title"]
                meta["dc:creator"] = [config.get("author", "")]
                meta["dc:description"] = config.get("subtitle", "")
                meta["pdf:Producer"] = f"Kev book build ({version})"
                meta["xmp:CreatorTool"] = f"book/build.py ({version})"
            doc.save(pdf)
    except Exception:
        pass
    return pdf
    return pdf


if __name__ == "__main__":
    try:
        path = build()
    except Exception as exc:
        print(f"build failed: {exc}", file=sys.stderr)
        raise
    print(path)
