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

import hashlib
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

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False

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


FORMULA_DIR = OUT / "formulas"


def _formula_png(formula: str, display: bool) -> str | None:
    if not HAS_MPL:
        return None
    FORMULA_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1((("d" if display else "i") + "\n" + formula).encode("utf-8")).hexdigest()[:16]
    path = FORMULA_DIR / f"{key}.png"
    if not path.exists():
        fig = plt.figure(figsize=(8.2, 0.8) if display else (2.2, 0.35), dpi=220)
        fig.patch.set_alpha(0.0)
        # mathtext expects $...$; keep formula body as-is.
        expr = f"${formula}$"
        try:
            if display:
                fig.text(0.5, 0.5, expr, ha='center', va='center', fontsize=12)
            else:
                fig.text(0.01, 0.5, expr, ha='left', va='center', fontsize=10)
            fig.savefig(path, transparent=True, bbox_inches='tight', pad_inches=0.04)
        except Exception:
            plt.close(fig)
            return None
        finally:
            plt.close(fig)
    return f"formulas/{path.name}"


def _formula_html(formula: str, display: bool) -> str:
    src = _formula_png(formula, display)
    latex_attr = html.escape(formula, quote=True)
    if src:
        cls = "math-display-img" if display else "math-inline-img"
        alt = html.escape(formula)
        tag = f'<img class="{cls}" src="{src}" alt="{alt}" data-latex="{latex_attr}" />'
        if display:
            return f'<div class="formula formula-display">{tag}</div>'
        return tag
    # fallback: readable preformatted LaTeX
    safe = html.escape(formula)
    if display:
        return f'<div class="formula formula-display"><pre class="math" data-latex="{latex_attr}">{safe}</pre></div>'
    return f'<code class="math-inline" data-latex="{latex_attr}">{safe}</code>'


def _formula_card(match: re.Match[str]) -> str:
    title = html.escape(match.group(1).strip())
    body = match.group(2).strip()
    note = ""
    m = re.split(r"\n\s*(?:Note:|Примечание:)\s*", body, maxsplit=1)
    formula = m[0].strip()
    if len(m) > 1:
        note = m[1].strip()
    note_html = f'<div class="formula-note">{render_markdown(note)}</div>' if note else ''
    formula_html = _formula_html(formula, display=True)
    return (
        f'<div class="formula formula-card">'
        f'<div class="formula-title">{title}</div>'
        f'{formula_html}'
        f'{note_html}</div>'
    )


def preprocess_formulas(text: str) -> str:
    # Explicit formula cards: :::formula Title ... :::
    def repl_card(m: re.Match[str]) -> str:
        return _formula_card(m)
    text = re.sub(r"(?ms)^:::formula\s+(.+?)\n(.*?)\n:::\s*$", repl_card, text)

    # Display math $$...$$
    def repl_display(m: re.Match[str]) -> str:
        return _formula_html(m.group(1).strip(), display=True)
    text = re.sub(r"(?ms)^\$\$\s*(.+?)\s*\$\$\s*$", repl_display, text)

    # Inline math $...$
    def repl_inline(m: re.Match[str]) -> str:
        return _formula_html(m.group(1).strip(), display=False)
    text = re.sub(r"(?<!\$)\$(?!\$)([^\n$]+?)(?<!\$)\$(?!\$)", repl_inline, text)
    return text


def _lang_label(lang: str) -> str:
    lang = (lang or 'text').strip().lower()
    labels = {
        'json': 'JSON', 'python': 'Python', 'py': 'Python', 'bash': 'Bash', 'sh': 'Bash',
        'text': 'Text', 'txt': 'Text', 'yaml': 'YAML', 'yml': 'YAML', 'toml': 'TOML',
        'javascript': 'JavaScript', 'js': 'JavaScript', 'ts': 'TypeScript', 'tsx': 'TSX',
        'html': 'HTML', 'css': 'CSS', 'sql': 'SQL', 'markdown': 'Markdown', 'md': 'Markdown',
    }
    return labels.get(lang, lang.upper() if len(lang) <= 4 else lang.capitalize())


def _fence_renderer(*args):
    # markdown-it-py < 4 called the rule as (tokens, idx, options, env).
    # 4.x binds it to the renderer, so a leading ``self`` is prepended.
    tokens, idx, options, env = args[-4:]
    token = tokens[idx]
    info = (token.info or '').strip()
    lang = (info.split() or ['text'])[0].lower()
    code = token.content.rstrip('\n')
    try:
        lexer = get_lexer_by_name(lang, stripall=False)
    except Exception:
        lexer = TextLexer(stripall=False)
    body = highlight(code, lexer, HtmlFormatter(nowrap=True))
    label = _lang_label(lang)
    cls = f"code-block language-{html.escape(lang)}"
    return (
        f'<div class="code-wrap">'
        f'<div class="code-lang">{html.escape(label)}</div>'
        f'<pre class="{cls}"><code>{body}</code></pre>'
        f'</div>'
    )


def render_markdown(text: str) -> str:
    text = re.sub(r"<!--\s*snippet:\s*([^\s]+)\s*-->", include_markdown, text)
    text = re.sub(r"<!--\s*include:\s*([^\s]+)\s*-->", include_code, text)
    text = preprocess_formulas(text)
    md = MarkdownIt("commonmark", {"html": True, "typographer": True})
    md.enable("table")
    md.enable("strikethrough")
    md.add_render_rule("fence", _fence_renderer)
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
    cover_img = ROOT / "assets" / "cover-user.png"
    if not cover_img.exists():
        cover_img = ROOT / "assets" / "cover-decision-model.png"
    img_tag = f'<img class="cover-only" src="{cover_img.relative_to(ROOT).as_posix()}" alt="Cover" />' if cover_img.exists() else ''
    return f"""
<section class="cover cover-image-only">
  {img_tag}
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
