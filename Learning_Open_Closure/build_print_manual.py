"""Build the print-friendly Open Closure learning manual from Markdown sources.

This keeps the HTML in parity with the lesson `.md` files. It intentionally uses a small local
Markdown renderer instead of a dependency, because the source lessons use a limited subset:
headings, paragraphs, lists, blockquotes, fenced code blocks, inline code, bold/italic, and tables.

Run from project root:
    python Learning_Open_Closure/build_print_manual.py
"""

from __future__ import annotations

from html import escape
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Open_Closure_Learning_Manual_Print.html"
LESSONS = [
    "README.md",
    "00_learning_path.md",
    "01_from_deep_learning_to_open_closure.md",
    "02_closure_interface_lab.md",
    "03_masked_attention_reading_guide.md",
    "04_construction_layer_lab.md",
    "05_usecase_labs.md",
    "06_open_closure_and_latent_seeds.md",
    "exercises/README.md",
]


def slug(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text).lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text or "section"


def inline_md(text: str) -> str:
    text = escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)
    return text


def is_table(lines: list[str], i: int) -> bool:
    return (
        i + 1 < len(lines)
        and lines[i].strip().startswith("|")
        and lines[i + 1].strip().startswith("|")
        and set(lines[i + 1].strip().replace("|", "").replace(":", "").replace(" ", "")) <= {"-"}
    )


def render_table(lines: list[str], i: int) -> tuple[str, int]:
    header = [c.strip() for c in lines[i].strip().strip("|").split("|")]
    i += 2  # skip header separator
    rows: list[list[str]] = []
    while i < len(lines) and lines[i].strip().startswith("|"):
        rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
        i += 1
    html = ["<table>", "<thead><tr>"]
    html.extend(f"<th>{inline_md(c)}</th>" for c in header)
    html.append("</tr></thead>")
    html.append("<tbody>")
    for row in rows:
        html.append("<tr>")
        html.extend(f"<td>{inline_md(c)}</td>" for c in row)
        html.append("</tr>")
    html.append("</tbody></table>")
    return "\n".join(html), i


def flush_paragraph(buf: list[str], out: list[str]) -> None:
    if not buf:
        return
    out.append(f"<p>{inline_md(' '.join(buf))}</p>")
    buf.clear()


def render_markdown(md: str) -> tuple[str, list[tuple[int, str, str]]]:
    lines = md.splitlines()
    out: list[str] = []
    headings: list[tuple[int, str, str]] = []
    para: list[str] = []
    list_stack: list[str] = []
    in_code = False
    code_lang = ""
    code_buf: list[str] = []
    in_blockquote = False
    blockquote_buf: list[str] = []
    i = 0

    def close_lists() -> None:
        while list_stack:
            out.append(f"</{list_stack.pop()}>")

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        if in_code:
            if stripped.startswith("```"):
                out.append(
                    f'<pre><code class="language-{escape(code_lang)}">'
                    + escape("\n".join(code_buf))
                    + "</code></pre>"
                )
                code_buf = []
                code_lang = ""
                in_code = False
            else:
                code_buf.append(raw)
            i += 1
            continue

        if stripped.startswith("```"):
            flush_paragraph(para, out)
            close_lists()
            if in_blockquote:
                out.append("<blockquote>" + inline_md(" ".join(blockquote_buf)) + "</blockquote>")
                blockquote_buf = []
                in_blockquote = False
            code_lang = stripped[3:].strip()
            in_code = True
            i += 1
            continue

        if not stripped:
            flush_paragraph(para, out)
            close_lists()
            if in_blockquote:
                out.append("<blockquote>" + inline_md(" ".join(blockquote_buf)) + "</blockquote>")
                blockquote_buf = []
                in_blockquote = False
            i += 1
            continue

        if is_table(lines, i):
            flush_paragraph(para, out)
            close_lists()
            html, i = render_table(lines, i)
            out.append(html)
            continue

        h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if h:
            flush_paragraph(para, out)
            close_lists()
            level = len(h.group(1))
            title = h.group(2).strip()
            ident = slug(title)
            headings.append((level, title, ident))
            out.append(f'<h{level} id="{ident}">{inline_md(title)}</h{level}>')
            i += 1
            continue

        if stripped.startswith(">"):
            flush_paragraph(para, out)
            close_lists()
            in_blockquote = True
            blockquote_buf.append(stripped.lstrip(">").strip())
            i += 1
            continue

        bullet = re.match(r"^[-*]\s+(.*)$", stripped)
        ordered = re.match(r"^\d+\.\s+(.*)$", stripped)
        if bullet or ordered:
            flush_paragraph(para, out)
            tag = "ul" if bullet else "ol"
            if not list_stack or list_stack[-1] != tag:
                close_lists()
                out.append(f"<{tag}>")
                list_stack.append(tag)
            item = (bullet or ordered).group(1)
            out.append(f"<li>{inline_md(item)}</li>")
            i += 1
            continue

        close_lists()
        para.append(stripped)
        i += 1

    flush_paragraph(para, out)
    close_lists()
    if in_blockquote:
        out.append("<blockquote>" + inline_md(" ".join(blockquote_buf)) + "</blockquote>")
    return "\n".join(out), headings


CSS = """
:root {
  --ink: #17202a;
  --muted: #52616b;
  --rule: #d8dee4;
  --soft: #f6f8fa;
  --accent: #243b53;
  --accent-soft: #edf2f7;
  --code: #0f1720;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  color: var(--ink);
  background: #fff;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 16px;
  line-height: 1.55;
}
.page { max-width: 940px; margin: 0 auto; padding: 40px 50px 70px; }
h1, h2, h3, h4 {
  color: var(--accent);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
  line-height: 1.2;
  margin: 1.35em 0 0.45em;
}
h1 { font-size: 2.4rem; letter-spacing: -0.03em; margin-top: 0; }
h2 { border-bottom: 1px solid var(--rule); font-size: 1.55rem; padding-bottom: .25rem; }
h3 { font-size: 1.15rem; }
p { margin: .7em 0; }
a { color: #174ea6; text-decoration: none; }
ul, ol { padding-left: 1.45rem; }
li { margin: .25rem 0; }
code {
  background: var(--soft);
  border: 1px solid var(--rule);
  border-radius: 4px;
  color: var(--code);
  font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
  font-size: .92em;
  padding: .05rem .25rem;
}
pre {
  background: #f3f5f7;
  border: 1px solid var(--rule);
  border-radius: 8px;
  overflow-x: auto;
  padding: 1rem;
  white-space: pre-wrap;
  word-break: break-word;
}
pre code { background: transparent; border: 0; padding: 0; }
table { border-collapse: collapse; margin: 1rem 0; width: 100%; }
th, td { border: 1px solid var(--rule); padding: .55rem .65rem; text-align: left; vertical-align: top; }
th {
  background: var(--accent-soft);
  color: var(--accent);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
  font-size: .92rem;
}
blockquote {
  border-left: 4px solid var(--accent);
  color: #263645;
  margin: 1rem 0;
  padding: .45rem 1rem;
  background: var(--accent-soft);
}
.subtitle {
  color: var(--muted);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
  font-size: 1.05rem;
  max-width: 760px;
}
.meta {
  border-top: 1px solid var(--rule);
  border-bottom: 1px solid var(--rule);
  color: var(--muted);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
  font-size: .9rem;
  margin: 2rem 0;
  padding: .65rem 0;
}
.toc {
  background: var(--soft);
  border: 1px solid var(--rule);
  border-radius: 10px;
  padding: 1rem 1.25rem;
}
.source-note {
  color: var(--muted);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
  font-size: .85rem;
  margin-top: -.15rem;
}
section.lesson { margin-top: 2.5rem; }
@page { margin: 18mm 16mm; }
@media print {
  body { font-size: 11.5pt; }
  .page { max-width: none; padding: 0; }
  h1 { font-size: 24pt; }
  h2 { font-size: 16pt; page-break-after: avoid; }
  h3, h4 { page-break-after: avoid; }
  pre, blockquote, table { break-inside: avoid; page-break-inside: avoid; }
  section.lesson { break-before: page; page-break-before: always; }
  a { color: inherit; text-decoration: none; }
}
"""


def build() -> None:
    rendered_sections: list[str] = []
    toc_items: list[str] = []
    all_headings: list[tuple[int, str, str]] = []

    for idx, rel in enumerate(LESSONS):
        path = ROOT / rel
        md = path.read_text(encoding="utf-8")
        html, headings = render_markdown(md)
        all_headings.extend(headings)
        first_h1 = next((h for h in headings if h[0] == 1), None)
        title = first_h1[1] if first_h1 else rel
        ident = first_h1[2] if first_h1 else slug(rel)
        toc_items.append(f'<li><a href="#{ident}">{escape(title)}</a> <span class="source-note">({escape(rel)})</span></li>')
        section_class = "overview" if idx == 0 else "lesson"
        rendered_sections.append(
            f'<section class="{section_class}">\n<p class="source-note">Source: <code>{escape(rel)}</code></p>\n{html}\n</section>'
        )

    toc = "<ol>\n" + "\n".join(toc_items) + "\n</ol>"
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Learning Open Closure - Print Manual</title>
  <style>{CSS}</style>
</head>
<body>
  <main class="page">
    <header>
      <h1>Learning Open Closure</h1>
      <p class="subtitle">A printer-friendly workbook generated from the Markdown lessons in <code>Learning_Open_Closure/</code>.</p>
      <div class="meta">
        Generated from Markdown sources by <code>Learning_Open_Closure/build_print_manual.py</code>.<br>
        To update this file after editing lessons, run: <code>python Learning_Open_Closure/build_print_manual.py</code>.
      </div>
      <nav class="toc">
        <h2>Contents</h2>
        {toc}
      </nav>
    </header>
    {"".join(rendered_sections)}
  </main>
</body>
</html>
"""
    OUT.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {OUT}")
    print(f"Rendered {len(LESSONS)} Markdown files and {len(all_headings)} headings.")


if __name__ == "__main__":
    build()

