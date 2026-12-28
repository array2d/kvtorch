import html
import os
import re
import shutil
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "public"
TUTORIAL = ROOT / "tutorial"
BASE = "/kvtorch/"
REPOSITORY = "https://github.com/array2d/kvtorch"
CJK = re.compile(r"[\u4e00-\u9fff]")

STYLE = """
:root { color-scheme: light dark; --bg:#ffffff; --fg:#1f2328; --muted:#57606a; --line:#d0d7de;
        --accent:#0969da; --code:#f6f8fa; --panel:#f6f8fa; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#0d1117; --fg:#e6edf3; --muted:#8b949e; --line:#30363d; --accent:#4493f8;
          --code:#161b22; --panel:#161b22; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
       font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif; }
a { color:var(--accent); }
header { flex-wrap:wrap; border-bottom:1px solid var(--line); padding:14px 24px; display:flex; gap:24px; align-items:center; }
header a { text-decoration:none; font-weight:600; }
.brand { display:inline-flex; align-items:center; gap:10px; color:var(--fg); font-size:18px; }
.brand img { display:block; border-radius:7px; }
header nav { color:var(--muted); font-size:14px; display:flex; gap:16px; }
main { min-width:0; overflow-wrap:anywhere; padding:32px 24px 80px; }
.layout { display:grid; grid-template-columns:276px minmax(0,1fr) auto; }
.sidebar { position:sticky; top:0; align-self:start; max-height:100vh; overflow:auto;
           padding:26px 18px 42px; font-size:14px; line-height:1.4; overflow-wrap:anywhere; }
.contents { border-right:1px solid var(--line); }
.outline { grid-area:1 / 3; width:clamp(212px,18vw,268px); border-left:1px solid var(--line); }
.sidebar summary { display:none; cursor:pointer; font-weight:600; }
.sidebar ul { list-style:none; padding:0; margin:0 0 20px; }
.sidebar a, .sidebar strong { display:block; padding:6px 10px; border-radius:6px; text-decoration:none; }
.sidebar a { color:var(--muted); }
.sidebar strong, .sidebar .group { color:var(--fg); font-weight:600; }
.sidebar a:hover, .sidebar a:focus-visible { background:var(--panel); color:var(--accent); }
.sidebar [aria-current] { background:var(--panel); box-shadow:inset 3px 0 var(--accent);
                           color:var(--accent); font-weight:600; }
.sidebar .sub { padding-left:24px; font-size:13px; }
:target { scroll-margin-top:16px; }
@media (max-width:1000px) {
  .layout { display:block; }
  .sidebar { position:static; width:auto; max-height:none; border:0; border-bottom:1px solid var(--line); padding:0 14px; }
  .sidebar summary { display:list-item; padding:12px 10px; }
  .outline strong { display:none; }
  .sidebar nav { max-height:60vh; overflow:auto; }
  .sidebar a { padding-block:10px; }
}
@media (max-width:850px) {
  header { padding:12px 16px; gap:12px; }
  header nav { gap:12px; }
  .brand { font-size:16px; gap:7px; }
  .brand img { width:28px; height:28px; }
  main { padding:22px 18px 60px; }
}
h1 { font-size:30px; margin:0 0 16px; }
h2 { font-size:22px; margin:32px 0 12px; border-bottom:1px solid var(--line); padding-bottom:6px; }
h3 { font-size:18px; margin:26px 0 10px; }
pre { background:var(--code); padding:14px 16px; overflow:auto; border-radius:8px; border:1px solid var(--line); }
code { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:13.5px; }
p code, li code, td code { background:var(--code); padding:1px 5px; border-radius:5px; }
table { overflow-wrap:normal; border-collapse:collapse; width:100%; margin:14px 0; display:block; overflow-x:auto; }
th, td { border:1px solid var(--line); padding:8px 10px; text-align:left; vertical-align:top; }
th { background:var(--panel); }
img { max-width:100%; height:auto; background:var(--bg); }
.paper { max-width:940px; width:100%; margin:0 auto; font:17px/1.65 Georgia,serif; }
.paper :is(h1,h2,h3,table,.actions,.chapters) { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
.paper h1 { line-height:1.25; }
.paper p:first-child:has(> a[id]:empty) { margin:0; height:0; }
.paper table code { font-size:0.95em; }
.paper table { font-size:14px; line-height:1.5; }
.paper img { display:block; width:100%; border:1px solid var(--line); background:white; padding:8px; }
.paper p:has(> img) + p { font-size:15px; line-height:1.5; margin-bottom:26px; }
.chapters { padding:0; list-style:none; }
.chapters a { display:block; padding:9px 0; text-decoration:none; border-bottom:1px solid var(--line); }
.chapters a:hover { text-decoration:underline; }
.meta { color:var(--muted); font-size:14px; }
.cards { display:grid; grid-template-columns:repeat(auto-fill,minmax(260px,1fr)); gap:16px; margin:20px 0; }
.card { border:1px solid var(--line); border-radius:10px; padding:16px; background:var(--panel);
        display:flex; flex-direction:column; gap:6px; text-decoration:none; color:var(--fg); }
.card:hover { border-color:var(--accent); }
.card h3 { margin:0; font-size:16px; }
.card p { margin:0; color:var(--muted); font-size:14px; }
.tags { display:flex; flex-wrap:wrap; gap:6px; margin-top:6px; }
.tag { font-size:12px; border:1px solid var(--line); border-radius:999px; padding:1px 8px;
       color:var(--muted); background:var(--bg); }
.actions { display:flex; gap:14px; margin-top:14px; flex-wrap:wrap; }
.actions a { border:1px solid var(--line); border-radius:8px; padding:8px 12px; text-decoration:none;
             background:var(--panel); font-size:14px; }
.actions a:hover { border-color:var(--accent); }
"""

MARKDOWN_EXTENSIONS = ["toc", "tables", "fenced_code", "sane_lists"]


def slugify(text, separator="-"):
    """GitHub-flavored heading anchor, so in-page links keep working."""
    text = text.strip().lower()
    text = re.sub(r"[^\w\- ]", "", text, flags=re.UNICODE)
    return text.replace(" ", separator)


def render(markdown_text):
    converter = markdown.Markdown(extensions=MARKDOWN_EXTENSIONS, output_format="html5",
                                  extension_configs={"toc": {"slugify": slugify}})
    body = converter.convert(markdown_text)
    return body, converter.toc_tokens


def sidebar(groups, current, headings):
    def link(url, label, css=""):
        active = ' aria-current="page"' if url == current else ""
        return f'<a class="{css}" href="{html.escape(url)}"{active}>{html.escape(label)}</a>'

    def sections(tokens):
        for token in tokens:
            level = token["level"]
            if level in (2, 3):
                label = html.unescape(re.sub(r"<[^>]+>", "", token["name"]))
                yield link(current + "#" + token["id"], label, "sub" if level == 3 else "")
            yield from sections(token["children"])

    def listing(links):
        return "<ul>" + "".join(f"<li>{item}</li>" for item in links) + "</ul>"

    items = list(sections(headings))
    outline = f"""<details class="sidebar outline" open>
<summary>On this page</summary>
<nav aria-label="On this page"><strong>On this page</strong>{listing(items)}</nav>
</details>""" if items else ""
    content = ""
    for title, url, pages in groups:
        content += link(url, title, "group")
        content += listing(link(path, label) for path, label in pages)
    return f"""<details class="sidebar contents" open>
<summary>Contents</summary>
<nav aria-label="Contents">{content}</nav>
</details>
{outline}
<script>
const narrow = matchMedia('(max-width:1000px)');
for (const menu of document.querySelectorAll('.sidebar')) {{
  const resizeMenu = () => {{ menu.open = !narrow.matches; }};
  resizeMenu();
  narrow.addEventListener('change', resizeMenu);
  menu.addEventListener('click', event => {{
    if (narrow.matches && event.target.closest('a')) menu.open = false;
  }});
}}
</script>"""


def page(title, body, source=None, *, navigation="", paper=False):
    language = "zh" if CJK.search(body) else "en"
    edit = ""
    if source is not None:
        relative = Path(source).resolve().relative_to(ROOT).as_posix()
        branch = os.environ.get("SITE_BRANCH", "main")
        edit = (f'<div class="actions"><a href="{REPOSITORY}/blob/{branch}/{relative}">'
                f'View source on GitHub</a>'
                f'<a href="{REPOSITORY}">Repository</a></div>')
    return f"""<!doctype html>
<html lang="{language}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<link rel="icon" href="{BASE}assets/kvspace.svg" type="image/svg+xml">
<style>{STYLE}</style>
</head>
<body>
<header>
<a class="brand" href="{BASE}" aria-label="kvtorch home">
<picture>
<source media="(prefers-reduced-motion: reduce)" srcset="{BASE}assets/kvspace.svg">
<img src="{BASE}assets/kvspace-walk.gif" width="34" height="34" alt="">
</picture>kvtorch</a>
<nav><a href="{BASE}tutorials/">Tutorials</a><a href="{BASE}docs/">Docs</a>
<a href="{REPOSITORY}">GitHub</a></nav>
</header>
{'<div class="layout">' if navigation else ''}
{navigation}
<main{' class="paper"' if paper else ''}>
{body}
{edit}
</main>
{'</div>' if navigation else ''}
</body>
</html>
"""


def relative_target(source: Path, target: str):
    """Convert a link found in source into a site-absolute path."""
    if target.startswith(("http://", "https://", "mailto:", "data:", "#")):
        return target
    path, _, anchor = target.partition("#")
    resolved = (source.parent / path).resolve()
    anchor = ("#" + slugify(anchor)) if anchor else ""
    try:
        relative = resolved.relative_to(ROOT)
    except ValueError:
        return target
    parts = relative.parts
    if not parts:
        return ("/kvtorch/" + anchor) if anchor else "/kvtorch/"
    if parts[0] == "tutorial":
        if len(parts) == 1:
            return "/kvtorch/tutorials/" + anchor
        name = parts[1]
        if len(parts) == 2 or (len(parts) == 3 and parts[2] == "README.md"):
            return f"/kvtorch/tutorials/{name}/" + anchor
        return f"/kvtorch/files/{relative.as_posix()}" + anchor
    if parts[0] == "docs" and len(parts) == 2 and parts[1].endswith(".md"):
        return f"/kvtorch/docs/{parts[1].removesuffix('.md')}.html" + anchor
    if len(parts) == 1 and parts[0] == "README.md":
        return "/kvtorch/" + anchor
    return f"/kvtorch/files/{relative.as_posix()}" + anchor


def rewrite(markdown_text, source):
    code_spans = []
    def hide(match):
        code_spans.append(match.group(0))
        return f"\x00{len(code_spans) - 1}\x00"
    hidden = re.sub(r"```.*?```", hide, markdown_text, flags=re.S)
    hidden = re.sub(r"`[^`\n]*`", hide, hidden)

    def replace(match):
        return f"]({relative_target(source, match.group(1))})"

    rewritten = re.sub(r"\]\(([^)\s]+)\)", replace, hidden)
    for index, block in enumerate(code_spans):
        rewritten = rewritten.replace(f"\x00{index}\x00", block)
    return rewritten


def title_of(markdown_text, fallback):
    for line in markdown_text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def summary_of(markdown_text):
    """First prose paragraph, stripped of markdown emphasis."""
    in_code = False
    for block in markdown_text.split("\n\n"):
        stripped = block.strip()
        if not stripped or stripped.startswith(("#", "!", "|", "```", "-", ">", "[")):
            continue
        text = re.sub(r"\s+", " ", stripped)
        text = re.sub(r"[`*_]", "", text)
        return text[:200]
    return ""


def wall_replays(directory):
    videos = []
    for path in (directory / "report/trajectories").iterdir():
        number, outcome = re.fullmatch(r"ep_(\d+)_(succ|fail)\.mp4", path.name).groups()
        videos.append((int(number), {"succ": "success", "fail": "failure"}[outcome], path))
    videos.sort()
    if [number for number, _, _ in videos] != list(range(96)) or sum(result == "success" for _, result, _ in videos) != 79:
        raise ValueError("Expected Wall episodes 0–95 with 79 successes")
    episodes = "".join(
        f'<a href="{BASE}files/{path.relative_to(ROOT).as_posix()}" data-outcome="{outcome}" '
        f'aria-label="Episode {number}, {outcome}">{number:02}</a>'
        for number, outcome, path in videos
    )
    return """
<style>
#wall-player { container-type:inline-size; font-size:14px; font-variant-numeric:tabular-nums; }
#wall-player button, #wall-player select { font:inherit; font-weight:600; color:inherit; background:var(--bg);
  border:1px solid var(--line); border-radius:7px; padding:6px 10px; cursor:pointer; }
#wall-player button:hover, #wall-player select:hover { border-color:var(--accent); }
#wall-player button[aria-pressed=true] { background:var(--fg); border-color:var(--fg); color:var(--bg); }
#wall-player [data-outcome=success] { --result:#126b50; --wash:#e1f4ed; }
#wall-player [data-outcome=failure] { --result:#a03b15; --wash:#ffeadb; }
@media (prefers-color-scheme:dark) {
  #wall-player [data-outcome=success] { --result:#87dfc2; --wash:#13372e; }
  #wall-player [data-outcome=failure] { --result:#ffba8d; --wash:#46271b; }
}
.wall-view { display:grid; gap:18px; padding:18px; background:var(--panel); border:1px solid var(--line); border-radius:12px; }
.wall-film { width:min(100%,300px); margin:auto; }
.wall-film video { display:block; width:100%; aspect-ratio:1; background:white; border-radius:6px; border:1px solid var(--line); }
.wall-controls, .wall-filters, .wall-label { display:flex; gap:6px; align-items:center; justify-content:space-between; }
.wall-label { margin-bottom:10px; font-weight:600; }
.wall-label span { color:var(--result); }
.wall-controls { margin-top:10px; }
.wall-controls button { flex:1; white-space:nowrap; }
#wall-player .wall-controls :is(button, select) { padding-inline:6px; }
.wall-filters { justify-content:start; flex-wrap:wrap; margin-bottom:12px; }
.wall-filters button[data-outcome]::before { content:""; display:inline-block; width:9px; height:9px;
  background:var(--result); border-radius:50%; margin-right:6px; }
.wall-filters button[aria-pressed=true]::before { background:var(--wash); }
.wall-grid { display:grid; grid-template-columns:repeat(8,1fr); gap:5px; }
.wall-grid a { border-radius:5px; text-decoration:none; background:var(--wash); color:var(--result);
  text-align:center; font-weight:600; line-height:34px; }
.wall-grid a[data-outcome=failure] { text-decoration:underline; text-underline-offset:3px; }
.wall-grid a[aria-current], .wall-grid a:hover { outline:2px solid var(--result); outline-offset:-2px; }
.wall-grid a[aria-current] { background:var(--result); color:var(--wash); }
@container (min-width:700px) {
  .wall-view { grid-template-columns:minmax(224px,34%) 1fr; gap:24px; align-items:start; }
  .wall-grid { grid-template-columns:repeat(12,1fr); }
}
@container (max-width:415px) {
  .wall-view { padding:10px; }
  #wall-player .wall-filters button { padding:6px; font-size:13px; flex:auto; }
}
</style>
<section id="wall-player" aria-label="Wall episode player">
<div class="wall-view">
  <div class="wall-film">
    <div class="wall-label"><span aria-live="polite"></span><a download>MP4 ↓</a></div>
    <video muted loop playsinline aria-label="Wall simulation"></video>
    <div class="wall-controls">
      <button aria-label="Previous episode">←</button><button>Play</button>
      <button aria-label="Next episode">→</button>
      <select aria-label="Playback speed"><option value="0.25">0.25×</option><option value="0.5" selected>0.5×</option><option value="1">1×</option></select>
    </div>
  </div>
  <div>
    <div class="wall-filters" role="group" aria-label="Filter episodes">
      <button aria-pressed="true">All 96</button>
      <button data-outcome="success" aria-pressed="false">Success 79</button>
      <button data-outcome="failure" aria-pressed="false">Failure 17</button>
    </div>
    <div class="wall-grid" role="group" aria-label="Episodes">""" + episodes + """</div>
  </div>
</div>
</section>
<script type="module">
const player = document.querySelector('#wall-player');
const film = player.querySelector('.wall-film');
const video = player.querySelector('video');
const label = player.querySelector('.wall-label span');
const speed = player.querySelector('select');
const [previous, play, next] = player.querySelectorAll('.wall-controls button');
const filters = player.querySelectorAll('.wall-filters button');
const episodes = [...player.querySelectorAll('.wall-grid a')];
let visible = episodes;
let current = episodes[0];
function showEpisode(episode, autoplay = true) {
  current.removeAttribute('aria-current');
  current = episode;
  current.setAttribute('aria-current', 'true');
  label.dataset.outcome = episode.dataset.outcome;
  label.textContent = 'Episode ' + episode.textContent + ' · ' + (episode.dataset.outcome === 'success' ? 'Success' : 'Failure');
  player.querySelector('[download]').href = episode.href;
  video.src = episode.href;
  video.defaultPlaybackRate = video.playbackRate = Number(speed.value);
  video.autoplay = autoplay;
}
for (const filter of filters) filter.onclick = () => {
  for (const button of filters) button.setAttribute('aria-pressed', String(button === filter));
  const outcome = filter.dataset.outcome;
  visible = episodes.filter(episode => !outcome || episode.dataset.outcome === outcome);
  for (const episode of episodes) episode.hidden = !visible.includes(episode);
  if (current.hidden) showEpisode(visible[0]);
};
for (const episode of episodes) episode.onclick = event => {
  if (event.metaKey || event.ctrlKey || event.shiftKey) return;
  event.preventDefault();
  showEpisode(episode);
  film.scrollIntoView({block:'nearest'});
};
previous.onclick = () => showEpisode(visible.at(visible.indexOf(current) - 1));
next.onclick = () => showEpisode(visible[(visible.indexOf(current) + 1) % visible.length]);
play.onclick = () => video.paused ? video.play() : video.pause();
video.onplay = () => play.textContent = 'Pause';
video.onpause = () => play.textContent = 'Play';
speed.onchange = () => video.playbackRate = Number(speed.value);
showEpisode(current, !matchMedia('(prefers-reduced-motion: reduce)').matches);
</script>"""


def copy_assets():
    """Copy everything that markdown links point at into /files."""
    shutil.copytree(ROOT / "site/assets", OUT / "assets", ignore=shutil.ignore_patterns(".DS_Store"))
    for figure in (ROOT / "docs/figures").glob("*.svg"):
        target = OUT / "files/docs/figures" / figure.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(figure, target)
    for source in sorted(TUTORIAL.rglob("*")):
        if not source.is_file() or source.name == ".DS_Store" or source.suffix == ".pyc":
            continue
        relative = source.relative_to(ROOT)
        target = OUT / "files" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for source in sorted((ROOT / "kvtorch").glob("*.py")):
        target = OUT / "files" / "kvtorch" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for directory in sorted((OUT / "files").rglob("*")):
        if directory.is_dir():
            write_file_index(directory)


def write_file_index(directory):
    """Directory links in the markdown resolve to a generated listing page."""
    entries = sorted(directory.iterdir(), key=lambda path: (not path.is_dir(), path.name))
    items = []
    for entry in entries:
        if entry.name == "index.html":
            continue
        suffix = "/" if entry.is_dir() else ""
        items.append(f'<li><a href="{entry.name}{suffix}">{html.escape(entry.name)}{suffix}</a></li>')
    title = f"{directory.relative_to(OUT).as_posix()}/"
    write(directory / "index.html", page(title, f"<h1>{html.escape(title)}</h1><ul>{''.join(items)}</ul>"))


def check_links():
    """Every root-relative link must resolve inside the published site."""
    import html as html_module
    problems = []
    for page_path in sorted(OUT.rglob("*.html")):
        text = page_path.read_text(encoding="utf-8")
        for match in re.finditer(r'(?:href|src)="([^"]+)"', text):
            link = html_module.unescape(match.group(1))
            if not link.startswith("/kvtorch/"):
                continue
            path, _, anchor = link.partition("#")
            relative = path.removeprefix("/kvtorch/").rstrip("/")
            candidate = OUT / relative if relative else OUT
            if candidate.is_dir():
                candidate = candidate / "index.html"
            if not candidate.exists():
                problems.append((page_path.relative_to(OUT), link))
            elif anchor and candidate.suffix == ".html":
                ids = set(re.findall(r'id="([^"]+)"', candidate.read_text(encoding="utf-8")))
                if anchor not in ids:
                    problems.append((page_path.relative_to(OUT), link))
    return problems


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def build():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    copy_assets()

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    body, _ = render(rewrite(readme, ROOT / "README.md"))
    write(OUT / "index.html", page("kvtorch", body))

    docs = list((ROOT / "docs").glob("*.md"))
    tutorials = sorted(
        (directory for directory in TUTORIAL.iterdir() if directory.is_dir() and not directory.name.startswith((".", "_"))),
        key=lambda directory: int(directory.name.split("-", 1)[0]) if directory.name.split("-", 1)[0].isdigit() else 999,
    )
    sources = {path: path.read_text(encoding="utf-8") for path in docs}
    for directory in tutorials:
        readme = directory / "README.md"
        sources[directory] = readme.read_text(encoding="utf-8") if readme.exists() else ""
    titles = {path: title_of(text, path.stem) for path, text in sources.items()}
    for doc in docs:
        titles[doc] = re.search(r"^#{1,2} ((?:[0-9]+|A)\. .+)$", sources[doc], re.M)[1]
    docs.sort(key=lambda doc: int(titles[doc].partition(".")[0]) if titles[doc][0].isdigit() else float("inf"))
    groups = [
        ("Docs", BASE + "docs/", [
            (f"{BASE}docs/{doc.stem}.html", titles[doc])
            for doc in docs
        ]),
        ("Tutorials", BASE + "tutorials/", [
            (f"{BASE}tutorials/{directory.name}/", f"{directory.name.split('-', 1)[0]} · {titles[directory]}")
            for directory in tutorials
        ]),
    ]

    def guide(title, body, path, headings=()):
        navigation = sidebar(groups, BASE + path, headings)
        target = OUT / path
        if path.endswith("/"):
            target = target / "index.html"
        write(target, page(title, body, navigation=navigation, paper=path.startswith("docs/")))

    cover = sources[docs[0]].split("## 1. ", 1)[0]
    body, _ = render(rewrite(cover, docs[0]))
    chapters = "".join(f'<li><a href="{url}">{html.escape(title)}</a></li>' for url, title in groups[0][2])
    guide(title_of(cover, "Docs"), body + f'<h2>Contents</h2><ul class="chapters">{chapters}</ul>', "docs/")
    for doc in docs:
        body, headings = render(rewrite(sources[doc], doc))
        guide(titles[doc], body, f"docs/{doc.stem}.html", headings)

    cards = ""
    for directory in tutorials:
        title = titles[directory]
        summary = summary_of(sources[directory])
        roles = [role.name for role in sorted(directory.iterdir())
                 if role.is_dir() and (role / "__main__.py").exists()]
        tags = "".join(f'<span class="tag">{html.escape(role)}</span>' for role in roles)
        cards += (f'<a class="card" href="/kvtorch/tutorials/{directory.name}/">'
                  f'<h3>{html.escape(title)}</h3><p>{html.escape(summary)}</p>'
                  f'<div class="tags">{tags}</div></a>')
    guide("Tutorials", f'<h1>Tutorials</h1><p class="meta">Discovered from <code>tutorial/</code>.</p>'
                       f'<div class="cards">{cards}</div>', "tutorials/")

    for directory in tutorials:
        readme = directory / "README.md"
        headings = []
        if readme.exists():
            body, headings = render(rewrite(sources[directory], readme))
            if directory.name == "18-jepa-wm":
                body = body.replace('<div id="wall-player"></div>', wall_replays(directory))
        else:
            members = [path.relative_to(directory).as_posix() for path in sorted(directory.rglob("*"))
                       if path.is_file() and path.name != ".DS_Store"]
            listing = "".join(f"<li><code>{html.escape(member)}</code></li>" for member in members)
            body = (f"<h1>{html.escape(directory.name)}</h1>"
                    f"<p class=\"meta\">This tutorial directory has no README yet. "
                    f"Files present:</p><ul>{listing}</ul>")
        guide(titles[directory], body, f"tutorials/{directory.name}/", headings)

    write(OUT / ".nojekyll", "")
    problems = check_links()
    for page_path, link in problems:
        print(f"warning: broken link in {page_path}: {link}", file=sys.stderr)
    print(f"site: {len(docs)} docs, {len(tutorials)} tutorials, "
          f"{len(problems)} broken links -> {OUT}")
    return int(bool(problems))


def export_figures():
    import pymupdf

    directory = ROOT / "docs/figures"
    sources = re.findall(r"\\input\{(.+?)\.tex\}", (directory / "main.tex").read_text())
    with pymupdf.open(ROOT / "build/figures/main.pdf") as pages:
        for name, page in zip(sources, pages, strict=True):
            write(directory / f"{name}.svg", page.get_svg_image())


if __name__ == "__main__":
    if sys.argv[1:] == ["--figures"]:
        export_figures()
    else:
        sys.exit(build())
