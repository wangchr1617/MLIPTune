"""Check the bilingual site and execute the downloadable examples offline."""
import ast
import base64
import copy
import os
from pathlib import Path
import re
import struct
import nbformat
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urljoin, urlsplit

from bs4 import BeautifulSoup
from nbclient import NotebookClient
import yaml


def png_size(raw: bytes) -> tuple[int, int]:
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", "invalid PNG header"
    return struct.unpack(">II", raw[16:24])


docs = Path("docs")
site = Path(os.environ.get("DOCS_SITE_DIR", "site")).resolve()
if "--built" not in sys.argv:
    subprocess.run([sys.executable, "-m", "mkdocs", "build", "--strict", "-d", site], check=True)
config = yaml.load(Path("mkdocs.yml").read_text(), Loader=yaml.BaseLoader)
base = config["site_url"]
package = "mlip_tune" if "MLIPTune" in base else "tdekit"
nav = config["nav"]
assert 5 <= len(nav) <= 6
pages = re.findall(r"[\w-]+\.md", str(nav))
assert len(pages) == len(set(pages))
titles = config["plugins"][1]["i18n"]["languages"][1]["nav_translations"]
for group in nav:
    for key, entries in group.items():
        assert key in titles, key
        if isinstance(entries, list):
            for entry in entries:
                assert next(iter(entry)) in titles, entry

exports = next(ast.literal_eval(node.value) for node in
               ast.parse(Path("src", package, "__init__.py").read_text()).body
               if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "__all__")
for prefix in ("", "zh/"):
    assert (site / prefix / "index.html").is_file()
books = sorted((docs / "notebooks").glob("*.ipynb"))
assert len(books) == (5 if package == "mlip_tune" else 6)
generated = {book.stem + ".md" for book in books}
assert generated <= set(pages)
for page in set(pages) - generated:
    counts = [len(re.findall(r"^## +", (docs / page.replace(".md", suffix)).read_text(), re.M))
              for suffix in (".md", ".zh.md")]
    assert counts[0] == counts[1], (page, counts)
for lang in ("", ".zh"):
    texts = []
    for page in set(pages) - generated:
        source = docs / page.replace(".md", lang + ".md")
        texts.append(source.read_text())
    missing = set(name for name in exports if name not in "\n".join(texts))
    assert not missing, (lang, missing)

private = re.compile(r"(?i)(?<![a-z0-9])(?:w12|w4|n04)(?!\d)|_validation/|cluster-alkemie|gpu05|\d+\.mu01|/(?:Users|home)/[^/\s]+/|/data/home/")
for source in subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard", "--",
                                      "docs", "examples", "legacy", "README.md"], text=True).splitlines():
    path = Path(source)
    if path.is_file() and path.suffix in {".md", ".py", ".toml", ".json", ".pbs", ".sh", ".inp", ".ipynb"}:
        assert not private.search(source + "\n" + path.read_text()), source
        if path.suffix == ".py":
            ast.parse(path.read_text(), filename=source)


def check_languages(page, soup):
    # A missing route can be served at any depth. Its only safe targets are the homes.
    route = page.relative_to(site).as_posix()
    slug = "" if route == "404.html" else route.removeprefix("zh/").removesuffix("index.html")
    root = urlsplit(base).path
    expected = {"en": root + slug, "zh": root + "zh/" + slug}
    for selector, lang, path in (
        (".md-select__link[hreflang]", "hreflang", "href"),
        ("[data-locale]", "data-locale", "data-page"),
    ):
        nodes = soup.select(selector)
        actual = {node[lang]: node.get(path) for node in nodes}
        assert len(nodes) == 2 and actual == expected, (page, selector, actual, expected)


ids = {}
links = []
for page in site.rglob("*.html"):
    soup = BeautifulSoup(page.read_text(), "html.parser")
    check_languages(page, soup)
    if page.name == "404.html":
        continue
    ids[page] = {tag["id"] for tag in soup.select("[id]")}
    for tag in soup.select("a[href], img[src]"):
        links.append((page, tag.get("href", tag.get("src"))))
for link in re.findall(r"\]\((https://[^)]+)\)", Path("README.md").read_text()):
    links.append((site / "index.html", link))
for page, href in links:
    url = urljoin(base + page.relative_to(site).as_posix(), href)
    if not url.startswith(base):
        continue
    target = urlsplit(url[len(base):])
    path = site / unquote(target.path)
    if path.is_dir():
        path /= "index.html"
    assert path.is_file(), (page, href)
    if target.fragment:
        assert unquote(target.fragment) in ids.get(path, set()), (page, href)
print(f"Checked {len(ids)} pages and {len(links)} references")


for source in books:
    slug = source.stem
    original = nbformat.read(source, as_version=4)
    code = [c.source for c in original.cells if c.cell_type == "code"]
    assert code and all(not c.get("outputs") for c in original.cells), slug
    install = original.metadata["tutorial"]["install"]
    sections = []
    rendered = []
    built_sizes = None
    en_notebook_path = None
    for lang, prefix in [("en", ""), ("zh", "zh/")]:
        page = site / prefix / slug / "index.html"
        article = BeautifulSoup(page.read_text(), "html.parser").article
        assert article.h1 and not private.search(article.get_text()), page
        sections.append([h["id"] for h in article.select("h2")])
        assert sections[-1], page
        first_h2 = article.select_one("h2")
        intro_codes = [c.get_text().strip() for c in first_h2.find_all_previous("code")
                       if c.find_parent("article") is article]
        assert install in intro_codes, (page, install, intro_codes)
        overview = BeautifulSoup((site / prefix / "gallery/index.html").read_text(), "html.parser")
        anchors = {a["href"].split("#", 1)[1] for a in overview.select("article a[href]")
                   if a["href"].startswith(f"../{slug}/#")}
        assert anchors == set(sections[-1]), (page, anchors, sections[-1])
        outputs = [node.get_text() for node in article.select("pre.nb-output")]
        plot_nodes = article.select("img.plot")
        figures = [Path(node["src"]).name for node in plot_nodes]
        assert outputs and figures, page
        sizes = []
        for node in plot_nodes:
            img_path = (page.parent / node["src"]).resolve()
            size = png_size(img_path.read_bytes())
            assert size[0] >= 900, (img_path, size)
            sizes.append(size)
        if lang == "en":
            built_sizes = sizes
        else:
            assert sizes == built_sizes, (slug, sizes, built_sizes)
        expected_stdout = "\n".join(o.strip() for o in outputs if o.strip())
        buttons = article.select("a[download]")
        assert len(buttons) == 2, page
        for button in buttons:
            local = (page.parent / button["href"]).resolve()
            assert local.is_relative_to(site) and local.is_file(), local
            assert local.name in {slug + ".py", slug + ".ipynb"}
            if local.suffix == ".ipynb":
                notebook = nbformat.read(local, as_version=4)
                nbformat.validate(notebook)
                for cell in notebook.cells:
                    for result in cell.get("outputs", []):
                        assert not private.search(result.get("text", "")), local
                inputs = [c for c in notebook.cells if c.cell_type == "code"]
                assert [c.source for c in inputs] == code
                assert all(c.execution_count and not any(o.output_type == "error" for o in c.outputs)
                           for c in inputs), local
                if lang == "en":
                    en_notebook_path = local
            else:
                program = local.read_text()
                assert all(block.rstrip() in program for block in code)
                with TemporaryDirectory() as tmp:
                    proc = subprocess.run([sys.executable, local], cwd=tmp, check=True,
                                          capture_output=True, text=True,
                                          env=dict(os.environ, MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES=""),
                                          timeout=120)
                    assert proc.stdout.strip() == expected_stdout, (local, proc.stdout, expected_stdout)
                    expected_pngs = [f"{slug}.png" if i == 0 else f"{slug}-{i + 1}.png"
                                     for i in range(len(figures))]
                    for name in expected_pngs:
                        saved = Path(tmp) / name
                        assert saved.is_file(), (local, name, list(Path(tmp).iterdir()))
                        size = png_size(saved.read_bytes())
                        assert size[0] >= 900, (local, name, size)
        assert {Path(a["href"]).suffix for a in buttons} == {".ipynb", ".py"}
        assert len(article.select(".nb-input")) == len(code)
        rendered.append((outputs, figures))
    # Re-execute a cleared copy with default NotebookClient settings (no retina flag).
    recheck = copy.deepcopy(nbformat.read(en_notebook_path, as_version=4))
    for cell in recheck.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    with TemporaryDirectory() as tmp:
        env = dict(os.environ, MPLBACKEND="module://matplotlib_inline.backend_inline",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
        NotebookClient(recheck, kernel_name="python3", timeout=120, record_timing=False,
                       allow_errors=False).execute(cwd=tmp, env=env)
    recheck_sizes = [
        png_size(base64.b64decode(out["data"]["image/png"]))
        for cell in recheck.cells if cell.cell_type == "code"
        for out in cell.outputs if "image/png" in out.get("data", {})
    ]
    assert recheck_sizes == built_sizes, (slug, recheck_sizes, built_sizes)
    assert sections[0] == sections[1] and rendered[0] == rendered[1], slug
    print(f"{slug}: {len(code)} cells, both languages, PNG saves, and default-Jupyter DPI verified")
