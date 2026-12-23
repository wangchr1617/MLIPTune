"""Check the bilingual site and execute the downloadable examples offline."""
import ast
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urljoin, urlsplit

from bs4 import BeautifulSoup
import yaml


docs = Path("docs")
site = Path(os.environ.get("DOCS_SITE_DIR", "site")).resolve()
config = yaml.load(Path("mkdocs.yml").read_text(), Loader=yaml.BaseLoader)
base = config["site_url"]
package = "mlip_tune" if "MLIPTune" in base else "tdekit"
nav = config["nav"]
assert 5 <= len(nav) <= 6
pages = re.findall(r"[\w-]+\.md", str(nav))
assert 16 <= len(pages) <= 20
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
for page in pages:
    counts = [len(re.findall(r"^## +", (docs / page.replace(".md", suffix)).read_text(), re.M))
              for suffix in (".md", ".zh.md")]
    assert counts[0] == counts[1], (page, counts)
for lang in ("", ".zh"):
    texts = []
    for page in pages:
        source = docs / page.replace(".md", lang + ".md")
        texts.append(source.read_text())
    missing = set(name for name in exports if name not in "\n".join(texts))
    assert not missing, (lang, missing)

private = re.compile(r"(?i)(?<![a-z0-9])(?:w12|w4|n04)(?!\d)|_validation/|cluster-alkemie|gpu05|\d+\.mu01|/(?:Users|home)/[^/\s]+/|/data/home/")
for source in subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard", "--",
                                      "docs", "examples", "legacy", "README.md"], text=True).splitlines():
    path = Path(source)
    if path.is_file() and path.suffix in {".md", ".py", ".toml", ".json", ".pbs", ".sh", ".inp"}:
        assert not private.search(source + "\n" + path.read_text()), source
        if path.suffix == ".py":
            ast.parse(path.read_text(), filename=source)

ids = {}
links = []
for page in site.rglob("*.html"):
    if page.name == "404.html":
        continue
    soup = BeautifulSoup(page.read_text(), "html.parser")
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

scripts = sorted((docs / "examples").glob("*.py"))
assert 5 <= len(scripts) <= 6
with TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    if package == "tdekit":
        shutil.copytree("examples", root / "examples")
    shutil.copytree(docs / "examples", root / "docs/examples")
    for script in scripts:
        print(script, flush=True)
        subprocess.run([sys.executable, str(script)], cwd=root, check=True,
                       env=dict(os.environ, MPLBACKEND="Agg"))
