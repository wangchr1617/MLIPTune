"""Execute each bilingual notebook once, then build both locales from its cells."""
import base64
import copy
import html
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import nbformat
from mkdocs.plugins import event_priority
from nbclient import NotebookClient


def render(book, slug, root, lang):
    cells = [c for c in book.cells if c.metadata.get("lang", lang) == lang]
    title = cells[0].source.splitlines()[0]
    assert title.startswith("# "), slug
    label = "下载" if lang == "zh" else "Download"
    parts = [title, " ".join(
        f"[{label} .{ext}](notebooks/{lang}/{slug}.{ext})" + "{ .md-button download }"
        for ext in ["ipynb", "py"]), cells[0].source[len(title):].strip()]
    output = root / "notebooks" / lang
    output.mkdir(exist_ok=True)
    localized = nbformat.v4.new_notebook(cells=copy.deepcopy(cells))
    localized.metadata.kernelspec = dict(name="python3", language="python", display_name="Python 3")
    script = []
    figures = 0
    for cell in localized.cells:
        if cell.cell_type == "markdown":
            cell.source = re.sub(r" \{#[\w-]+\}$", "", cell.source, flags=re.M)
            script.append("\n".join("# " + line for line in cell.source.splitlines()))
        else:
            script.append(cell.source.rstrip())
            cell.metadata.pop("execution", None)
    nbformat.write(localized, output / f"{slug}.ipynb")
    (output / f"{slug}.py").write_text("\n\n".join(script) + "\n", encoding="utf-8")
    for cell in cells[1:]:
        if cell.cell_type == "markdown":
            parts.append(cell.source)
            continue
        number = cell.execution_count
        assert number is not None and cell.cell_type == "code"
        parts.extend([f'<div class="nb-input">[{number}]</div>',
                      f"```python\n{cell.source.rstrip()}\n```"])
        for result in cell.outputs:
            data = result.get("data", {})
            if "image/png" in data:
                figures += 1
                stem = slug if figures == 1 else f"{slug}-{figures}"
                image = root / "examples" / f"{stem}.png"
                image.parent.mkdir(exist_ok=True)
                image.write_bytes(base64.b64decode(data["image/png"]))
                parts.append(f"![{title[2:]}](examples/{stem}.png)" + "{ .plot }")
            else:
                text = result.get("text", data.get("text/plain", "")).rstrip()
                if text:
                    parts.append(f'<pre class="nb-output">{html.escape(text)}</pre>')
    page = slug + (".zh.md" if lang == "zh" else ".md")
    (root / page).write_text("\n\n".join(parts) + "\n", encoding="utf-8")


# The i18n plugin builds a second locale recursively. Keep the same staging
# directory for both passes, without writing any generated files into docs/.
_stage = None


@event_priority(100)
def on_config(config):
    global _stage
    if _stage and Path(config.docs_dir) == Path(_stage.name):
        return config
    _stage = TemporaryDirectory(prefix="tutorials-")
    root = Path(_stage.name)
    shutil.copytree(config.docs_dir, root, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(".ipynb_checkpoints", "__pycache__"))
    for source in sorted((root / "notebooks").glob("*.ipynb")):
        print(f"Executing {source.name}", flush=True)
        book = nbformat.read(source, as_version=4)
        nbformat.validate(book)
        with TemporaryDirectory() as cwd:
            env = dict(os.environ, MPLBACKEND="module://matplotlib_inline.backend_inline",
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
            NotebookClient(book, kernel_name="python3", timeout=120, record_timing=False,
                           extra_arguments=["--InlineBackend.figure_formats=retina"],
                           allow_errors=False).execute(cwd=cwd, env=env)
        for lang in ("en", "zh"):
            render(book, source.stem, root, lang)
        # Retain previously shared script and figure URLs.
        source.unlink()  # Staging copy only. Publish localized notebooks above.
        shutil.copyfile(root / "notebooks/en" / f"{source.stem}.py",
                        root / "examples" / f"{source.stem}.py")
    for ext in ("png", "py"):
        shutil.copyfile(root / "examples" / f"export_check.{ext}", root / "examples" / f"parity.{ext}")
    config.docs_dir = str(root)
    return config
