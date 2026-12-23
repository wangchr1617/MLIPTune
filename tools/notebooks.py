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


def _script_header(slug, install, lang):
    if lang == "zh":
        note = (
            f"# 运行前安装依赖：\n"
            f"#   {install}\n"
            f"# 运行后会在当前目录自动保存 {slug}.png（多图时依次编号），\n"
            f"# 若环境支持图形界面，仍会弹出交互式图窗。"
        )
    else:
        note = (
            f"# Install dependencies before running:\n"
            f"#   {install}\n"
            f"# Running this script saves {slug}.png (and numbered files for extra figures)\n"
            f"# in the current directory while still opening interactive plot windows."
        )
    return "\n".join([
        note,
        "import sys as _sys",
        "import matplotlib.pyplot as _plt",
        "",
        "_orig_show = _plt.show",
        "_saved_figure_ids = set()",
        "_saved_figure_count = 0",
        "",
        "",
        "def _save_and_show(*args, **kwargs):",
        "    global _saved_figure_count",
        "    for _num in _plt.get_fignums():",
        "        _fig = _plt.figure(_num)",
        "        if id(_fig) in _saved_figure_ids:",
        "            continue",
        "        _saved_figure_ids.add(id(_fig))",
        "        _saved_figure_count += 1",
        f'        _stem = "{slug}" if _saved_figure_count == 1 else f"{slug}-{{_saved_figure_count}}"',
        '        _fig.savefig(f"{_stem}.png", dpi=max(int(round(_fig.dpi)), 200), bbox_inches="tight")',
        '        print(f"Saved {_stem}.png", file=_sys.stderr)',
        "    return _orig_show(*args, **kwargs)",
        "",
        "",
        "_plt.show = _save_and_show",
    ])


def render(book, slug, root, lang):
    cells = [c for c in book.cells if c.metadata.get("lang", lang) == lang]
    title = cells[0].source.splitlines()[0]
    assert title.startswith("# "), slug
    tutorial = book.metadata.get("tutorial", {})
    install = tutorial.get("install", "").strip()
    assert install, f"missing metadata.tutorial.install in {slug}"
    install_note = tutorial.get(f"note_{lang}", "").strip()
    install_block = f"```sh\n{install}\n```"
    label = "下载" if lang == "zh" else "Download"
    intro_body = cells[0].source[len(title):].strip()
    parts = [title, " ".join(
        f"[{label} .{ext}](notebooks/{lang}/{slug}.{ext})" + "{ .md-button download }"
        for ext in ["ipynb", "py"])]
    if install_note:
        parts.append(install_note)
    parts.append(install_block)
    if intro_body:
        parts.append(intro_body)
    output = root / "notebooks" / lang
    output.mkdir(exist_ok=True)
    localized = nbformat.v4.new_notebook(cells=copy.deepcopy(cells))
    localized.metadata.kernelspec = dict(name="python3", language="python", display_name="Python 3")
    script = []
    figures = 0
    for idx, cell in enumerate(localized.cells):
        if cell.cell_type == "markdown":
            cell.source = re.sub(r" \{#[\w-]+\}$", "", cell.source, flags=re.M)
            if idx == 0:
                addition = f"\n\n{install_note}\n\n{install_block}" if install_note else f"\n\n{install_block}"
                cell.source = cell.source.rstrip() + addition
            script.append("\n".join("# " + line for line in cell.source.splitlines()))
            if idx == 0:
                script.append(_script_header(slug, install, lang))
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
