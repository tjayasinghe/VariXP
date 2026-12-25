"""Settings of the documentation. Build it with: sphinx-build -W docs docs/_build/html"""

from datetime import UTC, datetime
from pathlib import Path

from docutils import nodes
from sphinx.transforms import SphinxTransform

import varixp

project = "VariXP"
author = "Tharindu Jayasinghe"
copyright = f"{datetime.now(UTC).year}, {author}"
version = release = varixp.__version__

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
]
exclude_patterns = ["_build"]
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}

myst_enable_extensions = ["attrs_block", "attrs_inline", "colon_fence", "deflist", "dollarmath"]
myst_heading_anchors = 3

autodoc_member_order = "bysource"
autodoc_typehints = "none"
autodoc_default_options = {"members": True}
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
    "astropy": ("https://docs.astropy.org/en/stable", None),
}

html_theme = "furo"
html_title = "VariXP"
html_favicon = "assets/icon.svg"
html_static_path = ["_static", "assets"]
html_extra_path = ["extra"]  # pages of their own, copied as they are
html_css_files = ["varixp.css"]
html_show_sphinx = False
html_theme_options = {
    "light_logo": "logo-light.svg",
    "dark_logo": "logo-dark.svg",
    "sidebar_hide_name": True,
    "source_repository": "https://github.com/tjayasinghe/VariXP/",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {
        "color-brand-primary": "#1c64b8",
        "color-brand-content": "#1c64b8",
        "color-brand-visited": "#1c64b8",
    },
    "dark_css_variables": {
        "color-brand-primary": "#6db1f7",
        "color-brand-content": "#6db1f7",
        "color-brand-visited": "#6db1f7",
        "color-background-primary": "#0d1117",
        "color-background-secondary": "#11161d",
    },
}
copybutton_exclude = ".linenos, .gp, .go"


class DarkPictures(SphinxTransform):
    """Show ``name_dark.webp`` instead of ``name.webp`` on dark pages, where there is one."""

    default_priority = 100

    def apply(self):
        folder = Path(self.env.doc2path(self.env.docname)).parent
        for image in list(self.document.findall(nodes.image)):
            dark = image["uri"].replace(".webp", "_dark.webp")
            if dark != image["uri"] and (folder / dark).is_file():
                twin = image.deepcopy()
                twin["uri"] = dark
                image["classes"].append("only-light")
                twin["classes"].append("only-dark")
                image.parent.insert(image.parent.index(image) + 1, twin)


def setup(app):
    app.add_transform(DarkPictures)
