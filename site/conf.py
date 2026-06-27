project   = "SNNV"
copyright = "2026, SNNV authors"
author    = "SNNV authors"
release   = "0.1"

extensions = [
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx_design",
    "myst_parser",
]

# Define the semantic-brackets macros MathJax does not ship by default
# (used as the "denotation" brackets in the method page, e.g. [[ Theta ]]).
mathjax3_config = {
    "tex": {
        "macros": {
            "llbracket": "[\\![",
            "rrbracket": "]\\!]",
        }
    }
}

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "substitution",
    "tasklist",
    "smartquotes",
]
suppress_warnings = ["myst.header"]

templates_path   = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "README.md"]

html_theme       = "furo"
html_title       = "SNNV"
html_static_path = ["_static"]
html_css_files   = ["custom.css"]

html_theme_options = {
    "sidebar_hide_name": False,
    "navigation_with_keys": True,
    "light_css_variables": {
        "color-brand-primary":        "#5e35b1",
        "color-brand-content":        "#5e35b1",
        "color-admonition-background": "#ede7f6",
    },
    "dark_css_variables": {
        "color-brand-primary": "#b39ddb",
        "color-brand-content": "#b39ddb",
    },
}
