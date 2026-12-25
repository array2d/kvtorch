# kvtorch site

Static site for GitHub Pages. The build discovers every directory under
`tutorial/` and every page under `docs/`, renders them with Python Markdown,
rewrites relative links to site paths, and copies referenced assets into
`site/public`.

```sh
python3 -m pip install markdown==3.9
python3 site/build.py
```

The output is published by `.github/workflows/pages.yml` to
<https://array2d.github.io/kvtorch/>. The workflow triggers on changes to
`README.md`, `docs/`, `tutorial/`, `kvtorch/*.py`, or `site/`.
