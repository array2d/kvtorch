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

The header uses [KVLang's walking KVSpace mark](https://github.com/array2d/kvlang/blob/master/site/public/img/kvspace-walk.gif)
under its [MIT license](assets/KVLang-LICENSE.txt). The favicon and reduced-motion header use
[the static mark from deepx-infer](https://array2d.github.io/deepx-infer/kvspace.svg).


The [paper](../docs/adoption.md) opens with the title, abstract and keywords. The build uses the numbered heading of each Markdown file for chapter order and navigation. The [appendix](../docs/start.md#rebuild-the-paper-figures) gives the dependencies for `make figures`. Rebuild the figures when a TikZ source changes and commit the matching SVG files.
