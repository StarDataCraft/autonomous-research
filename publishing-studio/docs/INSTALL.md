# Scientific Publishing Studio

A local tool that imports a technical manuscript, checks its mathematics, code, claims, terms and figures, manages a Chinese-to-Japanese edition with named human approval, and exports DOCX, LaTeX, PDF and Markdown. It needs no paid API and no network while it runs.

## Install

System packages (Ubuntu/Debian): `pandoc texlive-luatex texlive-lang-japanese texlive-latex-extra fonts-noto-cjk librsvg2-bin poppler-utils bubblewrap libreoffice-writer libreoffice-math`

    pip install -e ".[test]"
    pytest

Optional, to execute the listings of the sample: a separate environment with `torch torchvision diffusers tensorflow tensorflow-probability tf-keras matplotlib imageio ipython scipy pillow`. Point `code.python` in `studio.yaml` at its interpreter.

## Try the sample

    bash sample/build.sh                    # build the sample first, then: sps -p sample/project serve
    sps -p sample/project findings --min high
    rm -rf sample/project && SPS_CODE_PYTHON=/path/to/env/bin/python sample/build.sh   # rebuild from sources

Without `SPS_CODE_PYTHON` the listings are reported as `not_executed`.

## Documents

- `USER_GUIDE.md`: your own manuscript, approval, publisher profiles, Word and MathType
- `ARCHITECTURE.md`: modules, data model, status vocabulary, security
- `EVALUATION.md`: what was measured, results, false alarms
- `LIMITATIONS_AND_ROADMAP.md`
- `EXECUTIVE_SUMMARY_ZH.md`: 中文摘要

The studio's code is MIT licensed. The sample texts and images are third-party works under Apache-2.0; see `NOTICE`.
