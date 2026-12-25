#!/usr/bin/env bash
# Fetches the public evaluation texts at pinned commits. They are not redistributed with this project.
set -euo pipefail
d="${1:-corpus}"; mkdir -p "$d"
get() { [ -d "$d/.$1" ] || git clone -q --filter=blob:none --no-checkout "https://github.com/$2" "$d/.$1"; }
get zh d2l-ai/d2l-zh; get ja d2l-ai/d2l-ja; get tf tensorflow/docs-l10n; get oi OpenIntroStat/openintro-statistics
show() { mkdir -p "$(dirname "$d/$4")"; git -C "$d/.$1" show "$2:$3" > "$d/$4"; }
ZH=e6b18ccea71451a55fcd861d7b96fddf2587b09a; JA=f84fb229198b49f2dc532ca72ce72b5611a124cb; TF=9da1c78b4951edeee3b8a44a64a599915f65572c; OI=fee25091fb24e89c36296fd67c48c1fcf7a93b6e
for f in $(git -C "$d/.zh" ls-tree -r --name-only $ZH | grep -E '^chapter_[a-z-]+/[a-z0-9-]+\.md$' | grep -vE '_origin|chapter_(preface|installation|references|notation)'); do show zh $ZH "$f" "d2l-zh/${f//\//__}"; done
show ja $JA chapter_generative-adversarial-networks/gan.md d2l-ja/gan.md
for n in autoencoder dcgan pix2pix cyclegan adversarial_fgsm; do show tf $TF site/zh-cn/tutorials/generative/$n.ipynb tf-zh/$n.ipynb; done
for n in ch_distributions/TeX/normal_distribution ch_probability/TeX/defining_probability; do show oi $OI $n.tex openintro/$(basename $n).tex; done
find "$d" -type f -not -path '*/.*' | wc -l
