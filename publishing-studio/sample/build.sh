#!/usr/bin/env bash
# Rebuilds the sample project from its sources. Usage: ./build.sh [target-dir]
# Set SPS_CODE_PYTHON to the interpreter of an environment with torch, tensorflow, diffusers (optional).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; dst="${1:-$here/project}"
[ -e "$dst" ] && { echo "$dst exists; remove it or choose another directory"; exit 1; }
mkdir -p "$dst"; cp -r "$here"/{assets,fixtures,assets.yaml,evidence.yaml,terms.yaml,studio.yaml} "$dst"/
sed -i "s#python: \"\"#python: \"${SPS_CODE_PYTHON:-}\"#" "$dst/studio.yaml"
sps -p "$dst" import "$here/manuscript/01-softmax.md" --id ch01 --license Apache-2.0 --url https://github.com/d2l-ai/d2l-zh
sps -p "$dst" import "$here/manuscript/02-vae.ipynb" --id ch02 --license Apache-2.0 --url https://github.com/tensorflow/docs-l10n
sps -p "$dst" import "$here/manuscript/03-diffusion.ipynb" --id ch03 --license Apache-2.0 --url https://github.com/darcula1993/diffusion-models-class-CN
sps -p "$dst" terms load "$here/terms.yaml" > /dev/null
sps -p "$dst" translate --adapter file --file "$here/drafts/ch02-ja.txt"
sps -p "$dst" translate --adapter file --file "$here/drafts/ch03-ja.txt"
sps -p "$dst" audit
sps -p "$dst" export --lang ja --chapters ch02,ch03 --draft --name generative-models-ja
sps -p "$dst" export --lang zh --name generative-models-zh --formats docx,latex,pdf,md
sps -p "$dst" proof --load "$here/drafts/source-corrections-zh.txt"
sps -p "$dst" report
