# User guide

## Your own manuscript

    sps -p mybook init --title "书名"
    sps -p mybook import /path/to/manuscript --license "All rights reserved"
    sps -p mybook terms load terms.yaml
    sps -p mybook audit --no-code          # drop --no-code once an execution environment is configured
    sps -p mybook report

- Accepted: `.md .docx .tex .txt .ipynb`, or a directory (alphabetical order, or the order in `book.yaml`: `chapters: [a.md, b.docx]`).
- The file you import is copied to `originals/<hash>/` as read-only and never changed. Import again after an edit: unchanged and lightly edited passages keep their IDs, and drafts of changed passages are flagged as stale.
- Nothing is uploaded. The project is one directory; back it up or encrypt it like the manuscript. Do not put it in a public repository.

## Japanese edition

Drafts enter through an adapter: `file` (text prepared by a translator or an AI session, format in `sample/drafts`), `command` (any local program), or `local-http` (an OpenAI-compatible model server on this machine; other hosts are refused). With no adapter the workflow, terminology and checks still work. The studio does not translate by itself.

    sps -p mybook translate --file drafts/ch01-ja.txt
    sps -p mybook serve

In the interface enter your name, then accept, revise, reject or defer each passage. "Corrections and queries" shows only the passages where the draft departs from the source. The same decisions are available as `sps change accept CH-0012 --by "Name"`. `sps terms approve elbo --ja 証拠下界 --by "Name"` fixes a term for all chapters.

`sps export --lang ja` refuses until every passage is accepted. `--draft` exports anyway and prints the approval count on the first page.

## Proofs: show the corrections, decide in Word

    sps -p mybook proof --load corrections.txt          # same file format as Japanese drafts, applied to the source text
    sps -p mybook proof --read returned.docx --by "Name"

`output/proof/proof-zh.docx` holds real Word revisions, each with a comment giving the reason and the evidence. The editor accepts, rejects or rewords in **Microsoft Word** and returns the file; `--read` records accepted and rejected passages under the editor's name. Reworded passages and answers to queries are listed for you to enter with `sps change revise`. Anything still marked stays undecided. Edit in Word, not LibreOffice, which drops the revision marks on formulas.

`output/proof/proof-zh.pdf` is the red-ink version for reading or printing: affected pages only, notes in the margin, a list of changes in front. Accepted corrections enter the next export of the source edition; the imported manuscript stays untouched.

## Checking claims against sources

Record what you read in `evidence.yaml` (see `sample/evidence.yaml`): URL, title, how much was read, and a verdict for a phrase of the manuscript. Without such a record a cited claim stays `unable_to_verify` or `requires_review`.

## Publisher profiles

Copy `src/sps/data/profiles/jp-book.yaml` to `mybook/profiles/<name>.yaml`, set `profile: <name>` in `studio.yaml`, and adapt page size, fonts, register (`dearu`/`desumasu`), punctuation, minimum dpi, numbering wording and formats. The two profiles supplied are examples, not any publisher's official rules.

## Word equations and MathType

The DOCX contains **editable Word equations (OMML)**. It contains **no MathType objects**; the studio cannot create them. If the publisher requires MathType:

1. Open the DOCX in Word on a computer with MathType 7. Work on a copy.
2. Use MathType tab > Convert Equations, from "Word 2007 and later (OMML) equations" to "MathType equations (OLE objects)".
3. Compare each equation with `equations.csv` (every formula in reading order: section, number, LaTeX, MathML) and tick the two empty columns. The vendor documents that some symbols can go missing in this conversion.
4. For an equation that fails, paste its LaTeX or MathML from the CSV into MathType.

Update the table of contents in Word after opening (right-click > Update Field).
