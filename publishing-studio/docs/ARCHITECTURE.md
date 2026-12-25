# Architecture

| Module | Role |
|---|---|
| `ingest.py` | Any format to a pandoc AST plus an element index (ID, kind, section, label, AST path); numbering; provenance |
| `store.py` | SQLite. Versions, elements, changes, term and finding decisions are append-only (enforced by triggers) |
| `latexmath.py`, `mathaudit.py` | LaTeX parser and evaluator; derivation, index, shape, notation and symbol checks; SymPy rule packs |
| `codeaudit.py`, `data/cellrunner.py` | Static checks; execution in a bubblewrap sandbox; comparison with printed output |
| `claims.py` | Claim extraction, bibliography and citation audit, evidence ledger |
| `terms.py` | zh/ja/en term database, longest-match usage, consistency, pair checks |
| `figures.py` | Figure and table audit, asset inventory, rights checklist |
| `japanese.py` | Drafting adapters, source/target integrity, Japanese lint |
| `review.py`, `pipeline.py` | Six reviewers, prioritisation, orchestration |
| `export.py` | Numbering, references, DOCX/LaTeX/PDF/Markdown, validation by re-reading |
| `proof.py` | Word revisions with comments, reading them back, red-ink PDF |
| `server.py`, `report.py`, `cli.py` | Review interface, HTML/CSV/JSON reports, commands |

**Identifiers.** `ch03.para.0071` is minted at first import. A re-import aligns old and new elements by content, then by similarity, so IDs survive edits; new passages get new numbers.

**Strength of a result.** Every check has a `method`: `symbolic` (SymPy), `numeric` (random instances: evidence, not proof), `structural` (index, shape, delimiter rules), `heuristic` (needs a person). Input outside the parser's scope is `not_checked`. A step fails as `contradicted` only if both sides use the same underlying quantities; otherwise it is `inconclusive`.

**Code status.** `passed` (printed output matched), `passed_no_expected_output`, `passed_with_substitution` (some input, such as a dataset, was replaced; the mark follows derived variables), `output_differs`, `failed`, `timeout`, `not_executed`.

**Approval.** Automation can only propose. `accept` and term approval require a named person. The name is recorded, not authenticated.

**Security.** Listings run without network, home directory or write access to the system, with time limits. This protects against accidents and ordinary misuse; use a virtual machine for hostile code. The review server listens on 127.0.0.1, checks the Host header and needs a per-session token to write.

**Checkpoints.** All state is in `studio.db` and the project files; any command can be re-run after an interruption.
