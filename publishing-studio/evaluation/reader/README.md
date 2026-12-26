# Which free model reads the draft?

Two sets of short Chinese passages written for this project: faulty ones (a false statement, a contradiction, a leap in the argument, a clumsy sentence) and correct ones. A remark counts only if the words it quotes occur in the passage; the page drops all others. "Found" means a located remark on a faulty passage. The remarks were read by Claude, not by an independent editor, and the sets are far too small for fine rankings.

| Model (4-bit) | Prompt | Set | Faulty passages found | Correct passages accused |
|---|---|---|---|---|
| Qwen3.5-4B | first | first, 12 + 8 | 11/12 | 8/8 |
| Qwen3.5-4B | final | first, 12 + 8 | 8/12 | 0/8 |
| Qwen3.5-4B | final | held out, 8 + 8 | 7/8 | 1/8 |
| Gemma 4 E2B | final | first, 12 + 8 | 7/12 | 1/8 |
| Gemma 4 E2B | final | held out, 8 + 8 | 8/8 | 3/8 |
| Qwen3.5-2B | final | held out, 8 + 8 | 3/8 | 2/8 |

The prompt was rewritten after the first run because the model accused almost every correct passage. The second set was written after that and never used for tuning. The page uses Qwen3.5-4B with the final prompt.

Not tested: Gemini (no key was available, only simulated replies), the 4B model on a real graphics chip, English drafts. The scores come from llama.cpp with GGUF weights; the page runs the ONNX conversion of the same model. The page's download and generation path was run in Chrome with the 0.8B sibling on an emulated graphics chip.

`python run.py MODEL.gguf [passages_held_out.json]` repeats a run (set `SRV` to a llama-server binary).
