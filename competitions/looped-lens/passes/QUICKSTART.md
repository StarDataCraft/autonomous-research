# Loop Pass Lab

Open report.html in a browser. The Chinese report is self-contained and needs no network or Python. Its interactive charts compare three passes, eight retrieval subsets and two factual benchmarks.

The optional CPU decoder requires Python 3.12, torch 2.14.1 and safetensors 0.8.0. Supply your own Inkling 2 Mini state in a safetensors file. Use two floating tensors with shape [2304] or [N,2304]. The key h holds the incoming partial block state at the last token of the prompt. The key z holds the frozen final RMSNorm applied to that same h. Valid visits are 12, 24 and 36. All rows in a file must use the same visit.

```sh
python -B decode.py input.safetensors output.safetensors --visit 12
```

Feed the corrected tensor to the matching frozen output head. No model weights from Thinking Machines are included. These experimental maps predict a final distribution and performed worse on intermediate retrieval than the lexical baseline. There is no official score.

[Research paper, source data references, full code and checks](https://github.com/StarDataCraft/autonomous-research/tree/main/competitions/looped-lens/passes)
