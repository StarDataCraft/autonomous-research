"""Controlled toy retrieval. No Inkling outputs, prompts or challenge scores."""
import torch
from torch.nn.functional import normalize
from submission.agreement import direction

torch.set_num_threads(1)
torch.manual_seed(128)
dim, vocab, batch = 128, 512, 1000
head = normalize(torch.randn(vocab,dim))
target = torch.randint(vocab,(batch,))
truth = head[target]
other = head[(target+1)%vocab]
x = truth + 0.38 * torch.randn(batch,dim)
noise = torch.randn(batch,3,dim)
print('Synthetic top-10 retrieval out of 1000, 512 random prototype vectors')
print('history                plain    fixed   gated')
for label,signal in [('same',truth),('unrelated',other),('opposite',-truth),
                     ('mixed',truth*0.5+other*0.5),('confound',truth*0.1+other)]:
    history = signal[:,None,:] + 0.20 * noise
    running = x
    if label=='confound':
        running = x+0.75*other
    blocks = torch.cat([torch.zeros(batch,1,dim),history],dim=1)
    fixed = running+0.5*running.norm(dim=-1,keepdim=True)*normalize(history,dim=-1).mean(1)
    gated = torch.stack([direction(h,b) for h,b in zip(running,blocks)])
    def hits(states):
        ids=(states@head.T).topk(10).indices
        return int((ids==target[:,None]).any(1).sum())
    print(f'{label:20s}',*(f'{hits(t):7d}' for t in [running,fixed,gated]))
