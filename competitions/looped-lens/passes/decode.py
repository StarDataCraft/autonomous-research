"""Offline readout of a single Inkling visit. Does not run the base model."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
from safetensors.torch import load_file,save_file
from lens import adapt

ROOT=Path(__file__).resolve().parent


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path,help='Safetensors containing h and z (final RMSNorm of h)')
    parser.add_argument('output',type=Path,help='New safetensors file for the corrected head input')
    parser.add_argument('--visit',type=int,required=True,choices=[12,24,36])
    args=parser.parse_args()
    file=ROOT/'tuned.safetensors'
    if sha256(file.read_bytes()).hexdigest()!=json.loads((ROOT/'selection.json').read_text())['tuned']:
        raise ValueError('Weight digest mismatch')
    x=load_file(str(args.input))
    if set(x)!={'h','z'} or x['h'].ndim not in [1,2] or x['h'].numel()==0:
        raise ValueError('Provide h and z with shape [2304] or [N,2304]')
    z=adapt(x['h'],x['z'],load_file(str(file)),args.visit)
    if args.output.exists():
        raise FileExistsError('Choose an unused output path')
    save_file({'corrected':z.contiguous()},str(args.output),metadata=dict(visit=str(args.visit)))


if __name__=='__main__':
    main()
