"""Re-run one stored experiment and compare its final state with results/runs.csv.
python experiments/verify.py main ALL 5     (experiment, condition, seed; about 40 seconds)"""
import csv, json, os, sys
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); sys.path[:0]=[ROOT,os.path.dirname(os.path.abspath(__file__))]
from emlab.engine import Config; from emlab.record import record; from conditions import *
kind,cond,seed=sys.argv[1],sys.argv[2],int(sys.argv[3]); cfg={**MAIN,**COOP,**FOLLOW,**MEMORY}[cond]
row=[r for r in csv.DictReader(open(ROOT+"/results/runs.csv")) if (r["experiment"],r["condition"],int(r["seed"]))==(kind,cond,seed)][0]
h=json.loads(str(record(Config(**cfg),seed,int(row["steps_or_evaluations"]))["meta"]))["hash"]
print("identical" if str(h)==row["final_state_hash"] else f"DIFFERENT: {h} vs {row['final_state_hash']}"); sys.exit(str(h)!=row["final_state_hash"])
