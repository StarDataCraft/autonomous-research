const {audit,csv}=require('./engine.js')
const assert=require('node:assert/strict')
const input='fold,group\n9,a\n3,a\n9,a\n9,b\n3,c\n9,c'
const result=audit(input)
assert.equal(result.summary.shared,2)
assert.equal(result.summary.exposed,5)
assert.equal(result.summary.stats[0].exposed,2)
assert.deepEqual(result.summary.stats.map(f=>f.after),[3,3])
assert.equal(csv(result).split('\n')[1],'1,9,1,3')
assert.deepEqual(audit(input.replace(/,/g,'\t')),result)
assert.equal(audit('fold,group\n0,001\n1,1').summary.exposed,0)
assert.equal(audit('fold,group\n0,__proto__\n1,__proto__').summary.possible,false)
assert.throws(()=>csv(audit('fold,group\n0,a\n1,a')))
for(const bad of ['fold,label\n0,a\n1,b','fold,group\n0,a','fold,group\n0,a\n1,','fold,group\n00,a\n1,b',
 'fold,group\n1.2,a\n2,c','fold,group\n1,"a"\n2,c','fold,group\n3,x,x\n4,y']) assert.throws(()=>audit(bad))
const untrusted='fold,group\n0,=1+1\n1,<script>'
assert(!csv(audit(untrusted)).includes('=1+1'))
assert(!JSON.stringify(audit(untrusted)).includes('<script>'))
let seed=1337
function random(n){
 seed=(Math.imul(1664525,seed)+1013904223)>>>0
 return Math.floor(seed/4294967296*n)
}
for(let i=0;i<500;i++) {
 const k=2+random(12), n=k+random(180)
 const g=1+random(60)
 const data=Array.from({length:n},(_,i)=>[i%k,random(g)])
 const run=rows=>audit('fold,group\n'+rows.map(x=>x.join(',')).join('\n'))
 const res=run(data)
 assert.deepEqual(res,run(data))
 const hits=data.map(([fold,id])=>Number(data.some(([f,x])=>x===id&&f!==fold)))
 assert.equal(res.summary.exposed,hits.reduce((a,b)=>a+b,0))
 assert.deepEqual(res.assignment.map(r=>r[2]),hits)
 if(!res.summary.possible) {assert(new Set(data.map(x=>x[1])).size<k);continue}
 const repaired=run(data.map((r,j)=>[res.assignment[j][3],r[1]]))
 assert.equal(repaired.summary.exposed,0)
 assert.equal(repaired.summary.k,k)
 assert.equal(res.summary.stats.reduce((s,f)=>s+f.after,0),n)
 assert.deepEqual(repaired.assignment.map(r=>r[3]),res.assignment.map(r=>r[3]))
}
console.log('18 fixed assertions + 500 deterministic randomized split checks passed')
