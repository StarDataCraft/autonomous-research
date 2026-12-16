// Reproducible randomized cross-check against an independent implementation.
const fs=require('fs'), assert=require('node:assert/strict')
const source=fs.readFileSync('index.html','utf8').split('<script>')[1].split('</script>')[0]
const analyze=new Function(source+';return analyze')()
let state=5173; function rand(){state=(Math.imul(state,1664525)+1013904223)>>>0; return state/4294967296}
const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-10, `${a} != ${b}`)
for(let trial=0;trial<120;trial++){
 const n=8+Math.floor(rand()*28), rows=[]
 for(let i=0;i<n;i++) rows.push([i<3?i:Math.floor(rand()*3),...Array.from({length:3},()=>Math.round((rand()*20-10)*100)/100)])
 const input='fold,y,a,b\n'+rows.map(r=>r.join(',')).join('\n')
 const got=analyze(input), loss=[0,0,0,0]
 for(const [fold,y,a,b] of rows){
   let num=0,den=0
   for(const [f,Y,A,B] of rows) if(f!==fold){num+=(Y-B)*(A-B);den+=(A-B)**2}
   let w=den?Math.max(0,Math.min(1,num/den)):0.5
   const pred=[a,b,(a+b)/2,w*a+(1-w)*b]
   pred.forEach((v,k)=>loss[k]+=(y-v)**2)
 }
 Object.values(got.scores).forEach((v,k)=>near(v,Math.sqrt(loss[k]/n)))
 const reordered=analyze('fold,y,a,b\n'+rows.slice().reverse().map(r=>r.join(',')).join('\n'))
 Object.keys(got.scores).forEach(k=>near(got.scores[k],reordered.scores[k]))
}
console.log('120 seeded cases: independent pooled RMSE and row-permutation checks passed')
// Supplied weights: evaluate each row directly, preserving fold-level weights.
for(let trial=0;trial<120;trial++){
 const n=8+Math.floor(rand()*28), weights=[rand(),rand(),rand()], rows=[]
 for(let i=0;i<n;i++){
  const f=i<3?i:Math.floor(rand()*3)
  rows.push([f,...Array.from({length:3},()=>Math.round((rand()*20-10)*100)/100),weights[f]])
 }
 const got=analyze('fold,y,a,b,w\n'+rows.map(r=>r.join(',')).join('\n'))
 const mse=rows.reduce((s,[f,y,a,b,w])=>s+(y-(w*a+(1-w)*b))**2,0)/n
 near(got.scores.blend,Math.sqrt(mse))
 assert.equal(got.fullWeightA,null)
}
console.log('120 seeded supplied-weight cases: independent RMSE and no global refit passed')
