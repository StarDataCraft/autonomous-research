// Exercise the same dependency-free scorer as the browser.
const fs=require('fs'),assert=require('node:assert/strict')
const analyze=new Function(fs.readFileSync('index.html','utf8').split('<script>')[1].split('</script>')[0]+';return analyze')()
const test=x=>analyze('fold,y,a,b\n'+x)
const external=x=>analyze('fold,y,a,b,w\n'+x)
let count=0
function check(name, assertion){
 try { assertion(); count++ } catch (error) { console.error(name); throw error }
}
check('symmetric',()=>assert.equal(test('1,0,-1,1\n2,0,-1,1').scores.blend,0))
check('identical',()=>assert.equal(test('1,0,1,1\n2,0,1,1').fullWeightA,.5))
check('exclude current fold',()=>assert.equal(test('1,0,0,1\n2,0,1,0').scores.blend,1))
check('clip 1',()=>assert.equal(test('1,0,1,2\n2,0,1,2').fullWeightA,1))
check('clip 0',()=>assert.equal(test('1,0,2,1\n2,0,2,1').fullWeightA,0))
for(const x of ['1,0,0,0','1,,0,1\n2,1,1,1','1,NaN,1,2\n2,0,1,1','1,2,1,1,0\n2,0,1,1','1,1e310,0,0\n2,0,0,0'])
 check('reject malformed row '+x,()=>assert.throws(()=>test(x)))
for(const x of ['0,1,0,0,1.1\n1,1,0,0,0','1,1,0,0,-0.1\n0,1,0,0,0','0,1,0,0,0\n0,1,0,0,1\n1,1,0,0,0','0,1,0,0,\n1,1,0,0,0'])
 check('reject invalid weights '+x,()=>assert.throws(()=>external(x)))
const s='fold,y,a,b,w\n3,2,2,1,0\n1,3,0,3,1\n3,1,1,0,0'
const r=analyze(s)
check('supplied weights used verbatim',()=>assert.equal(r.scores.blend,Math.sqrt(11/3)))
check('no all-row refit',()=>assert.equal(r.fullWeightA,null))
check('export order and signs',()=>assert.equal(analyze(s,true),'fold,y,a,b,w,prediction,residual\n3,2,2,1,0,1,1\n1,3,0,3,1,0,3\n3,1,1,0,0,0,1\n'))
check('same baseline across folds',()=>assert.equal(r.baseline,'B'))
check('BOM and CRLF',()=>assert.deepEqual(analyze('\ufeff'+s.replaceAll('\n','\r\n')),r))
check('trim spaces',()=>assert.deepEqual(analyze(s.replaceAll(',',', ')),r))
check('no partial header',()=>assert.throws(()=>analyze(s.replace('fold','fo ld'))))
check('scores on five outer yacht folds match Python',()=>{
 const scores=analyze(fs.readFileSync('study/yacht.csv','utf8')).scores
 const py=fs.readFileSync('study/scores.csv','utf8').split('\n').find(l=>l.startsWith('yacht,group,7,')).split(',').slice(5,9)
 Object.values(scores).forEach((v,i)=>assert(Math.abs(v-Number(py[i]))<1e-10))
})
if(process.argv[2]) console.log(JSON.stringify(analyze(fs.readFileSync(process.argv[2],'utf8'))))
else console.log(count+' scorer checks passed')
