const fs=require('node:fs')
const html=fs.readFileSync('template.html','utf8').replace('/* ENGINE */',()=>fs.readFileSync('engine.js','utf8'))
if(process.argv.includes('--check')) require('assert/strict').equal(fs.readFileSync('index.html','utf8'),html)
else fs.writeFileSync('index.html',html)
