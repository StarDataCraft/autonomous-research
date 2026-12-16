// Accept a group table on standard input and print the per-row assignment.
const {audit} = require('./engine.js')
console.log(JSON.stringify(audit(require('fs').readFileSync(0,'utf8'))))
