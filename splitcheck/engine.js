// The downloadable HTML embeds this file verbatim. The engine is also usable from Node.
'use strict'
function parseGroups(input) {
  const data = input.trim().split(/\r?\n/)
  const header = data.shift()
  if (!/^fold[,\t]group$/.test(header)) throw Error('表头须为 fold,group，支持逗号或制表符分隔。')
  if (!data.length || data.length > 250000) throw Error('请提供 1 到 250000 行数据。')
  const sep = header[4]
  const folds = new Set(), groups = new Map()
  const rows = data.map((line, i) => {
    const cols = line.split(sep).map(x => x.trim())
    const [label, id] = cols
    if (cols.length !== 2 || !/^(0|[1-9]\d{0,8})$/.test(label) ||
        !id || /["\u0000-\u001f]/.test(id)) {
      throw Error('请检查第 '+(i+2)+' 行。折号用非负整数，组名不能为空、不能含引号或分隔符。')
    }
    const fold = Number(label)
    folds.add(fold)
    if (folds.size>100) throw Error('最多支持 100 折。')
    if (!groups.has(id)) groups.set(id, {first:i, count:0, folds:new Set()})
    const group = groups.get(id)
    group.count++
    group.folds.add(fold)
    return {fold,group}
  })
  if (folds.size<2) throw Error('至少需要两个不同折号。')
  return {rows,groups:[...groups.values()],folds:[...folds].sort((a,b)=>a-b)}
}

function audit(input) {
  const {rows,groups,folds} = parseGroups(input)
  const stats = new Map(folds.map(fold => [fold,{fold,n:0,exposed:0,after:0}]))
  const shared = groups.filter(g => g.folds.size>1)
  const possible = groups.length >= folds.length
  const exposed = shared.reduce((s,g)=>s+g.count,0)
  // Longest processing time first. Tie-break by first source row and numeric fold.
  const ordered = [...groups].sort((a,b)=>b.count-a.count || a.first-b.first)
  if (possible) {
    const bins=[...stats.values()]
    for (const g of ordered) {
      let best=bins[0]
      for (let i=1;i<bins.length;i++) if (bins[i].after < best.after) best=bins[i]
      best.after+=g.count
      g.target=best.fold
    }
  }
  const assignment=rows.map(({fold,group},i)=>{
    const hit=group.folds.size>1
    const info=stats.get(fold)
    info.n++
    if (hit) info.exposed++
    return [i+1,fold,Number(hit),possible?group.target:null]
  })
  const largest=ordered[0].count
  const lowerBound=Math.max(largest,Math.ceil(rows.length/folds.length))
  return {summary:{n:rows.length,k:folds.length,groups:groups.length,shared:shared.length,
          exposed,largest,lowerBound,possible,stats:[...stats.values()]},assignment}
}

function csv(result) {
  if (!result.summary.possible) throw Error('独立组数少于折数。')
  return 'row,original_fold,exposed,group_fold\n'+result.assignment.map(r=>r.join(',')).join('\n')+'\n'
}
if (typeof module !== 'undefined') module.exports={audit,csv}
