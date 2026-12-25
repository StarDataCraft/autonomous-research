"""The plain-language story, in Chinese and English, from one source. Numbers are read from results/, never typed into charts.
python web/story.py -> docs/story.zh.html, docs/story.en.html (inlined into the lab by web/build.py)"""
import json, os
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); o=json.load(open(R+"/results/summary.json")); COL=json.load(open(R+"/results/collapse.json"))
B,O,A,G,P="#338ced","#e76624","#00a888","#7d8f8a","#eb6263"
M=o["main"]; f=lambda d:[d["mean"],d["lo"],d["hi"]]; pc=lambda v:[x*100 for x in v]; m=lambda c,k:M[c]["metrics"][k]
def bars(rows,mx,unit="",ref=None,d=0):
    h='<div class="fb">'
    for l,v,c in rows:
        a,lo,hi=v if isinstance(v,list) else (v,None,None)
        h+=f'<span>{l}</span><div><i style="width:{a/mx*100:.1f}%;background:{c}"></i>'+(f'<u style="left:{lo/mx*100:.1f}%;width:{(hi-lo)/mx*100:.1f}%"></u>' if lo is not None else "")+(f'<s style="left:{ref/mx*100:.1f}%"></s>' if ref else "")+f'</div><em>{a:.{d}f}{unit}</em>'
    return h+"</div>"
def bug(x,y,c,r=9,dx=-1): return f'<g><line x1="{x}" y1="{y}" x2="{x+dx*r*1.9}" y2="{y}" stroke="{c}" stroke-width="{r*.55}" stroke-linecap="round"/><circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/></g>'
def svg(w,h,body,label): return f'<svg class="dia" viewBox="0 0 {w} {h}" role="img" aria-label="{label}">{body}</svg>'
def tx(x,y,s,a="middle",c="",z=15): return "".join(f'<text x="{x}" y="{y+i*z*1.3:.0f}" text-anchor="{a}" font-size="{z}" class="{c}">{l}</text>' for i,l in enumerate(s.split("|")))
def arrow(x1,y1,x2,y2,c="#a9c0b9"):
    import math; a=math.atan2(y2-y1,x2-x1); p=lambda t:f"{x2-9*math.cos(a+t):.1f},{y2-9*math.sin(a+t):.1f}"
    return f'<path d="M{x1},{y1}L{x2},{y2}M{p(.5)}L{x2},{y2}L{p(-.5)}" fill="none" stroke="{c}" stroke-width="2"/>'
def dish(x,y,r,bugs): return f'<circle cx="{x}" cy="{y}" r="{r}" fill="#061716" stroke="#24504b" stroke-width="2"/>'+"".join(bug(x+a*r,y+b*r,c,r*.12) for a,b,c in bugs)
PT=[(-.5,-.4),(.1,-.6),(.5,-.2),(-.2,.05),(-.6,.3),(.25,.35),(-.1,.62),(.62,.3)]
def life(L):
    b=""
    for i,(t,s) in enumerate(L["life"]):
        x=95+i*190; b+=f'<rect x="{x-82}" y="96" width="164" height="112" rx="12" fill="#123733"/>'+tx(x,122,t,c="hd",z=17)+tx(x,148,s,c="lo",z=14)
        if i<3: b+=arrow(x+84,152,x+106,152)
    b+=bug(95,55,B,15)+f'<rect x="125" y="40" width="26" height="26" rx="5" fill="{B}" opacity=".35"/>'
    b+="".join(f'<circle cx="{265+(k%3)*20}" cy="{45+(k//3)*20}" r="6" fill="{"#ffe28a" if k in (1,3) else "#24504b"}"/>' for k in range(6))
    b+=bug(465,55,B,15)+arrow(484,55,508,55,"#ffe28a")+bug(640,62,B,13)+bug(692,46,"#6fb0f5",11)
    return svg(760,220,b,L["life_alt"])
def contest(L):
    old=[(a,b,G) for a,b in PT]; new=[(a,b,O) for a,b in PT]; mix=[(a,b,O if i%2 else G) for i,(a,b) in enumerate(PT)]; end=[(a,b,G if i in (2,4) else O) for i,(a,b) in enumerate(PT)]
    b=dish(85,70,58,old)+dish(265,70,58,new)+tx(175,78,"+",z=26)+arrow(335,70,375,70)+dish(445,70,58,mix)+arrow(515,70,555,70)+dish(625,70,58,end)
    return svg(720,178,b+"".join(tx(x,150,t,c="lo",z=15) for x,t in zip((85,265,445,625),L["contest"])),L["contest_alt"])
def pump(L):
    b=tx(180,20,L["pump"][0],c="hd",z=16)+tx(560,20,L["pump"][1],c="hd",z=16)+f'<line x1="370" y1="8" x2="370" y2="172" stroke="#24504b"/>'
    b+=bug(60,90,B,16)+bug(300,90,B,16,1)+arrow(90,72,268,72,"#ffe28a")+tx(180,60,L["pump"][2],z=15)+arrow(268,108,90,108,"#ffe28a")+tx(180,134,L["pump"][3],z=15)
    b+=bug(440,90,O,16)+bug(680,90,O,16,1)+arrow(470,82,648,82,"#ffe28a")+tx(560,70,L["pump"][4],z=15)+f'<rect x="663" y="122" width="34" height="14" rx="3" fill="{A}"/>'+arrow(652,129,612,129,A)+tx(604,134,L["pump"][5],"end",z=15)
    return svg(740,178,b,L["pump_alt"])
def collapse(L):
    c=[r for r in COL if r["seed"]==5 and r["cond"]=="b8_global"][0]; T=11000; X=lambda t:86+t/T*620; b=""
    for k,(y0,h,v,mx,col,t) in enumerate(((22,86,c["n"],4000,B,L["col"][0]),(148,86,[x*100 for x in c["r"]],80,"#ffe28a",L["col"][1]))):
        pts=[(q,z) for q,z,n in zip(c["t"],v,c["n"]) if k==0 or n>300]; Y=lambda z:y0+h-min(z,mx)/mx*h
        b+=f'<line x1="86" x2="706" y1="{y0+h}" y2="{y0+h}" stroke="#24504b"/>'+tx(86,y0-6,t,"start","hd",15)+tx(78,y0+8,f'{mx:,}' if k==0 else "80","end","lo",13)+tx(78,y0+h+4,"0","end","lo",13)
        b+=f'<path d="M'+"L".join(f"{X(q):.1f},{Y(z):.1f}" for q,z in pts)+f'" fill="none" stroke="{col}" stroke-width="3" stroke-linejoin="round"/>'
    x=X(c["at"]); b+=f'<line x1="{x:.1f}" x2="{x:.1f}" y1="22" y2="234" stroke="{P}" stroke-width="2" stroke-dasharray="4 4"/>'+tx(x-60,72,L["col"][2],"end","hd",14)+tx(86,256,"0","middle","lo",13)+tx(X(5000),256,L["col"][3],"middle","lo",13)+tx(X(10000),256,"10,000","middle","lo",13)
    assert c["at"]==10324; return svg(740,264,b,L["col_alt"])
def curve(L):
    a=o["assay_main"]["A_base"]; l=o["assay_long"]["A_base"]; ALL=o["assay_long"]["ALL"]
    return bars([(L["prog"][0],pc(f(a["fossil|0.1|0.25"])),B),(L["prog"][1],pc(f(a["fossil|0.25|0.5"])),B),(L["prog"][2],pc(f(a["fossil|0.5|0.75"])),B),(L["prog"][3],pc(f(a["fossil|0.75|1.0"])),B),(L["prog"][4],pc(f(l["fossil|0.1|1.0"])),B),(L["prog"][5],pc(f(ALL["fossil|0.1|1.0"])),O)],100,"%",50)
def figs(L):
    c=o["coop"]; g=lambda k:pc(c[k]["metrics"]["share_rate"]); bd=o["collapse"]["breakdown"]; k=o["kin_attack"]["ALL"]; al=o["algos"]
    return dict(life=life(L),contest=contest(L),prog=curve(L),pump=pump(L),collapse=collapse(L),
      shadow=bars([(L["sh"][0],m("A_base","strat_div"),B),(L["sh"][1],m("A_base","strat_div_shadow"),G)],30,d=1),
      coop=bars([(L["co"][0],g("b2_local"),B),(L["co"][1],g("b2_global"),B),(L["co"][2],g("cons2_local"),O)],70),
      branch=bars([(L["br"][0],bd["same"],P),(L["br"][1],bd["random_half"],G),(L["br"][2],bd["givers_only"],B)],14,L["of14"]),
      memory=bars([(L["me"][0],pc(f(o["assay_ko"]["E_shifting"]["ko|memory"])),B),(L["me"][1],pc(o["memory_test"]["shifting"]),O),(L["me"][2],pc(o["memory_test"]["seasonal"]),O),(L["me"][3],pc(o["memory_test"]["static"]),O)],100,"%",50),
      soil=bars([(L["so"][0],m("A_base","strat_div"),G),(L["so"][1],o["follow"]["R_rich_1880"]["metrics"]["strat_div"],G),(L["so"][2],m("C_build_scrambled","strat_div"),G),(L["so"][3],m("F_build","strat_div"),A)],15,d=1),
      algo=bars([("MAP-Elites",al["mapelites"]["niches"],A),(L["al"][0],al["random"]["niches"],G),(L["al"][1],al["novelty"]["niches"],B),(L["al"][2],al["fitness"]["niches"],B)],144),
      kin=bars([(L["ki"][0],pc(k["stranger"]),P),(L["ki"][1],pc(k["kin"]),P),(L["ki"][2],pc(k["shadow_stranger"]),G),(L["ki"][3],pc(k["shadow_kin"]),G)],70,"%"))
def verdict(L): return '<div class="scroll"><table class="stack"><thead><tr>'+"".join(f"<th>{h}</th>" for h in L["vh"])+"</tr></thead><tbody>"+"".join(f'<tr><td>{a}</td><td><b class="v{n}">{L["vl"][n]}</b></td><td>{w}</td></tr>' for a,n,w in L["verdict"])+"</tbody></table></div>"
def render(L):
    F=figs(L); h=f'<h2>{L["t0"]}</h2><p class="lead">{L["p0"]}</p>'
    h+=f'<h3>{L["t1"]}</h3><p>{L["p1"]}</p><figure id="fig-life"><div class="scroll">{F["life"]}</div><figcaption>{L["c1"]}</figcaption></figure><p>{L["p1b"]}</p><details><summary>{L["deep"]}</summary><p>{L["d1"]}</p></details>'
    for s in L["sec"]:
        h+=f'<h3>{s["t"]}</h3>'
        for x in s["b"]: h+=(f'<figure id="fig-{x[0]}"><div class="scroll">{F[x[0]]}</div><figcaption>{x[1]}</figcaption></figure>' if isinstance(x,tuple) else f"<p>{x}</p>")
        if "try" in s: h+=f'<p><button class="try" data-try=\'{json.dumps(s["try"][1])}\'>{s["try"][0]}</button></p>'
        h+=f'<details><summary>{L["deep"]}</summary>'+"".join(f"<p>{d}</p>" for d in s["d"])+"</details>"
    return h+f'<h3>{L["tv"]}</h3><div id="fig-verdict">{verdict(L)}</div><h3>{L["tz"]}</h3><p>{L["pz"]}</p>'
al=o["algos"]; rn=lambda x:f"{x:.0f}"
ZH=dict(deep="再深一层：怎么做的，有多可靠",
 t0="花样一直在翻新，本事却不再长进",
 p0="我们造了一个小世界，放进 1,500 个随机生成的小生物，让它们自己觅食、繁殖、变异，最长的一次跑了一百万步。没有人告诉它们该做什么。我们想知道：它们会一直变得更厉害吗？答案是不会。它们很快学会谋生，之后行为仍在不断更换，竞争力却停在原地。这一页的培养皿就是这个世界，正在实时运行。",
 t1="先认识一下这些小生物",p1="每个光点是一只生物，拖着的小尾巴指向身后。它的一生就是下面四件事的循环。",
 life=[("看","脚下有没有食物|前面有没有别人"),("想","一个很小的大脑|最多 8 个神经元"),("做","走、转、吃|攻击、分享、筑土"),("生","能量够了就生育|后代抄写时会出错")],life_alt="生物的一生：看、想、做、生",
 c1="攻击、分享、筑土都可以关掉，这样才能看清每一样各起什么作用。",
 p1b="规则里没有任何打分，也没有“这样做是好的”。活下来、生得出后代的，后来就多；活不下来的就消失。所以，凡是看起来聪明的行为，都要追问一句：它真的有用，还是碰巧出现？下面每一节都在回答这个问题。",
 d1="世界是 64 × 64 的格子，上下左右相连。基因组有 258 个数字，决定食性、体质和大脑的全部连接。两种基本食物 A 和 B 成片生长。看得远、动得快、长武器、大脑大，都要多花能量。每一代生物平均只隔几十步，所以一百万步相当于一万到六万代。",
 contest=["早期的祖先","后来的后代","各 300 只，放进新世界","过一阵，数数谁多"],contest_alt="把祖先和后代放进同一个新世界竞争",
 prog=["第 1 万步 对 2.5 万步","2.5 万 对 5 万","5 万 对 7.5 万","7.5 万 对 10 万","10 万 对 100 万","同上，全部机制开启"],
 sh=["有自然选择","抽签决定生死"],
 pump=["送礼会凭空变多","多出来的要有来源","送出 1，收到 2","回送 2，收到 4……","送出 1，收到 2","多的 1 取自食物"],pump_alt="两种送礼规则",
 co=["凭空变多，后代住在旁边","凭空变多，后代随机散开","多出来的取自当地食物"],
 col=["种群数量（只）","每 100 次相遇送礼几次","第 10,324 步：全灭","5,000 步"],col_alt="种群一直满员，送礼率持续下滑，最后突然灭绝",
 br=["什么都不改","换成随机一批","只留最慷慨的一批"],of14=" / 14",
 me=["切掉记忆后与原来的比","有记忆 对 从没有：多变世界","有季节的世界","不变的世界"],
 so=["基础世界","食物更多，数量相当","筑土，好处落在别处","筑土，好处留在原地"],
 al=["随机乱试","只求新奇","只求高分"],
 ki=["前面是陌生者","前面是亲戚","陌生者（抽签世界）","亲戚（抽签世界）"],
 sec=[
 dict(t="它们会一直进步吗？",b=["想知道后代是否更强，最直接的办法是让后代和祖先比一场。我们在途中把一部分生物“冷冻”起来，之后解冻，和后来的后代放进同一个新世界。",("contest","图示。如果后代更强，它们最后会占多数；一半对一半，说明没有差别。"),
   "结果是：早期进步很快，差距随后越来越小。从第 10 万步到第 100 万步，九十万步的演化没有带来可测量的优势。",("prog","后代赢得的份额。黄线是 50%，即不分高下。白线是误差范围，碰到黄线就不能说谁更强。")],
   d=["每种条件用 8 个不同的随机开局各跑一遍，百万步的用 4 个。每对种群比 4 到 8 场，交换放置顺序，比赛时关闭变异。我们试了 11 种条件，包括季节变化、环境漂移、互相攻击、改造环境；最后一段（7.5 万到 10 万步）只有两种条件的优势仍可分辨，都是多了第三种食物的对照组。",
      "停下来的是竞争力，变化并没有停：新行为站稳脚跟的速度仍是没有选择时的十倍以上。一种可能的解释是，这个世界能容纳的有效谋生方式就那么多，很快被占满，之后只是在差不多好的做法之间轮换。这是推测，我们没有直接检验。",
      "这种比赛看不出“石头、剪刀、布”式的循环，也分辨不了小于约 10 个百分点的差别。"]),
 dict(t="种类变多，就是进化得好吗？",b=["很多人看到花样繁多、结构复杂，就觉得演化成功了。为了检验这个直觉，我们给每个世界配了一个影子：同样的时刻有同样数量的出生和死亡，但谁生谁死全靠抽签。","结果抽签的影子反而有约四倍的谋生花样，起作用的神经元也多一倍。道理不难：没有淘汰，各种没用的东西就都留了下来。",("shadow","同时存在多少种谋生方式（按占比折算）。")],
   d=["这个折算叫“有效策略数”：如果 10 种方式里有 9 种几乎没有个体，它不会算成 10。影子的做法来自 Bedau、Snyder 和 Packard 1998 年的研究。","所以本研究不用多样性或复杂度来证明适应，只认竞争结果。选择实际上在做减法：大脑平均从 2 个有效神经元减到 1.7 个，而影子涨到 3.4 个。"]),
 dict(t="自私的世界里，会有人分享吗？",b=["我们允许生物把能量送给面前的同伴，但不给任何奖励。先试的规则是：送出 1 份，对方得到 2 份。分享果然盛行。可是仔细一看，两只生物来回互送，能量就能凭空越变越多，相当于一台永动机。于是我们加了一条更公平的规则：多出来的部分必须从当地的食物里拿。",("pump","两种规则的区别。"),
   "堵上漏洞之后，分享一次也没有盛行起来。即便有漏洞，也还需要后代住在附近，这样收礼的多半是亲戚。",("coop","每 100 次相遇中送礼几次，对方收到 2 倍。")],
   d=["收礼者与送礼者的遗传差异平均是 6 处，路上遇到的个体是 9 处，随便挑两只是 32 处，所以礼物确实流向了近亲。","分享在有漏洞的世界里是真正有用的：去掉分享能力的同类几乎全部输掉（2 倍收益时，保留分享的一方占 99.8%）。","能量守恒时的 48 次运行都没有演化出持续的分享。这说明它在这里没有出现，不等于永远不可能：生物脚下的食物常常所剩无几，能多给的本来就少。"]),
 dict(t="一个繁荣的世界，怎样悄悄走向灭绝？",b=["这是我们没有料到的发现。把礼物放大到 8 倍，并让后代散落到各处，世界会迅速挤满靠互相送礼为生的生物。但其中送得少的占了便宜，后代更多。于是送礼的比例一路下滑，世界看上去却始终满员，直到某一刻突然崩塌。",("collapse","同一个世界的真实记录。危险的信号在下面那条线里，数量那条线直到最后才变。"),
   "24 个这样的世界里有 7 个彻底灭绝。为了确认凶手，我们把 14 个世界倒带到送礼开始明显减少的那一刻，用不同方式重来。",("branch","重来之后，互相送礼的社会瓦解了几个。")],
   **{"try":("亲眼看它在第 10,324 步灭绝",dict(preset="b8_global",seed=5,speed=5))},
   d=["只留最慷慨的四分之一，几乎都得救；随机换掉则没有用。两组差异的偶然概率约为 3%，与“什么都不改”相比约为 1%。关掉变异也照样瓦解（14 个里 8 个），说明送得少的个体早已混在里面。","生物学里有一个对应的概念，叫“演化自杀”：对个体有利的变化，最终毁掉整个种群。后代留在附近的 8 个世界一个也没有灭绝。","点击上面的按钮，浏览器会用同一个引擎、同一个随机开局重新计算，不是播放录像。"]),
 dict(t="离不开，等于有用吗？",b=["想想导航软件。一直靠它开车的人，突然没了会迷路；但从一开始就不用它的人，一样能到。只看前一种人，会高估导航的价值。","我们差点犯这个错。切掉生物大脑里的记忆，它们立刻溃败，看上去记忆至关重要。可是，让另一批生物从头就在没有记忆的条件下演化，再和有记忆的比，有记忆的一方在三种世界里都没占到上风。",("memory","有记忆的一方赢得的份额。第一行是临时切除，后三行是各自独立演化后再比。")],
   d=["在多变的世界和有季节的世界里，有记忆的一方明显落后；在不变的世界里分不出高下（41%，误差范围 30% 到 52%）。我们原本预期记忆在变化的环境里最有用，结果相反。","可能的原因是，记忆要花能量，而大脑的其他部分围绕它长成了现在的样子，拆掉就乱套。这很像生物学说的“构造性中性演化”：依赖可以在没有好处的情况下形成。我们没有逐步追踪这个过程，所以只是推测。","互相听信号的能力也没有用处：在机制全开的世界里，听不见的反而略占上风。"]),
 dict(t="改造环境，能开出新的活路吗？",b=["河狸筑坝，改变了自己和邻居的生活。我们让生物也能花力气“筑土”，使脚下的食物长得更快。","它们学会了，而且世界里的谋生方式接近翻倍。这不只是因为食物多了、数量大了：给基础世界多加食物，让数量一样多，花样仍然少得多。要是筑土的好处落到随机的地方，这种行为就消失了。",("soil","同时存在多少种谋生方式。")],
   d=["筑土者单独与“不能筑土”的同类竞争，赢得 76%。它在 8 次运行中全部出现并保持。","要说明的是，新增的花样大半来自“筑土的”和“不筑土的”并存。去掉这个区别，剩下的差距（8.0 对 7.3）就不能确定了。","我们还试了另一种改造：吃东西会留下可以吃的残渣。它确实养活了一类新的食客，但和直接从外面送来同样的食物没有区别。"]),
 dict(t="让算法来挑选，会不会更好？",b=["上面都靠自然选择。工程师有另一套办法：一只一只单独考试，由算法决定谁当父母。有的只看分数，有的专挑新奇的，有的（MAP-Elites）为每种不同的活法各留一个最好的。","最后一种最会探索，144 种活法找到了 139 种。只看分数的，会一直钻在少数几种活法里。",("algo","5 万次考试后，找到多少种能活下去的方式（满分 144）。"),
   "但是，把这些尖子生放进真正的世界，与在竞争中长大的生物共处，它们占不到 1%。它们从没见过邻居。"],
   d=["每种算法用同样的基因组、同样的变异方式和同样多的考试次数，各跑 10 个随机开局。","只求新奇的算法表现平平，因为它也奖励“以新奇的方式死掉”：后期只有 3% 的后代活得下来。加上“必须先能活”的条件后，它找到了 136 种。","我们怀疑比赛不公平，因为单独考试从不考繁殖。于是把繁殖相关的基因换成野外种群的，又换成更弱的对手，结果不变。","格子快填满时，新发现自然就停了。这说明它填满了一张有限的地图，不等于能无限创新。"]),
 dict(t="攻击者会放过自己的亲戚吗？",b=["会。在允许攻击的全部 16 次运行中都是如此。我们没有写过“不要伤害亲戚”，只给了它们一个能分辨对方像不像自己的感官。把这个感官和“手下留情”连起来的，是演化。",("kin","面对不同对象时，选择攻击的比例。灰色是抽签世界，它分不出亲疏。")],
   **{"try":("看看攻击者的世界",dict(preset="D_coevolution",seed=2,speed=3,color="behavior"))},
   d=["真实的受害者也更疏远：与攻击者平均相差 25 到 26 处遗传标记，而路上遇到的平均相差 20 处。","“像不像自己”由两个会遗传的标签基因决定，类似姓氏。因为感官是我们给的，这一行为只能算部分自发。"])],
 tv="哪些话可以信，信到什么程度",vh=["结论","把握","依据"],vl=["较强","中等","推测"],
 verdict=[("竞争力的进步会停下来",0,"11 种条件，8 次重复，外加百万步长跑"),("多样、复杂不能证明适应",0,"与抽签的影子对照"),("分享依赖凭空产生的能量",0,"能量守恒时 48 次运行均未出现"),("送得少的个体导致崩溃",1,"14 个世界倒带重来，24 个随机开局"),("记忆不可或缺却没有好处",1,"独立演化后比赛，每种世界 8 组"),("筑土开出了新的活路",1,"三种对照；新增的花样大半是“筑土与否”本身"),("停滞是因为可能性太少",2,"没有直接检验")],
 tz="这个世界的边界，和下一步",pz="这里只有 7 种动作、3 种食物和固定长度的基因组，可能性从一开始就有上限。最值得做的下一步，是让食物和基因组自己也能生长，看进步会不会因此延续。迁徙、群体行动、领地和分工还没有研究。本研究由 AI（Claude）完成，结果仅来自模拟，未经同行评审。")
EN=dict(deep="Go deeper: how we did it, and how sure we are",
 t0="They kept changing, but stopped getting better",
 p0="We built a small world, dropped in 1,500 randomly made creatures and let them feed, breed and mutate on their own, for up to a million steps. Nobody told them what to do. Would they keep getting better? They did not. They quickly learned to make a living. After that their behavior kept changing, but their ability to compete stood still. The dish on this page is that world, running live.",
 t1="Meet the creatures",p1="Each dot is one creature, with a small tail pointing backwards. Its life is a loop of four things.",
 life=[("See","Food underfoot?|Someone ahead?"),("Think","A tiny brain,|at most 8 neurons"),("Act","Move, turn, eat,|attack, share, build"),("Breed","Enough energy: a child,|copied with mistakes")],life_alt="The life of a creature: see, think, act, breed",
 c1="Attacking, sharing and building can each be switched off, which shows what each one does.",
 p1b="There is no score, and no rule says that anything is good. Those that survive and breed become common; the rest vanish. So whenever a behavior looks clever, we have to ask whether it helps or just happened. Each section below answers that question.",
 d1="The world is a 64 × 64 grid whose edges join. A genome is 258 numbers that set diet, body and every connection in the brain. Two basic foods, A and B, grow in patches. Seeing far, moving fast, carrying weapons and having a bigger brain all cost energy. Generations are only tens of steps apart, so a million steps is about 14,000 to 59,000 generations.",
 contest=["Early ancestors","Later descendants","300 of each, new world","Wait, then count"],contest_alt="Ancestors and descendants compete in one new world",
 prog=["Step 10,000 v 25,000","25,000 v 50,000","50,000 v 75,000","75,000 v 100,000","100,000 v 1 million","Same, everything on"],
 sh=["Natural selection","Life and death by lottery"],
 pump=["Gifts grow from nothing","The extra needs a source","Give 1, they get 2","Give back 2, get 4…","Give 1, they get 2","1 extra comes from food"],pump_alt="Two rules for gifts",
 co=["From nothing, young stay near","From nothing, young scatter","Extra comes from local food"],
 col=["Creatures alive","Gifts per 100 encounters","Step 10,324: all dead","5,000 steps"],col_alt="The world stays full while giving declines, then it suddenly dies out",
 br=["Change nothing","Swap in a random group","Keep only the most generous"],of14=" of 14",
 me=["Memory cut out, against intact","With v never had: shifting world","World with seasons","Unchanging world"],
 so=["Basic world","More food, equal numbers","Building, benefit lands elsewhere","Building, benefit stays"],
 al=["Random tries","Novelty only","Score only"],
 ki=["Stranger ahead","Relative ahead","Stranger (lottery world)","Relative (lottery world)"],
 sec=[
 dict(t="Do they keep improving?",b=["The direct way to find out whether descendants are stronger is a contest. We froze some creatures along the way, thawed them later, and put them in a new world with their own descendants.",("contest","Diagram. Stronger descendants end up as the majority. Half and half means no difference."),
   "They improved fast at first, then the gap shrank. Nine hundred thousand more steps, from 100,000 to a million, brought no advantage we could measure.",("prog","Share won by the descendants. The yellow line is 50%, a draw. White lines show the uncertainty; if one touches the yellow line, we cannot say who is stronger.")],
   d=["Each condition was run from 8 different random starts, the million-step runs from 4. Each pair met 4 to 8 times, with placement order swapped and mutation off. We tried 11 conditions, including seasons, drifting environments, attack and changing the environment. In the last stretch, from 75,000 to 100,000 steps, only two still showed a clear advantage, both controls with a third food.",
      "Competitive ability stopped, but change did not: new behaviors still took hold at more than ten times the rate without selection. One possible reason is that this world has room for only so many ways of living. They fill up early, and later change swaps equally good ones. That is a guess we did not test.",
      "These contests cannot detect rock-paper-scissors cycles, or differences below about 10 percentage points."]),
 dict(t="Does more variety mean better evolution?",b=["Variety and complexity look like success. To test that feeling, we gave every world a shadow: the same number of births and deaths at the same moments, but who lives and who dies is a lottery.","The lottery had about four times as many ways of living, and twice as many working neurons. Without weeding, useless things simply stay.",("shadow","How many ways of living exist at once, weighted by how common they are.")],
   d=["This weighted count is called the effective number of strategies. If nine of ten ways have almost no followers, it does not count ten. The shadow method follows Bedau, Snyder and Packard (1998).","So we never use variety or complexity as proof of adaptation, only contests. Selection in fact subtracts: brains shrank from 2 working neurons to 1.7 on average, while the shadow grew to 3.4."]),
 dict(t="Will anyone share in a selfish world?",b=["Creatures could give energy to whoever was in front of them, with no reward. In our first rule, giving 1 meant that the other received 2. Sharing took over. But two creatures could pass gifts back and forth and create energy from nothing, like a perpetual motion machine. So we added a stricter rule: the extra has to come out of the local food.",("pump","The two rules."),
   "With the loophole closed, sharing never took hold. Even with the loophole, young had to stay nearby, so that most gifts reached relatives.",("coop","Gifts per 100 encounters when the receiver gets double.")],
   d=["Receivers differed from givers by 6 genetic marks on average, creatures met along the way by 9, and random pairs by 32, so gifts did go to close relatives.","Where the loophole existed, sharing truly helped: those that kept it won 99.8% of the world against the same creatures without it, at double benefit.","None of the 48 energy-conserving runs evolved lasting sharing. It did not appear here, which does not make it impossible: little food is usually left underfoot, so there was little extra to give."]),
 dict(t="How does a thriving world quietly die?",b=["We did not expect this. With gifts multiplied by 8 and young scattered widely, the world soon fills with creatures living on each other's gifts. But those that give less come out ahead and leave more young. Giving slides steadily while the world still looks full, until it suddenly collapses.",("collapse","The real record of one world. The warning is in the lower line; the numbers barely move until the end."),
   "Of 24 such worlds, 7 died out completely. To find the culprit, we rewound 14 worlds to the moment giving had clearly dropped and replayed them in different ways.",("branch","How many gift-based societies broke down after the replay.")],
   **{"try":("Watch it die at step 10,324",dict(preset="b8_global",seed=5,speed=5))},
   d=["Keeping the most generous quarter saved nearly all of them; swapping in a random group did not. The chance of such a difference by luck is about 3%, or 1% against changing nothing. Turning mutation off did not help either (8 of 14), so the stingy ones were already there.","Biology has a name for this, evolutionary suicide: changes that favor individuals end up ruining the whole population. None of the 8 worlds where young stayed nearby died out.","The button recomputes the world in your browser with the same engine and the same random start. It is not a recording."]),
 dict(t="Does needing something mean it helps?",b=["Think of a navigation app. Someone who always drives with it gets lost without it. Someone who never used it still arrives. Watch only the first driver and you will overrate the app.","We nearly made this mistake. Cut memory out of a creature's brain and it collapses, so memory looks vital. But when other creatures evolved without memory from the start, those with memory did not come out ahead in any of three worlds.",("memory","Share won by the side with memory. The first row removes it from an evolved brain; the other three compare populations that evolved separately.")],
   d=["In the shifting world and the world with seasons, the side with memory clearly trailed. In the unchanging world it was a draw (41%, uncertainty 30% to 52%). We had expected memory to help most where things change.","Memory costs energy, and the rest of the brain may have grown around it, so that removing it breaks things. This resembles constructive neutral evolution, in which dependence arises without benefit. We did not trace the steps, so it is a guess.","Hearing each other's signals was no use either: with everything on, deaf creatures did slightly better."]),
 dict(t="Can changing the environment open new ways to live?",b=["Beavers build dams that change life for themselves and their neighbors. We let our creatures spend effort to build soil, which makes food grow faster underfoot.","They learned to, and the number of ways of living nearly doubled. More food and larger numbers do not explain it: a basic world fed to the same size had far fewer. And when the benefit landed in random places, building disappeared.",("soil","How many ways of living exist at once.")],
   d=["Builders won 76% against the same creatures unable to build. Building appeared and lasted in all 8 runs.","Much of the added variety is builders and non-builders living side by side. Ignore that distinction and the remaining gap (8.0 against 7.3) is no longer certain.","We also tried another change: eating leaves edible scraps. That did support a new kind of eater, but no differently from the same food delivered from outside."]),
 dict(t="Would an algorithm choose better?",b=["So far, nature selected. Engineers have another way: test creatures one at a time and let an algorithm pick the parents. Some look only at the score, some only at novelty, and MAP-Elites keeps the best example of every different way of living.","MAP-Elites explored best, finding 139 of 144. Choosing by score alone stayed within a few.",("algo","Ways of surviving found after 50,000 tests, out of 144."),
   "But released among creatures that grew up in competition, these top students held less than 1% of the world. They had never met a neighbor."],
   d=["Every algorithm had the same genome, the same mutations and the same number of tests, from 10 random starts.","Novelty alone did poorly because it also rewards dying in novel ways: only 3% of its late offspring survived. When we required survival first, it found 136.","We suspected an unfair fight, since solo tests never examine breeding. So we gave them the breeding genes of the wild population, and weaker opponents. Nothing changed.","Discovery stops when the map is nearly full. Filling a finite map is not the same as endless invention."]),
 dict(t="Do attackers spare their relatives?",b=["Yes, in all 16 runs with attack. We never wrote a rule against harming relatives. We only gave them a sense of how similar the other is. Evolution connected that sense to restraint.",("kin","How often attack is chosen. Gray is the lottery world, which cannot tell the two apart.")],
   **{"try":("Visit the attackers' world",dict(preset="D_coevolution",seed=2,speed=3,color="behavior"))},
   d=["Real victims were also more distant: 25 to 26 genetic marks from the attacker, against 20 for creatures met along the way.","Similarity comes from two inherited tag genes, something like a surname. Because we supplied the sense, the behavior is only partly self-made."])],
 tv="What you can rely on, and how far",vh=["Finding","Confidence","Basis"],vl=["Strong","Moderate","A guess"],
 verdict=[("Competitive progress stops",0,"11 conditions with 8 repeats, plus million-step runs"),("Variety and complexity do not prove adaptation",0,"Compared with the lottery shadow"),("Sharing relied on energy from nothing",0,"Absent in all 48 energy-conserving runs"),("Those who give less cause the collapse",1,"14 worlds rewound and replayed, 24 random starts"),("Memory became necessary without helping",1,"Contests after separate evolution, 8 per world type"),("Building soil opened a new way to live",1,"Three controls; much of the gain is building itself"),("Progress stops because possibilities are few",2,"Not tested directly")],
 tz="The edges of this world, and what comes next",pz="With 7 actions, 3 foods and a genome of fixed length, the possibilities were limited from the start. The most useful next step is to let foods and genomes grow, and see whether progress lasts longer. Migration, group movement, territory and division of labor were not studied. This study was done by an AI (Claude), rests on simulation only and has not been peer reviewed.")
if __name__=="__main__":
    for l,L in (("zh",ZH),("en",EN)): open(f"{R}/docs/story.{l}.html","w",encoding="utf8").write(render(L)); print(l,len(render(L)))
