# Copyright (c) 2026-2027 zh
"""将七篇中文报告与图表写入同一离线 HTML，保留论文、源文件与公式引用。
用法：在阅读副本根目录 python -B scripts/round4_reading.py
依赖 markdown-it-py 4.0.0、beautifulsoup4 4.14.3、latex2mathml 3.78.0。
"""
from pathlib import Path
import base64
import html
import re
from bs4 import BeautifulSoup
from latex2mathml.converter import convert
from markdown_it import MarkdownIt

INDEX = [('pace_supermimic_round4_report','主报告'),('round4_legacy','原模型诊断'),
         ('round4_physics','物理与 PACE'),('round4_gradient','动作与梯度'),('round4_results','统计附表'),
         ('round4_privilege_audit','权限审计'),('round4_reproduction','复现与权重')]
DOCS = Path('docs')
CSS = """
*{box-sizing:border-box}
:root{--ink:#142e39;--sub:#4e636f;--accent:#096451;--line:#d8e1e4;color:var(--ink);font-family:system-ui,"Microsoft YaHei","PingFang SC",sans-serif;scroll-padding-top:30px}
body{margin:0;background:#f6f8f8}
nav{position:fixed;top:0;bottom:0;left:0;width:262px;padding:34px 20px;background:#112f39;color:white;overflow:auto}
nav a{display:block;text-decoration:none;color:#cddcdf;font-size:13px;line-height:1.5;padding:6px 10px;margin-bottom:2px;border-left:2px solid transparent}
nav a:hover,nav a.on{color:white;border-color:#96d6c5;background:#244651}
nav strong{display:block;font-weight:600;padding-left:10px;font-size:16px}
nav em{display:block;letter-spacing:.12em;font:12px monospace;color:#86cdbd;margin:6px 0 18px 10px}
nav a.top{font-weight:650;font-size:15px;color:#fff;margin-top:8px}
nav hr{border:none;border-top:1px solid #35525a;margin:14px 0}
main{margin-left:262px;max-width:1500px}
article{padding:30px clamp(18px,4vw,70px) 50px;margin:0 0 18px;background:white;overflow-wrap:anywhere}
.tag{font-size:12px;font-weight:700;letter-spacing:.08em;color:var(--accent);margin-top:14px}
h1{font-size:clamp(26px,2.3vw,38px);margin:12px 0 24px;line-height:1.4}
h2{font-size:24px;line-height:1.4;margin:46px 0 18px;border-top:2px solid #dbe9e7;padding-top:20px}
h3{font-size:19px;margin-top:28px}p,li{max-width:90ch;line-height:1.89;font-size:16px;color:#243c49;margin:.85em 0}
p strong,li strong{color:#124f47}a{color:#066959;text-underline-offset:3px}img{max-width:100%;max-height:1100px;display:block;margin:24px auto;height:auto}
p:has(img){max-width:100%}
.wrap{overflow:auto;margin:22px 0;border:1px solid var(--line);max-height:85vh}
table{min-width:100%;border-collapse:separate;border-spacing:0;font-size:14px;line-height:1.58;font-variant-numeric:tabular-nums}
th,td{padding:9px 12px;border-bottom:1px solid #dfe8eb;text-align:left;white-space:nowrap}
td.long{white-space:normal;min-width:195px;max-width:650px}
thead th{position:sticky;top:0;color:#fff;background:#1c4753;z-index:2}
tr:nth-child(even){background:#f3f7f7}tr:hover{background:#e7f4f0}
td:first-child{position:sticky;left:0;z-index:1;background:#eef4f3;font-weight:600}
pre{padding:16px;line-height:1.55;overflow:auto;background:#f2f6f6;border-left:3px solid #247865}
code{font-family:"Cascadia Mono",Consolas,monospace;font-size:.91em;background:#f1f5f6;color:#244e5c;padding:.1em .22em}
pre code{font-size:14px;padding:0}math[display=block]{overflow:auto;margin:15px 0}
@media(max-width:980px){nav{position:relative;width:100%;height:auto;padding:14px}nav a{display:none}nav a.top{display:inline-block;font-size:13px;padding:3px}nav hr{display:none}nav em{margin:3px 0 6px 10px}main{margin:0}article{padding-top:12px}p,li{font-size:15px}}
@media print{nav{display:none}main{margin:0}article{padding:0;break-before:page}.wrap{overflow:visible;max-height:none}td,th,td.long{min-width:0;white-space:normal;font-size:8pt;padding:2px;position:static}p,li{font-size:10pt}h2,h3{break-after:avoid}img{max-height:92vh}tr{break-inside:avoid}pre{white-space:pre-wrap}}
"""


def markup(path):
    text = path.read_text(encoding='utf8')
    equations = []
    def tokenize(m):
        if m[0].startswith(('`','~~~')):
            return m[0]
        code=m[0]
        display=code.startswith(('$$',r'\['))
        pad=1 if code.startswith('$') and not display else 2
        body=code[pad:-pad].strip()
        equations.append(convert(body,display='block' if display else 'inline'))
        return 'MATHGOFOUR'+str(len(equations))+'END'
    token = r'```[\s\S]*?```|`[^`\n]+`|\$\$[\s\S]*?\$\$|\$[^$\n]+\$|\\\[[\s\S]*?\\\]|\\\(.*?\\\)'
    result=MarkdownIt().enable('table').render(re.sub(token,tokenize,text))
    for i,v in enumerate(equations):
        result=result.replace('MATHGOFOUR'+str(i+1)+'END',v)
    assert 'MATHGOFOUR' not in result
    doc=BeautifulSoup(result,'html.parser')
    for table in doc.select('table'):
        table.wrap(doc.new_tag('div',attrs={'class':'wrap'}))
    for td in doc.select('td'):
        if len(td.get_text())>24:
            td['class']='long'
    for img in doc.select('img'):
        data=(DOCS/img['src']).read_bytes()
        assert data.startswith(b'\x89PNG')
        img['src']='data:image/png;base64,'+base64.b64encode(data).decode('ascii')
    for link in doc.select('a[href]'):
        name=link['href']
        if name.startswith(('http://','https://','#')):
            continue
        slug=name.split('#')[0]
        assert (DOCS/slug).is_file(),slug
        if slug in [s+'.md' for s,_ in INDEX]:
            link['href']='#'+slug[:-3]
        else:
            link['href']='docs/'+name
    return doc


def main():
    nav=['<strong>PACE × SuperMimic</strong><em>GO2　/　ROUND 04</em>']
    parts=[]
    for i,(slug,title) in enumerate(INDEX):
        doc=markup(DOCS/(slug+'.md'))
        nav.append(f'<a href="#{slug}" class="top">{i:02d}　{title}</a>')
        if not i:
            for j,h in enumerate(doc.select('h2')):
                h['id']=f'chapter{j}'
                nav.append(f'<a href="#chapter{j}">{html.escape(h.get_text())}</a>')
            nav.append('<hr>')
        parts.append(f'<article id="{slug}"><div class="tag">GO2　/　第四轮　/　{title}</div>{doc}</article>')
    body='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    body+='<title>Go2 第四轮研究报告 · PACE × SuperMimic</title><style>'+CSS+'</style><body><nav>'+''.join(nav)+'</nav><main>'
    body+=''.join(parts)+'</main></body></html>'
    page=BeautifulSoup(body,'html.parser')
    for a in page.select('a[href^="#"]'):
        assert page.find(id=a['href'][1:])
    out=Path('Go2-R4.html')
    out.write_text(body,encoding='utf-8')
    print('HTML bytes',out.stat().st_size,'chapters',len(page.select('article')),'tables',len(page.select('table')),
          'images',len(page.select('img')),'formulas',len(page.select('math')))


if __name__=='__main__':
    main()
