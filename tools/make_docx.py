#!/usr/bin/env python3
"""Build a Word version of paper/main.tex with native (editable) Word equations.

Usage:  python3 tools/make_docx.py BUILD_DIR
Needs:  pandoc >= 3, pdflatex/bibtex run first (main.aux and main.bbl hold the numbers),
        pdftoppm (poppler). Figures are converted to 300-dpi PNG in BUILD_DIR/fig.
Output: BUILD_DIR/main.docx

Steps:
  1. resolve \\cite, \\ref and equation numbers from main.aux / main.bbl;
  2. rewrite the LaTeX into a form pandoc reads cleanly (one display equation per number,
     figures as PNG, table captions, IEEE section numbers, reference list);
  3. pandoc LaTeX -> docx with a styled reference document and a Lua filter;
  4. post-process the XML: each numbered equation goes into a borderless three-column
     table (equation centred, number right-aligned), tables get booktabs-style rules.
"""
import os
import re
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.normpath(os.path.join(HERE, '..', 'paper'))
BUILD = os.path.abspath(sys.argv[1])
FIG = os.path.join(BUILD, 'fig')

FONT = 'Times New Roman'
TEXT_W_IN = 6.27  # A4 with 1-inch margins

FIG_WIDTH = {  # inches
    'fig1_classes': 6.2, 'fig_workflow': 6.2, 'fig_architecture': 3.7,
    'fig3_graph_pyramid': 6.2, 'fig_confusion_grouped': 3.9,
    'fig_reliability_grouped': 3.6, 'fig_xai_curves': 5.6,
    'fig_xai_examples': 6.27, 'fig_xai_sanity': 6.2,
}


# ---------------------------------------------------------------- figures as PNG
def prepare_figures():
    os.makedirs(FIG, exist_ok=True)
    src = os.path.join(PAPER, 'figures')
    for name in FIG_WIDTH:
        out = os.path.join(FIG, name + '.png')
        if name == 'fig_architecture':
            tex = os.path.join(BUILD, 'arch.tex')
            open(tex, 'w').write(
                '\\documentclass[border=4pt]{standalone}\n\\usepackage[T1]{fontenc}\\usepackage{lmodern}\n'
                '\\usepackage{amsmath,amssymb,xcolor,tikz}\n\\usetikzlibrary{positioning,arrows.meta}\n'
                '\\begin{document}\n\\input{figures/fig_architecture.tex}\n\\end{document}\n')
            subprocess.run(['pdflatex', '-interaction=nonstopmode', '-output-directory', BUILD, tex],
                           cwd=PAPER, check=True, capture_output=True)
            subprocess.run(['pdftoppm', '-png', '-r', '400', '-singlefile', os.path.join(BUILD, 'arch.pdf'),
                            out[:-4]], check=True)
        elif os.path.exists(os.path.join(src, name + '.pdf')):
            subprocess.run(['pdftoppm', '-png', '-r', '300', '-singlefile', os.path.join(src, name + '.pdf'),
                            out[:-4]], check=True)
        else:
            shutil.copy(os.path.join(src, name + '.png'), out)


# ---------------------------------------------------------------- helpers
def braced(s, i):
    """s[i] == '{'; return (content, index after the closing brace)."""
    assert s[i] == '{', s[i:i + 30]
    depth = 0
    for j in range(i, len(s)):
        c = s[j]
        if c == '\\':
            continue
        if c == '{' and s[j - 1] != '\\':
            depth += 1
        elif c == '}' and s[j - 1] != '\\':
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    raise ValueError('unbalanced braces')


def replace_cmd(s, name, nargs, fn):
    """Replace \\name{a1}...{an} by fn(a1, ..., an)."""
    out, i = [], 0
    pat = re.compile(r'\\' + re.escape(name) + r'(?![A-Za-z])\s*')
    while True:
        m = pat.search(s, i)
        if not m:
            out.append(s[i:])
            return ''.join(out)
        out.append(s[i:m.start()])
        j, args = m.end(), []
        for _ in range(nargs):
            while s[j] in ' \n':
                j += 1
            a, j = braced(s, j)
            args.append(a)
        out.append(fn(*args))
        i = j


def strip_comments(s):
    return '\n'.join(re.sub(r'(?<!\\)%.*$', '', ln) for ln in s.split('\n'))


def roman(n):
    vals = [(10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')]
    r = ''
    for v, c in vals:
        while n >= v:
            r, n = r + c, n - v
    return r


os.makedirs(BUILD, exist_ok=True)
prepare_figures()

# ---------------------------------------------------------------- numbers from aux / bbl
aux = open(os.path.join(PAPER, 'main.aux')).read()
labels = {}
for m in re.finditer(r'\\newlabel\{([^}]*)\}\{', aux):
    val, _ = braced(aux, m.end() - 1)
    first, _ = braced(val, 0)
    first = re.sub(r'\\mbox\s*', '', first).strip('{} ')
    labels[m.group(1)] = first
bibnum = {m.group(1): int(m.group(2)) for m in re.finditer(r'\\bibcite\{([^}]*)\}\{(\d+)\}', aux)}


def cite_text(keys):
    nums = sorted(bibnum[k.strip()] for k in keys.split(','))
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            parts.append('[%d]--[%d]' % (nums[i], nums[j]))
        else:
            parts.extend('[%d]' % n for n in nums[i:j + 1])
        i = j + 1
    return ', '.join(parts)


# ---------------------------------------------------------------- body
src = strip_comments(open(os.path.join(PAPER, 'main.tex')).read())
body = src[src.index('\\begin{document}') + len('\\begin{document}'):src.index('\\end{document}')]

title, _ = braced(body, body.index('\\title') + len('\\title'))
abstract = body[body.index('\\begin{abstract}') + 16:body.index('\\end{abstract}')].strip()
keywords = body[body.index('\\begin{IEEEkeywords}') + 20:body.index('\\end{IEEEkeywords}')].strip()
body = body[body.index('\\end{IEEEkeywords}') + len('\\end{IEEEkeywords}'):]

front = '\n\n'.join([
    '@@STYLE:Title@@ ' + title,
    '@@STYLE:Author@@ \\todo{First Author}, \\todo{Second Author} and \\todo{Supervisor Name}',
    '@@STYLE:Affiliation@@ \\todo{Department}, \\todo{Institution}, \\todo{City}, \\todo{Country}. '
    'Corresponding author: \\todo{e-mail}.',
    '@@STYLE:Affiliation@@ This research received no external funding. The authors declare no competing interests.',
    '@@STYLE:Abstract@@ \\textbf{Abstract---}' + abstract,
    '@@STYLE:Keywords@@ \\textbf{\\textit{Index Terms}---}' + keywords,
])

# conditional figure blocks: keep the "file exists" branch
body = replace_cmd(body, 'IfFileExists', 3, lambda f, yes, no: yes)
body = replace_cmd(body, 'IEEEPARstart', 2, lambda a, b: a + b)
body = re.sub(r'\\R(?![A-Za-z])', r'\\mathbb{R}', body)

# cross references and citations
body = replace_cmd(body, 'eqref', 1, lambda k: '(%s)' % labels[k])
body = replace_cmd(body, 'ref', 1, lambda k: labels[k])
body = replace_cmd(body, 'cite', 1, cite_text)

# section numbers in IEEE style (I., II., ...; A., B., ... within a section)
sec, sub = 0, 0


def number_heading(m):
    global sec, sub
    kind, star, text = m.group(1), m.group(2), m.group(3)
    if star:
        return '\\%s*{%s}' % (kind, text)
    if kind == 'section':
        sec, sub = sec + 1, 0
        return '\\section*{%s.\\ %s}' % (roman(sec), text)
    sub += 1
    return '\\subsection*{%s.\\ %s}' % (chr(64 + sub), text)


body = re.sub(r'\\(section|subsection)(\*?)\{([^{}]*)\}', number_heading, body)
body = re.sub(r'\\label\{[^}]*\}', '', body)

# ---------------------------------------------------------------- equations
eq_no = 0


def split_rows(s):
    rows, depth, cur, i = [], 0, '', 0
    while i < len(s):
        if s.startswith('\\\\', i) and depth == 0:
            rows.append(cur)
            cur, i = '', i + 2
            continue
        c = s[i]
        if c == '{' and (i == 0 or s[i - 1] != '\\'):
            depth += 1
        elif c == '}' and (i == 0 or s[i - 1] != '\\'):
            depth -= 1
        cur += c
        i += 1
    rows.append(cur)
    return [r for r in rows if r.strip()]


def flatten_columns(row):
    """align row 'a &= b, & c &= d' -> 'a = b, \\qquad c = d'."""
    parts = re.split(r'(?<!\\)&', row)
    out = parts[0]
    for k, p in enumerate(parts[1:], start=1):
        out += (' \\qquad ' if k % 2 == 0 else '') + p
    return out


def display(math):
    global eq_no
    eq_no += 1
    math = ' '.join(math.split())
    math = math.replace('\\tfrac', '\\frac')
    math = re.sub(r'\\[Bb]ig\(', r'\\left(', math)
    math = re.sub(r'\\[Bb]ig\)', r'\\right)', math)
    math = re.sub(r'\\[Bb]ig\[', r'\\left[', math)
    math = re.sub(r'\\[Bb]ig\]', r'\\right]', math)
    bars = iter(range(100))
    math = re.sub(r'\\[Bb]ig\|', lambda m: '\\left|' if next(bars) % 2 == 0 else '\\right|', math)
    return '\n\n$$%s$$ QQEQ%dQQ\n\n' % (math, eq_no)


def convert_equation(m):
    return display(m.group(2).strip())


def convert_align(m):
    rows = split_rows(m.group(2))
    out, pending = '', []
    for r in rows:
        if '\\nonumber' in r or '\\notag' in r:
            pending.append(r.replace('\\nonumber', '').replace('\\notag', ''))
            continue
        pending.append(r)
        if len(pending) > 1 and len(' '.join(pending)) < 220:
            pending = [' '.join(p.replace('&', '', 1) if k else p for k, p in enumerate(pending))]
            pending[0] = pending[0].replace('\\qquad', '')
        if len(pending) == 1:
            line = re.sub(r'(\s*\\qquad\s*)+$', '', flatten_columns(pending[0]))
            out += display(line)
        else:
            out += display('\\begin{aligned}' + ' \\\\ '.join(pending) + '\\end{aligned}')
        pending = []
    return out


body = re.sub(r'\\begin\{(equation|align)\}(.*?)\\end\{\1\}',
              lambda m: convert_equation(m) if m.group(1) == 'equation' else convert_align(m), body, flags=re.S)
body = re.sub(r'\\qquad\s*\$\$', '$$', body)

# ---------------------------------------------------------------- figures
fig_no = 0


def convert_figure(m):
    global fig_no
    env = m.group(0)
    fig_no += 1
    if 'fig_architecture' in env:
        name = 'fig_architecture'
    else:
        f = re.search(r'(?:figorplaceholder|includegraphics(?:\[[^\]]*\])?)\{([^}]*)\}', env).group(1)
        name = os.path.splitext(os.path.basename(f))[0]
    cap, _ = braced(env, env.index('\\caption') + len('\\caption'))
    path = os.path.join(FIG, name + '.png')
    assert os.path.exists(path), path
    return ('\n\n\\begin{figure}\\centering\\includegraphics[width=%.2fin]{%s}'
            '\\caption{\\textbf{Fig.~%d.} %s}\\end{figure}\n\n') % (FIG_WIDTH[name], path, fig_no, cap)


body = re.sub(r'\\begin\{figure\*?\}.*?\\end\{figure\*?\}', convert_figure, body, flags=re.S)

# ---------------------------------------------------------------- tables
tab_no = 0


def clean_colspec(spec):
    spec = re.sub(r'@\{[^}]*\}', '', spec)
    spec = re.sub(r'>\{[^{}]*\}', '', spec)
    return spec


def math_text(m):
    """Inline math of a table cell (numbers, +-, Greek letters) as plain text."""
    t = m.group(1).strip()
    t = re.sub(r'\^\{([^}]*)\}', lambda x: '\x01' + x.group(1) + '\x02', t)
    t = re.sub(r'_\{?([0-9a-z])\}?', '\x03\\1\x04', t)
    for k, v in [('\\pm', '\u00b1'), ('\\times', '\u00d7'), ('\\downarrow', '\u2193'), ('\\uparrow', '\u2191'),
                 ('\\dagger', '\u2020'), ('\\lambda', '\x05\u03bb\x06'), ('\\rho', '\x05\u03c1\x06'),
                 ('\\tau', '\x05\u03c4\x06'), ('\\Delta', '\u0394')]:
        t = t.replace(k, v)
    t = re.sub(r'(?<![A-Za-z\\])([A-Za-z])(?![A-Za-z])', '\x05\\1\x06', t)
    t = re.sub(r'\s*=\s*', ' = ', t).replace('-', '\u2212')
    for a, b in [('\x01', '\\textsuperscript{'), ('\x02', '}'), ('\x03', '\\textsubscript{'), ('\x04', '}'),
                 ('\x05', '\\textit{'), ('\x06', '}')]:
        t = t.replace(a, b)
    return t


def convert_table(m):
    global tab_no
    env = m.group(0)
    tab_no += 1
    cap, _ = braced(env, env.index('\\caption') + len('\\caption'))
    i = env.index('\\begin{tabular}')
    spec, j = braced(env, i + len('\\begin{tabular}'))
    k = env.index('\\end{tabular}')
    inner = env[j:k]
    inner = re.sub(r'(?<!\\)\$([^$]*)\$', math_text, inner)
    inner = replace_cmd(inner, 'shortstack', 1, lambda t: ' '.join(x.strip() for x in t.split('\\\\')))
    inner = replace_cmd(inner, 'multicolumn', 3,
                        lambda n, s, t: '\\multicolumn{%s}{%s}{%s}' % (n, clean_colspec(s) or 'l', t))
    # pandoc drops rows that follow a second \\midrule: remove the rule and mark the next row
    head, sep, rest = inner.partition('\\midrule')
    chunks = rest.split('\\midrule')
    for n in range(1, len(chunks)):
        c = chunks[n].lstrip()
        mm = re.match(r'\\multicolumn\{[^}]*\}\{[^}]*\}\{', c)
        chunks[n] = (c[:mm.end()] + 'QQRULEQQ' + c[mm.end():]) if mm else 'QQRULEQQ' + c
    inner = head + sep + ''.join(chunks)
    after = env[k + len('\\end{tabular}'):env.rindex('\\end{table')]
    after = re.sub(r'\\(vspace|hspace)\*?\{[^}]*\}|\\(footnotesize|scriptsize|small|centering|par)\b', '', after).strip()
    tab = '\\begin{tabular}{%s}%s\\end{tabular}' % (clean_colspec(spec), inner)
    out = '\n\n@@STYLE:TableCaption@@ \\textbf{Table~%s.} %s\n\n%s\n\n' % (roman(tab_no), cap, tab)
    if after:
        out += '@@STYLE:TableNote@@ ' + after + '\n\n'
    return out


body = re.sub(r'\\begin\{table\*?\}.*?\\end\{table\*?\}', convert_table, body, flags=re.S)

# ---------------------------------------------------------------- references
bbl = open(os.path.join(PAPER, 'main.bbl')).read()
items = re.split(r'\\bibitem\{([^}]*)\}', bbl)[1:]
refs = []
for key, txt in zip(items[0::2], items[1::2]):
    txt = txt.split('\\end{thebibliography}')[0]
    txt = re.sub(r'\\BIBentry(ALT|STD)interwordspacing', '', txt)
    txt = txt.replace('\\newblock', '').replace('\\textcolor{red}', '')
    txt = re.sub(r'\\hskip[^\\]*\\relax', ' ', txt)
    txt = ' '.join(txt.split())
    refs.append('@@STYLE:Reference@@ [%d]QQTABQQ%s' % (bibnum[key], txt))
body = body.replace('\\bibliographystyle{IEEEtran}', '')
body = body.replace('\\bibliography{references}', '\\section*{References}\n\n' + '\n\n'.join(refs))

# inline math that is only an interval or a footnote mark becomes text
body = re.sub(r'(?<![\\$])\$([\(\[][0-9.,\s]+[\)\]])\$', r'\1', body)
body = re.sub(r'(?<![\\$])\$(\^[^$]*)\$', math_text, body)

# text-mode leftovers
body = body.replace('\\textpm', '$\\pm$')
front = front.replace('\\textpm', '$\\pm$')

preamble = r'''\documentclass{article}
\usepackage{amsmath,amssymb}
\newcommand{\todo}[1]{\textcolor{red}{[#1]}}
\newcommand{\fname}[1]{\texttt{#1}}
\begin{document}
'''
tex = preamble + front + '\n\n' + body + '\n\\end{document}\n'
assert eq_no == 19, eq_no
os.makedirs(BUILD, exist_ok=True)
open(os.path.join(BUILD, 'pandoc_in.tex'), 'w').write(tex)
print('equations', eq_no, 'figures', fig_no, 'tables', tab_no, 'references', len(refs))

# ---------------------------------------------------------------- reference document
LUA = r'''
local function marker(blk)
  local first = blk.content[1]
  if first and first.t == 'Str' then
    local name = first.text:match('^@@STYLE:(%w+)@@$')
    if name then
      local rest = pandoc.List(blk.content)
      rest:remove(1)
      if rest[1] and rest[1].t == 'Space' then rest:remove(1) end
      return pandoc.Div({pandoc.Para(rest)}, {['custom-style'] = name})
    end
  end
end
function Para(p) return marker(p) end
function Span(s)
  if s.attributes.style and s.attributes.style:match('red') then
    s.attributes.style = nil
    s.attributes['custom-style'] = 'Todo'
    return s
  end
end
function Str(s)
  if s.text:find('\u{2006}') then
    return pandoc.Str((s.text:gsub('\u{2006}', '\u{00A0}')))
  end
end
'''
open(os.path.join(BUILD, 'filter.lua'), 'w').write(LUA)

ref_doc = os.path.join(BUILD, 'reference.docx')
with open(ref_doc, 'wb') as fh:
    subprocess.run(['pandoc', '--print-default-data-file', 'reference.docx'], check=True, stdout=fh)

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def rpr(size, bold=False, italic=False, color=None, font=FONT, caps=False):
    s = '<w:rPr><w:rFonts w:ascii="%s" w:hAnsi="%s" w:cs="%s" w:eastAsia="%s"/>' % ((font,) * 4)
    s += '<w:b/>' if bold else '<w:b w:val="0"/>'
    s += '<w:i/>' if italic else ''
    s += '<w:smallCaps/>' if caps else ''
    s += '<w:color w:val="%s"/>' % (color or '000000')
    s += '<w:sz w:val="%d"/><w:szCs w:val="%d"/></w:rPr>' % (size, size)
    return s


def ppr(before=0, after=120, jc=None, line=None, ind=None, keep=False, outline=None):
    s = '<w:pPr>'
    s += '<w:keepNext/>' if keep else ''
    s += '<w:spacing w:before="%d" w:after="%d"%s/>' % (
        before, after, (' w:line="%d" w:lineRule="auto"' % line) if line else '')
    s += ind or ''
    s += '<w:jc w:val="%s"/>' % jc if jc else ''
    s += '<w:outlineLvl w:val="%d"/>' % outline if outline is not None else ''
    s += '</w:pPr>'
    return s


def para_style(sid, name, p, r, based='Normal'):
    return ('<w:style w:type="paragraph" w:customStyle="1" w:styleId="%s"><w:name w:val="%s"/>'
            '<w:basedOn w:val="%s"/><w:qFormat/>%s%s</w:style>') % (sid, name, based, p, r)


overrides = {
    'Normal': (ppr(0, 0), rpr(22)),
    'BodyText': (ppr(0, 120, 'both', 264), rpr(22)),
    'FirstParagraph': (ppr(0, 120, 'both', 264), rpr(22)),
    'Compact': (ppr(0, 60, 'both', 264), rpr(22)),
    'Heading1': (ppr(300, 120, keep=True, outline=0), rpr(24, bold=True)),
    'Heading2': (ppr(200, 80, keep=True, outline=1), rpr(22, bold=True, italic=True)),
    'Title': (ppr(0, 200, 'center'), rpr(32, bold=True)),
    'ImageCaption': (ppr(60, 240, 'both'), rpr(18).replace('<w:b w:val="0"/>', '<w:b w:val="0"/><w:i w:val="0"/>')),
    'CaptionedFigure': (ppr(240, 0, 'center', keep=True), rpr(22)),
    'Figure': (ppr(240, 0, 'center', keep=True), rpr(22)),
}
char_overrides = {'VerbatimChar': rpr(19, font='Consolas')}
custom = [
    para_style('Author', 'Author', ppr(0, 80, 'center'), rpr(22)),
    para_style('Affiliation', 'Affiliation', ppr(0, 60, 'center'), rpr(18, italic=True)),
    para_style('Abstract', 'Abstract', ppr(240, 120, 'both', 252), rpr(20)),
    para_style('Keywords', 'Keywords', ppr(0, 240, 'both', 252), rpr(20)),
    para_style('TableCaption', 'Table Caption',
               '<w:pPr><w:keepNext/><w:spacing w:before="240" w:after="80"/><w:jc w:val="both"/></w:pPr>',
               rpr(18)),
    para_style('TableNote', 'Table Note', ppr(60, 200, 'both'), rpr(17)),
    para_style('Reference', 'Reference',
               ppr(0, 60, 'both', 240, '<w:ind w:left="540" w:hanging="540"/>'), rpr(18)),
    para_style('EquationCell', 'Equation Cell', ppr(60, 60, 'center'), rpr(22)),
    para_style('TableText', 'Table Text', ppr(30, 30), rpr(18)),
    para_style('TableTextSmall', 'Table Text Small', ppr(30, 30), rpr(16)),
    para_style('EquationNumber', 'Equation Number', ppr(60, 60, 'right'), rpr(22)),
    '<w:style w:type="character" w:customStyle="1" w:styleId="Todo"><w:name w:val="Todo"/>'
    '<w:rPr><w:color w:val="C00000"/></w:rPr></w:style>',
]

tmp = os.path.join(BUILD, 'refdoc')
shutil.rmtree(tmp, ignore_errors=True)
zipfile.ZipFile(ref_doc).extractall(tmp)
sty_path = os.path.join(tmp, 'word', 'styles.xml')
sty = open(sty_path, encoding='utf8').read()
for sid, (p, r) in overrides.items():
    m = re.search(r'<w:style [^>]*w:styleId="%s".*?</w:style>' % sid, sty, flags=re.S)
    if not m:
        sty = sty.replace('</w:styles>', para_style(sid, sid, p, r) + '</w:styles>')
        continue
    blk = m.group(0)
    blk = re.sub(r'<w:pPr>.*?</w:pPr>|<w:pPr/>', '', blk, flags=re.S)
    blk = re.sub(r'<w:rPr>.*?</w:rPr>', '', blk, flags=re.S)
    blk = blk.replace('</w:style>', p + r + '</w:style>')
    sty = sty.replace(m.group(0), blk)
for sid, r in char_overrides.items():
    m = re.search(r'<w:style [^>]*w:styleId="%s".*?</w:style>' % sid, sty, flags=re.S)
    if m:
        blk = re.sub(r'<w:rPr>.*?</w:rPr>', '', m.group(0), flags=re.S).replace('</w:style>', r + '</w:style>')
        sty = sty.replace(m.group(0), blk)
# repair two defects of pandoc's default reference document: a stray '>' and pPr child order
sty = re.sub(r'/>\s*&gt;', '/>', sty)
P_ORDER = ['pStyle', 'keepNext', 'keepLines', 'pageBreakBefore', 'widowControl', 'numPr', 'pBdr', 'shd', 'tabs',
           'spacing', 'ind', 'contextualSpacing', 'jc', 'outlineLvl']


def children(xml):
    out, i = [], 0
    while i < len(xml):
        m = re.compile(r'\s*<w:(\w+)').match(xml, i)
        if not m:
            break
        tag = m.group(1)
        end_self = re.compile(r'\s*<w:%s\b[^>]*/>' % tag).match(xml, i)
        if end_self:
            out.append((tag, end_self.group(0).strip()))
            i = end_self.end()
            continue
        close = xml.index('</w:%s>' % tag, i) + len('</w:%s>' % tag)
        out.append((tag, xml[i:close].strip()))
        i = close
    return out


def sort_ppr(m):
    kids = children(m.group(1))
    if any(k not in P_ORDER for k, _ in kids):
        return m.group(0)
    return '<w:pPr>' + ''.join(x for _, x in sorted(kids, key=lambda kv: P_ORDER.index(kv[0]))) + '</w:pPr>'


sty = re.sub(r'<w:pPr>(.*?)</w:pPr>', sort_ppr, sty, flags=re.S)
# default fonts
sty = re.sub(r'<w:rFonts [^>]*/>', '<w:rFonts w:ascii="%s" w:hAnsi="%s" w:cs="%s" w:eastAsia="%s"/>'
             % ((FONT,) * 4), sty, count=1)
# table style: booktabs-like rules (top, header bottom, bottom), no vertical lines
tbl = ('<w:style w:type="table" w:default="1" w:styleId="Table"><w:name w:val="Table"/><w:basedOn w:val="TableNormal"/>'
       '<w:pPr><w:spacing w:before="20" w:after="20"/></w:pPr>' + rpr(18) +
       '<w:tblPr><w:jc w:val="center"/><w:tblBorders><w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
       '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/></w:tblBorders>'
       '<w:tblCellMar><w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar></w:tblPr>'
       '<w:tblStylePr w:type="firstRow"><w:rPr><w:b/></w:rPr><w:tcPr><w:tcBorders>'
       '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders></w:tcPr></w:tblStylePr>'
       '</w:style>')
sty = re.sub(r'<w:style w:type="table"[^>]*w:styleId="Table".*?</w:style>', '', sty, flags=re.S)
sty = sty.replace('</w:styles>', tbl + ''.join(custom) + '</w:styles>')
open(sty_path, 'w', encoding='utf8').write(sty)

doc_path = os.path.join(tmp, 'word', 'document.xml')
doc = open(doc_path, encoding='utf8').read()
sect = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" '
        'w:left="1440" w:header="708" w:footer="708" w:gutter="0"/><w:pgNumType w:start="1"/></w:sectPr>')
doc = re.sub(r'<w:sectPr.*?</w:sectPr>|<w:sectPr[^>]*/>', sect, doc, flags=re.S)
open(doc_path, 'w', encoding='utf8').write(doc)
os.remove(ref_doc)
with zipfile.ZipFile(ref_doc, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(tmp):
        for f in files:
            full = os.path.join(root, f)
            z.write(full, os.path.relpath(full, tmp))

# ---------------------------------------------------------------- pandoc
raw = os.path.join(BUILD, 'raw.docx')
subprocess.run(['pandoc', os.path.join(BUILD, 'pandoc_in.tex'), '-f', 'latex', '-t', 'docx',
                '--reference-doc', ref_doc, '--lua-filter', os.path.join(BUILD, 'filter.lua'),
                '--resource-path', PAPER, '-o', raw], check=True)

# ---------------------------------------------------------------- post-processing
out_dir = os.path.join(BUILD, 'out')
shutil.rmtree(out_dir, ignore_errors=True)
zipfile.ZipFile(raw).extractall(out_dir)
dpath = os.path.join(out_dir, 'word', 'document.xml')
d = open(dpath, encoding='utf8').read()

TW = int(TEXT_W_IN * 1440)
NUM_W = 900


def eq_table(math_xml, n):
    cell = ('<w:tc><w:tcPr><w:tcW w:w="%d" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>%s</w:tc>')
    left = cell % (NUM_W, '<w:p><w:pPr><w:pStyle w:val="EquationCell"/></w:pPr></w:p>')
    mid = cell % (TW - 2 * NUM_W, '<w:p><w:pPr><w:pStyle w:val="EquationCell"/></w:pPr>%s</w:p>' % math_xml)
    right = cell % (NUM_W, '<w:p><w:pPr><w:pStyle w:val="EquationNumber"/></w:pPr>'
                           '<w:r><w:t>(%d)</w:t></w:r></w:p>' % n)
    return ('<w:tbl><w:tblPr><w:tblW w:w="%d" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>'
            '<w:top w:val="nil"/><w:left w:val="nil"/><w:bottom w:val="nil"/><w:right w:val="nil"/>'
            '<w:insideH w:val="nil"/><w:insideV w:val="nil"/></w:tblBorders><w:tblLayout w:type="fixed"/>'
            '<w:tblCellMar><w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar>'
            '<w:tblLook w:val="0000" w:firstRow="0" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" '
            'w:noHBand="1" w:noVBand="1"/></w:tblPr><w:tblGrid><w:gridCol w:w="%d"/><w:gridCol w:w="%d"/>'
            '<w:gridCol w:w="%d"/></w:tblGrid><w:tr><w:trPr><w:cantSplit/></w:trPr>%s%s%s</w:tr></w:tbl>') % (
        TW, NUM_W, TW - 2 * NUM_W, NUM_W, left, mid, right)


count = 0


def fix_eq(m):
    global count
    count += 1
    return eq_table(m.group(1), int(m.group(2)))


d = re.sub(r'<w:p><w:pPr><w:pStyle w:val="[^"]*" ?/></w:pPr>(<m:oMathPara>(?:(?!</w:p>).)*?</m:oMathPara>)</w:p>'
           r'<w:p><w:pPr><w:pStyle w:val="[^"]*" ?/></w:pPr><w:r><w:t xml:space="preserve">QQEQ(\d+)QQ</w:t></w:r></w:p>',
           fix_eq, d, flags=re.S)
assert count == 19 and 'QQEQ' not in d, count



def cell_text(xml):
    return ''.join(re.findall(r'<(?:w|m):t(?: [^>]*)?>([^<]*)</(?:w|m):t>', xml))


RULE = '<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'


def fix_table(m):
    t = m.group(0)
    if '<w:tblStyle w:val="Table" />' not in t:
        return t
    rows = re.findall(r'<w:tr>.*?</w:tr>|<w:tr .*?</w:tr>', t, flags=re.S)
    ncol = len(re.findall(r'<w:gridCol ', t))
    small = ncol >= 9
    cw = 82 if small else 92            # twips per character at 8 / 9 pt
    lo, hi = [3] * ncol, [3] * ncol      # longest word, whole cell (capped)
    for r in rows:
        col = 0
        for c in re.findall(r'<w:tc>.*?</w:tc>', r, flags=re.S):
            sp = re.search(r'<w:gridSpan w:val="(\d+)"', c)
            span = int(sp.group(1)) if sp else 1
            if span == 1 and col < ncol:
                txt = cell_text(c)
                lo[col] = max(lo[col], max((len(w) for w in txt.split()), default=1))
                hi[col] = max(hi[col], min(len(txt), 40))
            col += span
    avail = TW - ncol * 170
    lo_t, hi_t = [x * cw for x in lo], [x * cw for x in hi]
    if sum(hi_t) <= avail:
        inner_w = hi_t
        if sum(inner_w) < 0.55 * avail:
            f = 0.55 * avail / sum(inner_w)
            inner_w = [x * f for x in inner_w]
    elif sum(lo_t) >= avail:
        inner_w = [x * avail / sum(lo_t) for x in lo_t]
    else:
        extra = avail - sum(lo_t)
        slack = [h - l for h, l in zip(hi_t, lo_t)]
        inner_w = [l + extra * sl / sum(slack) for l, sl in zip(lo_t, slack)]
    widths = [int(x) + 170 for x in inner_w]
    total = sum(widths)
    grid = '<w:tblGrid>' + ''.join('<w:gridCol w:w="%d"/>' % w for w in widths) + '</w:tblGrid>'
    t = re.sub(r'<w:tblGrid>.*?</w:tblGrid>', grid, t, flags=re.S)
    t = re.sub(r'<w:tblW [^>]*/>', '<w:tblW w:type="dxa" w:w="%d"/><w:tblLayout w:type="fixed"/>' % total, t)
    t = t.replace('<w:jc w:val="start" />', '<w:jc w:val="center" />')
    t = t.replace('<w:pStyle w:val="Compact" />',
                  '<w:pStyle w:val="%s" />' % ('TableTextSmall' if small else 'TableText'))

    def fix_row(rm):
        r = rm.group(0)
        rule = 'QQRULEQQ' in r
        r = r.replace('QQRULEQQ', '')
        out, col = [], 0
        for part in re.split(r'(<w:tc>.*?</w:tc>)', r, flags=re.S):
            if part.startswith('<w:tc>'):
                sp = re.search(r'<w:gridSpan w:val="(\d+)"', part)
                span = int(sp.group(1)) if sp else 1
                w = sum(widths[col:col + span])
                col += span
                extra = '<w:tcW w:w="%d" w:type="dxa"/>' % w
                if sp:
                    extra += sp.group(0) + '/>'
                if rule:
                    extra += '<w:tcBorders>' + RULE + '</w:tcBorders>'
                part = re.sub(r'<w:tcPr ?/>|<w:tcPr>.*?</w:tcPr>', '<w:tcPr>' + extra + '</w:tcPr>', part, count=1,
                              flags=re.S)
            out.append(part)
        return ''.join(out)

    t = re.sub(r'<w:tr>.*?</w:tr>|<w:tr .*?</w:tr>', fix_row, t, flags=re.S)
    if len(rows) <= 30:
        last = t.rindex('<w:tr')
        t = t[:last].replace('<w:pPr><w:pStyle w:val="TableText',
                             '<w:pPr><w:keepNext/><w:pStyle w:val="TableText') + t[last:]
        t = t.replace('<w:pPr><w:keepNext/><w:pStyle w:val="TableTextSmall" />',
                      '<w:pPr><w:pStyle w:val="TableTextSmall" /><w:keepNext/>')
        t = t.replace('<w:pPr><w:keepNext/><w:pStyle w:val="TableText" />',
                      '<w:pPr><w:pStyle w:val="TableText" /><w:keepNext/>')
    t = t.replace('<w:trPr>', '<w:trPr><w:cantSplit/>')
    t = re.sub(r'<w:tr>(?!<w:trPr>)', '<w:tr><w:trPr><w:cantSplit/></w:trPr>', t)
    return t + '<w:p><w:pPr><w:spacing w:before="0" w:after="60"/></w:pPr></w:p>'


d = re.sub(r'<w:tbl>(?:(?!<w:tbl>).)*?</w:tbl>', fix_table, d, flags=re.S)
assert 'QQRULEQQ' not in d

d = d.replace(FIG + os.sep, '')  # image descriptions: file name only

# schema order fixes for pandoc/texmath output
d = d.replace('<m:rPr><m:nor /><m:sty m:val="p" /></m:rPr>', '<m:rPr><m:nor /></m:rPr>')
d = re.sub(r'<m:rPr><m:sty m:val="(\w+)" /><m:scr m:val="([\w-]+)" /></m:rPr>',
           r'<m:rPr><m:scr m:val="\2" /><m:sty m:val="\1" /></m:rPr>', d)
d = re.sub(r'<w:tblPr><w:tblStyle w:val="Table" />(<w:tblW [^>]*/>)(<w:tblLayout [^>]*/>)(<w:tblLook [^>]*/>)'
           r'<w:jc w:val="center" /></w:tblPr>',
           r'<w:tblPr><w:tblStyle w:val="Table" />\1<w:jc w:val="center" />\2\3</w:tblPr>', d)
D_ORDER = ['begChr', 'sepChr', 'endChr', 'grow', 'shp', 'ctrlPr']


def fix_dpr(m):
    kids = re.findall(r'<m:(\w+)(?: [^>]*)?/>', m.group(1))
    els = re.findall(r'<m:\w+(?: [^>]*)?/>', m.group(1))
    if len(els) != len(kids) or any(k not in D_ORDER for k in kids):
        return m.group(0)
    return '<m:dPr>' + ''.join(e for _, e in sorted(zip(kids, els), key=lambda x: D_ORDER.index(x[0]))) + '</m:dPr>'


d = re.sub(r'<m:dPr>((?:<m:\w+(?: [^>]*)?/>)*)</m:dPr>', fix_dpr, d)
d = d.replace('QQTABQQ', '</w:t><w:tab/><w:t xml:space="preserve">')
assert 'QQTABQQ' not in d

# merge runs of upright letters in equations (\mathrm{Drop} arrives one letter per run)
UP = '<m:r><m:rPr><m:sty m:val="p" /></m:rPr><m:t>'
prev = None
while prev != d:
    prev = d
    d = re.sub(re.escape(UP) + r'([A-Za-z]+)</m:t></m:r>' + re.escape(UP) + r'([A-Za-z]+)</m:t></m:r>',
               lambda m: UP + m.group(1) + m.group(2) + '</m:t></m:r>', d)

open(dpath, 'w', encoding='utf8').write(d)
opath = os.path.join(out_dir, 'word', 'styles.xml')
ost = open(opath, encoding='utf8').read()
open(opath, 'w', encoding='utf8').write(re.sub(r'/>\s*&gt;', '/>', ost))
cpath = os.path.join(out_dir, '[Content_Types].xml')
ct = open(cpath, encoding='utf8').read()
if 'Extension="png"' not in ct:
    ct = re.sub(r'(<Types [^>]*>)', r'\1<Default Extension="png" ContentType="image/png"/>', ct, count=1)
    open(cpath, 'w', encoding='utf8').write(ct)
spath = os.path.join(out_dir, 'word', 'settings.xml')
st = open(spath, encoding='utf8').read()
ns = re.search(r'<w:settings ([^>]*)>', st).group(1)
mathpr = re.search(r'<m:mathPr>.*?</m:mathPr>', st, flags=re.S).group(0)
clr = re.search(r'<w:clrSchemeMapping [^>]*/>', st).group(0)
st = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:settings %s><w:zoom w:percent="100"/>'
      '<w:proofState w:spelling="clean" w:grammar="clean"/><w:defaultTabStop w:val="720"/>'
      '<w:characterSpacingControl w:val="doNotCompress"/>'
      '<w:footnotePr><w:footnote w:id="-1"/><w:footnote w:id="0"/></w:footnotePr>'
      '<w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" '
      'w:val="15"/></w:compat>%s%s</w:settings>') % (ns, mathpr, clr)
open(spath, 'w', encoding='utf8').write(st)
npath = os.path.join(out_dir, 'word', 'numbering.xml')
if os.path.exists(npath):
    nm = open(npath, encoding='utf8').read()
    nm = re.sub(r'<w:nsid w:val="([0-9A-Fa-f]+)"', lambda m: '<w:nsid w:val="%s"' % m.group(1).zfill(8), nm)
    open(npath, 'w', encoding='utf8').write(nm)
final = os.path.join(BUILD, 'main.docx')
if os.path.exists(final):
    os.remove(final)
with zipfile.ZipFile(final, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(out_dir):
        for f in sorted(files):
            full = os.path.join(root, f)
            z.write(full, os.path.relpath(full, out_dir))
print('wrote', final, 'equations placed:', count)
