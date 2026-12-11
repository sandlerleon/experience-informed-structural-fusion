# -*- coding: utf-8 -*-
"""Word version of the EAAI manuscript (main_eaai.tex) with pandoc.

The LaTeX build (main_eaai.aux) supplies the numbers of sections, tables, figures, equations and the proposition, so the
Word file carries the same numbering and cross-references as the PDF.  The sources are flattened into one temporary
file in which:
  * every \\ref / \\eqref is replaced by its number from the .aux file;
  * displayed equations get their number written after the formula (pandoc cannot number equations);
  * table and figure captions start with "Table N." / "Figure N.";
  * section headings carry their numbers (\\paragraph headings stay unnumbered, as in the PDF);
  * the proposition and its proof become ordinary paragraphs; keywords are separated by semicolons;
  * figures use the PNG versions.
Citations are formatted by pandoc's citeproc with a numeric style (numeric.csl), numbered in order of first citation.

    python make_word.py [pandoc.exe] -> EISF_EAAI_Manuscript.docx   (run after the LaTeX build)"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PANDOC = sys.argv[1] if len(sys.argv) > 1 else os.path.expandvars(r"%LOCALAPPDATA%\Pandoc\pandoc.exe")


def read(name):
    p = os.path.join(HERE, name if os.path.splitext(name)[1] else name + ".tex")
    return open(p, encoding="utf-8").read()


def flatten(s):
    def rep(m):
        name = m.group(1)
        return flatten(read(name if name.endswith(".txt") else name))
    return re.sub(r"\\input\{([^}]+)\}", rep, s)


def labels():
    out = {}
    for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", open(os.path.join(HERE, "main_eaai.aux"), encoding="utf-8").read()):
        out[m.group(1)] = m.group(2).replace("~", " ")
    return out


def main():
    L = labels()
    s = flatten(read("main_eaai"))
    body = s[s.index("\\begin{document}") + len("\\begin{document}"):s.index("\\end{document}")]
    pre = s[:s.index("\\begin{document}")]
    newcmds = "\n".join(l for l in pre.splitlines() if l.startswith(("\\newcommand", "\\renewcommand{\\num")))

    # --- front matter
    fm = body[body.index("\\begin{frontmatter}"):body.index("\\end{frontmatter}") + len("\\end{frontmatter}")]
    title = re.search(r"\\title\{(.+?)\}\n", fm).group(1)
    anon = "\\author{" not in fm                      # anonymous version (make_anonymous.py): no author block
    author = "" if anon else re.search(r"\\author\{(.+?)\}", fm).group(1)
    email = "" if anon else re.search(r"\\ead\{(.+?)\}", fm).group(1)
    addr = "" if anon else re.search(r"\\address\{(.+?)\}", fm).group(1)
    abstract = re.search(r"\\begin\{abstract\}(.+?)\\end\{abstract\}", fm, re.S).group(1).strip()
    kw = re.search(r"\\begin\{keyword\}(.+?)\\end\{keyword\}", fm, re.S).group(1).strip().replace("\\sep", ";")
    kw = re.sub(r"\s*;\s*", "; ", kw)
    front = ("%s\n\nCorresponding author: %s\n\n\\section*{Abstract}\n%s\n\n\\noindent\\textbf{Keywords:} %s\n"
             % (addr, email, abstract, kw))
    if anon:
        front = front[front.index("\\section*{Abstract}"):]
    body = body.replace(fm, front)

    # --- equations: number every displayed equation in order (as LaTeX does) and check against the .aux numbers
    n = [0]

    def eq(m):
        env, content = m.group(1), m.group(2)
        lab = re.findall(r"\\label\{([^}]+)\}", content)
        content = re.sub(r"\\label\{[^}]+\}", "", content)
        if env == "align":
            rows = [r for r in re.split(r"\\\\", content) if r.strip()]
            outr = []
            for r in rows:
                if "\\nonumber" in r or "\\notag" in r:
                    outr.append(r.replace("\\nonumber", "").replace("\\notag", ""))
                else:
                    n[0] += 1
                    outr.append(r.rstrip().rstrip(",") + r" \qquad (%d)" % n[0])
            num = n[0]
            content = " \\\\ ".join(outr)
            out = "\\begin{align*}%s\\end{align*}" % content.replace("&", "")
        else:
            n[0] += 1
            num = n[0]
            out = "\\begin{equation*}%s \\qquad (%d)\\end{equation*}" % (content.rstrip(), num)
        for l in lab:
            assert L.get(l) == str(num), (l, L.get(l), num)
        return out
    body = re.sub(r"\\begin\{(equation|align)\}(.*?)\\end\{\1\}", eq, body, flags=re.S)

    # --- floats: caption prefixes from the label of each float
    def flt(m):
        env, content = m.group(1), m.group(2)
        lab = re.search(r"\\label\{([^}]+)\}", content)
        num = L[lab.group(1)] if lab else "?"
        word = "Table" if env == "table" else "Figure"
        content = re.sub(r"\\caption\{", "\\\\caption{%s %s. " % (word, num), content, count=1)
        content = re.sub(r"\\label\{[^}]+\}", "", content)
        return "\\begin{%s}%s\\end{%s}" % (env, content, env)
    body = re.sub(r"\\begin\{(table|figure)\}(?:\[[^\]]*\])?(.*?)\\end\{\1\}", flt, body, flags=re.S)

    # --- proposition and proof
    body = re.sub(r"\\begin\{proposition\}\[([^\]]+)\]\\label\{([^}]+)\}",
                  lambda m: "\\noindent\\textbf{Proposition %s (%s).} " % (L[m.group(2)], m.group(1)), body)
    body = body.replace("\\end{proposition}", "\n")
    body = body.replace("\\begin{proof}", "\\noindent\\emph{Proof.} ").replace("\\end{proof}", " $\\square$\n")

    # --- section numbering (numbered \section / \subsection; appendix sections are lettered)
    sec, sub, app = [0], [0], [False]
    out, pos = [], 0
    for m in re.finditer(r"\\appendix|\\(section|subsection)(\*?)\{((?:[^{}]|\{[^{}]*\})*)\}(\\label\{[^}]+\})?", body):
        out.append(body[pos:m.start()]); pos = m.end()
        if m.group(0) == "\\appendix":
            app[0] = True; sec[0] = 0; continue
        kind, star, text = m.group(1), m.group(2), m.group(3)
        if star:
            out.append("\\%s*{%s}" % (kind, text)); continue
        if kind == "section":
            sec[0] += 1; sub[0] = 0
            num = ("Appendix %s." % chr(64 + sec[0])) if app[0] else "%d." % sec[0]
        else:
            sub[0] += 1
            num = ("%s.%d." % (chr(64 + sec[0]), sub[0])) if app[0] else "%d.%d." % (sec[0], sub[0])
        if m.group(4):
            l = m.group(4)[7:-1]
            exp = L[l]
            assert exp.rstrip(".") in num.rstrip(".") or num.startswith("Appendix"), (l, exp, num)
        out.append("\\%s*{%s %s}" % (kind, num, text))
    out.append(body[pos:]); body = "".join(out)

    # --- cross-references
    body = re.sub(r"\\eqref\{([^}]+)\}", lambda m: "(%s)" % L[m.group(1)], body)
    body = re.sub(r"Appendix~\\ref\{([^}]+)\}", lambda m: L[m.group(1)], body)
    body = re.sub(r"\\ref\{([^}]+)\}", lambda m: L[m.group(1)], body)
    assert "\\ref{" not in body

    # --- figures: PNG versions
    body = re.sub(r"(\\includegraphics(?:\[[^\]]*\])?\{fig_[A-Za-z0-9_]+)\.pdf\}", r"\1.png}", body)
    body = body.replace("\\linenumbers", "")
    body = re.sub(r"\\bibliographystyle\{[^}]+\}\s*\\bibliography\{[^}]+\}", "", body)

    doc = ("\\documentclass{article}\n\\usepackage{amsmath,amssymb}\n%s\n\\title{%s}\n%s\n\\date{}\n\\begin{document}\n\\maketitle\n%s\n\\end{document}\n"
           % (newcmds, title, "" if anon else "\\author{%s}" % author, body))
    tmp = os.path.join(HERE, "_word_flat.tex")
    open(tmp, "w", encoding="utf-8").write(doc)
    out = os.path.join(HERE, "EISF_EAAI_Manuscript.docx")
    subprocess.check_call([PANDOC, tmp, "-f", "latex", "-t", "docx", "--citeproc", "--bibliography=references.bib", "--csl=numeric.csl",
                           "--resource-path=.", "-M", "reference-section-title=References", "-o", out], cwd=HERE)
    os.remove(tmp)
    print("equations", n[0], "->", out)


if __name__ == "__main__":
    main()
