# -*- coding: utf-8 -*-
"""Anonymous version of the EAAI manuscript (double-anonymized review): PDF and Word, built in manuscript/_anon.
Removes the author block, the CRediT statement and the links to the author's repository and archives, and withholds the
reference to the author's own software.    python make_anonymous.py [pandoc.exe]"""
import glob, io, os, re, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); A = os.path.join(HERE, "_anon")
os.makedirs(A, exist_ok=True)
for f in glob.glob(os.path.join(HERE, "part_*.tex")) + glob.glob(os.path.join(HERE, "tab_*.tex")) + glob.glob(os.path.join(HERE, "fig_*.p*")) \
        + [os.path.join(HERE, x) for x in ("main_eaai.tex", "abstract_eaai.txt", "references.bib", "numeric.csl", "make_word.py")]:
    if not f.endswith(".py") or f.endswith("make_word.py"):
        shutil.copy(f, A)
rd = lambda n: io.open(os.path.join(A, n), encoding="utf-8").read()
def wr(n, s): io.open(os.path.join(A, n), "w", encoding="utf-8", newline="\n").write(s)
s = rd("main_eaai.tex")
s, n1 = re.subn(r"\\author\{.*?\}\n\\ead\{.*?\}\n\\address\{.*?\}\n", "", s)
s, n2 = re.subn(r"\\section\*\{CRediT authorship contribution statement\}\n.*?\n\n", "", s, flags=re.S)
i = s.index("The code, "); j = s.index("\\section*{Declaration of generative AI")
s = s[:i] + ("The code, all three pre-registrations and all result files are openly available in a public repository and archived with DOIs. The links identify the author "
             "and are withheld for anonymous review; they are given on the title page.\n\n") + s[j:]
assert n1 == 1 and n2 == 1, (n1, n2)
wr("main_eaai.tex", s)
for f in glob.glob(os.path.join(A, "part_*.tex")):
    b = os.path.basename(f); t = rd(b)
    t = t.replace("in the spirit of MyUncleVision's orientation and composition channels", "in the spirit of the orientation and composition channels of earlier structural anomaly-detection software \\citep{MyUncleVision}")
    wr(b, t.replace("\\citep{MyUncleVision}", "\\citep{AnonSoftware}"))
b = rd("references.bib")
b, n3 = re.subn(r"@misc\{MyUncleVision,.*?\n", "@misc{AnonSoftware, author={{Anonymous}}, title={Software for unsupervised structural anomaly detection in images (details withheld for anonymous review)}, year={2026}}\n", b)
assert n3 == 1
wr("references.bib", b)
run = lambda *c: subprocess.run(c, cwd=A, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for x in ("main_eaai.aux", "main_eaai.bbl"):
    if os.path.exists(os.path.join(A, x)): os.remove(os.path.join(A, x))
run("pdflatex", "-interaction=nonstopmode", "main_eaai.tex"); run("bibtex", "main_eaai")
for _ in range(3): run("pdflatex", "-interaction=nonstopmode", "main_eaai.tex")
log = io.open(os.path.join(A, "main_eaai.log"), encoding="latin-1").read()
print("LaTeX errors", len(re.findall(r"^!", log, re.M)), "undefined", len(re.findall("undefined", log)), re.findall(r"Output written.*", log))
subprocess.check_call([sys.executable, os.path.join(A, "make_word.py")] + sys.argv[1:], cwd=A)
shutil.copy(os.path.join(A, "main_eaai.pdf"), os.path.join(A, "EISF_EAAI_Manuscript_Anonymous.pdf"))
shutil.copy(os.path.join(A, "EISF_EAAI_Manuscript.docx"), os.path.join(A, "EISF_EAAI_Manuscript_Anonymous.docx"))
