# -*- coding: utf-8 -*-
"""Title page with author details for the double-anonymized EAAI submission -> EISF_EAAI_Title_Page.docx"""
import docx
from docx.shared import Pt, Inches
d = docx.Document()
st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
for s in d.sections: s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(1)
def H(t):
    p = d.add_paragraph(); r = p.add_run(t); r.bold = True; p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(2)
def P(t):
    p = d.add_paragraph(t); p.paragraph_format.space_after = Pt(4)
p = d.add_paragraph(); r = p.add_run("Experience-Grounded Artificial Intelligence for Adaptive Engineering Decisions under Hidden Physical Change"); r.bold = True; r.font.size = Pt(16)
H("Author"); P("Leon Sandler")
H("Affiliation"); P("Independent Researcher, Northbrook, Illinois, USA")
H("Corresponding author"); P("Leon Sandler, sandler.leon@gmail.com\nORCID: https://orcid.org/0009-0007-4584-808X")
H("Acknowledgements"); P("None.")
H("CRediT authorship contribution statement"); P("Leon Sandler: Conceptualization, Methodology, Software, Formal analysis, Investigation, Visualization, Writing – original draft, Writing – review & editing.")
H("Declaration of competing interest"); P("The author declares no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.")
H("Funding"); P("This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.")
H("Data and code availability"); P("The code, all three pre-registrations (tags freeze-1, freeze-2 and freeze-3) and all result files are at https://github.com/sandlerleon/experience-informed-structural-fusion (MIT license) and archived on Zenodo (version 3.0.2: https://doi.org/10.5281/zenodo.25076774; version 2.0.1: https://doi.org/10.5281/zenodo.24893184; version 1.0.0: https://doi.org/10.5281/zenodo.24885974). The third phase uses the public Tennessee Eastman process data of Chiang, Russell and Braatz (https://github.com/camaramm/tennessee-eastman-profBraatz).")
H("Reference withheld in the anonymous manuscript"); P("Reference [7]: L. Sandler, MyUncleVision: a lattice-based framework for unsupervised anomaly discovery in images (software, version 2.0.1), Zenodo, 2026. https://doi.org/10.5281/zenodo.24871417")
d.core_properties.author = "Leon Sandler"
d.save("EISF_EAAI_Title_Page.docx"); print("ok")
