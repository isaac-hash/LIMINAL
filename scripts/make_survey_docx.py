"""Write docs/survey/LIMINAL_survey_for_import.docx: the participant-facing survey, laid out for Microsoft Forms
"Quick import" (numbered questions, options on their own lines). Minimal .docx written with zipfile (no python-docx).

Usage: python scripts/make_survey_docx.py
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[1] / "docs" / "survey" / "LIMINAL_survey_for_import.docx"
AGREE = ["Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"]

LINES: list[tuple[str, str]] = []   # (style, text): "Title", "Heading1", "Normal"


def h(t):
    LINES.append(("Heading1", t))


def p(t):
    LINES.append(("Normal", t))


def q(n, text, options=None):
    LINES.append(("Normal", f"{n}. {text}"))
    for k, o in enumerate(options or []):
        LINES.append(("Normal", f"{chr(65 + k)}. {o}"))   # lettered options: what Quick import reads as choices
    LINES.append(("Normal", ""))


LINES.append(("Title", "LIMINAL: expert evaluation of a latent graph reasoning model"))
p("Thank you for considering this study. It takes about 15 to 20 minutes, entirely online.")

h("Participant information and consent")
p("This study is part of an MSc Computing Research Project at Sheffield Hallam University. It asks computing and AI "
  "researchers and practitioners to evaluate LIMINAL, a small neural model that answers multi-step reasoning questions "
  "inside an internal graph of 'slots' instead of writing out its reasoning as text, as large language models do.")
p("You will see short descriptions and charts of the model's results and answer rating-scale and optional free-text "
  "questions. There are no foreseeable risks.")
p("Responses are anonymous: no names, email addresses or IP addresses are collected. Please do not include personal or "
  "identifying details in your free-text answers. You may stop at any time before submitting. Because responses are "
  "anonymous, a submitted response cannot be identified and withdrawn afterwards.")
p("The University undertakes research as part of its function for the community under its legal status. Data protection "
  "allows us to use personal data for research with appropriate safeguards in place under the legal basis of public tasks "
  "that are in the public interest. Full statement of your rights: "
  "www.shu.ac.uk/about-this-website/privacy-policy/privacy-notices/privacy-notice-for-research. "
  "Ethics approval reference: [ETHICS REFERENCE].")
p("Researcher: [STUDENT NAME AND UNIVERSITY EMAIL]. Supervisor: [SUPERVISOR NAME AND EMAIL]. "
  "Data Protection Officer: DPO@shu.ac.uk. Concerns about how the research was conducted: ethicssupport@shu.ac.uk. "
  "Full participant information sheet: [LINK].")
q(1, "Consent: please confirm each statement to take part.",
  ["I have read the participant information and had the chance to ask questions.",
   "I understand that taking part is voluntary and that I can stop at any time before submitting.",
   "I understand that my anonymous responses will be used in a dissertation and possibly in academic publications.",
   "I am 18 or over and agree to take part."])

h("About you")
q(2, "Which best describes your current role?",
  ["Postgraduate student (computing/AI)", "PhD student or researcher", "Academic staff",
   "Industry ML/AI practitioner", "Software engineer", "Other"])
q(3, "How many years of experience do you have with machine learning or AI?",
  ["Under 1", "1-2", "3-5", "6-10", "More than 10"])
for i, t in enumerate(["Chain-of-thought reasoning in large language models", "Graph neural networks (GNNs)",
                       "Latent or continuous reasoning (for example Coconut)",
                       "External memory architectures (for example memory networks)"]):
    q(4 + i, f"How familiar are you with: {t}?", ["Not familiar", "Slightly familiar", "Moderately familiar", "Very familiar"])

h("What LIMINAL is")
p("Figure 1 shows the architecture. ProsQA, the benchmark used, asks questions such as 'Is Tom a zorpus or a bompus?' "
  "about a graph of made-up concepts. LIMINAL gives each concept its own slot, turns each fact into an arrow between "
  "slots, and repeats the same reasoning step several times, so the information 'reached from Tom' spreads one hop per "
  "step. It then compares the two options. It is small (about 70,000 parameters, against 124 million for the GPT-2 "
  "model used by Coconut). Important: LIMINAL is given the facts already parsed, while Coconut reads the text.")
p("Optional: Figure 9 shows a worked example, step by step.")
q(8, "After reading the description, how well do you understand how LIMINAL reaches an answer? "
     "(1 = not at all, 5 = completely)", ["1", "2", "3", "4", "5"])

h("Results")
p("Figures 2 to 5 and 8 show the results. On the official ProsQA test LIMINAL answers 500 of 500 questions correctly "
  "on each of 3 training runs; a breadth-first search over the same facts also scores 100%, and Coconut's published "
  "result from text is 97.0%. A standard graph neural network (GIN-max) ties LIMINAL on most tests.")
stmts = ["The results are presented clearly enough for me to judge them.",
         "The comparison with the baselines (GIN-max, breadth-first search, no store) is fair.",
         "Reaching 100% on ProsQA with parsed facts says little about reasoning from natural language.",
         "The external store adds something a model without memory could not do on the paged task.",
         "A model of this size (about 70,000 parameters) is a credible alternative for structured multi-step reasoning.",
         "The limitations of these results are stated clearly."]
for i, t in enumerate(stmts):
    q(9 + i, f"How far do you agree: {t}", AGREE)
q(15, "(Optional) What, if anything, would make these results more convincing to you?")

h("Inspecting the reasoning")
p("Figure 6 shows, for one real question, which concepts the model marks as reached at each step. Figure 7 shows what "
  "happens to accuracy when the model's external store is damaged.")
stmts2 = ["Figure 6 lets me follow how the model reaches its answer.",
          "The store tests in Figure 7 are easier to check than a written chain of thought.",
          "Written chain-of-thought text is easier for me to check than these internal visualisations.",
          "The store tests in Figure 7 convince me the model actually uses its memory."]
for i, t in enumerate(stmts2):
    q(16 + i, f"How far do you agree: {t}", AGREE)
q(20, "(Optional) What would you need to see to trust or debug a model that reasons in latent space?")

h("Usefulness and adoption")
stmts3 = ["An approach like this could be useful in my field or work.",
          "Requiring the input as parsed facts (rather than text) is a serious barrier to using it.",
          "The small model size and low compute needs are a practical advantage.",
          "I would consider this kind of latent workspace for tasks over knowledge graphs or structured data."]
for i, t in enumerate(stmts3):
    q(21 + i, f"How far do you agree: {t}", AGREE)
q(25, "(Optional) What are the main barriers or risks to using this approach in practice?")
q(26, "(Optional) Any other comments on the work?")


def para(style: str, text: str) -> str:
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style != "Normal" else ""
    return f'<w:p>{ppr}<w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'


W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
doc = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {W}><w:body>' + \
      "".join(para(s, t) for s, t in LINES) + "</w:body></w:document>"
styles = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles {W}>'
          '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
          '<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:rPr><w:b/><w:sz w:val="36"/></w:rPr></w:style>'
          '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:pPr><w:outlineLvl w:val="0"/></w:pPr>'
          '<w:rPr><w:b/><w:sz w:val="28"/></w:rPr></w:style></w:styles>')
ct = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
      '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
      '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
      '<Default Extension="xml" ContentType="application/xml"/>'
      '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
      '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>')
rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
drels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
         '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
         '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>')
OUT.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("[Content_Types].xml", ct)
    z.writestr("_rels/.rels", rels)
    z.writestr("word/document.xml", doc)
    z.writestr("word/_rels/document.xml.rels", drels)
    z.writestr("word/styles.xml", styles)
print("wrote", OUT, len(LINES), "paragraphs")
