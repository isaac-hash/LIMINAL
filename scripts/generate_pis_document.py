"""
Generates the Sheffield Hallam University Participant Information Sheet (PIS)
specifically filled for the LIMINAL research project.
"""

import zipfile
import xml.etree.ElementTree as ET

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
ET.register_namespace('w', W_NS)

def create_element(name):
    return ET.Element(f"{{{W_NS}}}{name}")

def make_run(text, bold=False, italic=False):
    r = create_element('r')
    if bold or italic:
        rPr = ET.SubElement(r, f"{{{W_NS}}}rPr")
        if bold:
            ET.SubElement(rPr, f"{{{W_NS}}}b")
        if italic:
            ET.SubElement(rPr, f"{{{W_NS}}}i")
    t = ET.SubElement(r, f"{{{W_NS}}}t")
    t.text = text
    t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    return r

def make_para(runs=None, style=None, space_before=0, space_after=120, bullet=False):
    p = create_element('p')
    pPr = ET.SubElement(p, f"{{{W_NS}}}pPr")
    
    if style:
        pStyle = ET.SubElement(pPr, f"{{{W_NS}}}pStyle")
        pStyle.set(f"{{{W_NS}}}val", style)
        
    spacing = ET.SubElement(pPr, f"{{{W_NS}}}spacing")
    if space_before:
        spacing.set(f"{{{W_NS}}}before", str(space_before))
    if space_after:
        spacing.set(f"{{{W_NS}}}after", str(space_after))
        
    if bullet:
        ind = ET.SubElement(pPr, f"{{{W_NS}}}ind")
        ind.set(f"{{{W_NS}}}left", "720")
        ind.set(f"{{{W_NS}}}hanging", "360")
        # Add bullet symbol run
        b_r = create_element('r')
        b_t = ET.SubElement(b_r, f"{{{W_NS}}}t")
        b_t.text = "• "
        b_t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
        p.append(b_r)

    if runs:
        for r_item in runs:
            if isinstance(r_item, str):
                p.append(make_run(r_item))
            elif isinstance(r_item, tuple):
                text = r_item[0]
                bold = len(r_item) > 1 and r_item[1]
                italic = len(r_item) > 2 and r_item[2]
                p.append(make_run(text, bold=bold, italic=italic))
            elif isinstance(r_item, ET.Element):
                p.append(r_item)
    return p

def build_pis_document():
    src_docx = "Participant Information Sheet 22-23.docx"
    out_docx = "Participant_Information_Sheet_LIMINAL.docx"
    
    with zipfile.ZipFile(src_docx, 'r') as z:
        tree = ET.fromstring(z.read('word/document.xml'))
        body = tree.find(f"{{{W_NS}}}body")
        sectPr = body.find(f"{{{W_NS}}}sectPr")
        
        # Remove all existing paragraphs/tables from body
        for child in list(body):
            if child != sectPr:
                body.remove(child)
                
        # Define document content
        paras = []
        
        # Document Title
        paras.append(make_para([("SHEFFIELD HALLAM UNIVERSITY", True)], style="Heading1", space_before=100, space_after=80))
        paras.append(make_para([("PARTICIPANT INFORMATION SHEET", True)], style="Heading1", space_before=40, space_after=140))
        paras.append(make_para([
            ("Research Project: ", True),
            ("LIMINAL: Evaluating Latent Working Memory, Adaptive Gating, and External Scratchpad Dynamics in Neural Reasoning Architectures", False, True)
        ], style="Normal", space_after=180))

        # Legal Basis
        paras.append(make_para([("1. Legal Basis for Research", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("Sheffield Hallam University undertakes research as part of its function for the community under its legal status. Data protection legislation allows us to use personal data for research with appropriate safeguards in place under the legal basis of public tasks that are in the public interest. A full statement of your rights can be found at: "),
            ("www.shu.ac.uk/about-this-website/privacy-policy/privacy-notices/privacy-notice-for-research", False, True),
            (". All University research is independently reviewed to ensure that participants are treated appropriately and their rights are strictly respected. This study has undergone ethical scrutiny and received ethical approval under Sheffield Hallam University Research Ethics Committee (UREC 2 proforma for low-risk research, Reference: [Insert Ethics Ref / Student ID]). Further information on university research governance can be accessed at: "),
            ("www.shu.ac.uk/research/excellence/ethics-and-integrity", False, True),
            (".")
        ], space_after=140))

        # Opening Statement & Purpose
        paras.append(make_para([("2. Invitation and Purpose of the Research", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("You are cordially invited to participate in an evaluation study for a postgraduate research dissertation conducted within the Department of Computing at Sheffield Hallam University. ")
        ], space_after=100))
        paras.append(make_para([
            ("Modern Large Language Models (LLMs) solve complex multi-step reasoning problems by generating explicit natural-language tokens, termed Chain-of-Thought (CoT). While effective, natural-language CoT incurs substantial computational overhead, scales linearly in latency, and leaks intermediate reasoning traces. Recent foundational work (such as Meta's Coconut architecture) demonstrates that reasoning can occur directly in continuous latent spaces. However, existing continuous-thought architectures largely recycle transformer hidden states without maintaining an inspectable, persistent working memory, leading to representation collapse and opacity. ")
        ], space_after=100))
        paras.append(make_para([
            ("The LIMINAL project investigates an alternative paradigm: a modular neural architecture that couples an internal graph-structured working memory with an external, inspectable latent workspace regulated by learned adaptive read/write gates. The purpose of this evaluation is to gather expert stakeholder feedback from potential beneficiaries (computer scientists, AI/ML practitioners, and researchers) regarding the interpretability, algorithmic trade-offs, and practical deployment viability of latent workspace reasoning compared to standard token-based methods.")
        ], space_after=140))

        # Why Asked to Take Part
        paras.append(make_para([("3. Why Have You Asked Me to Take Part?", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("You have been invited to participate because you possess knowledge, educational background, or professional experience in computer science, software engineering, artificial intelligence, or data science. As a potential user, developer, or researcher of neural reasoning systems, your perspective is vital in evaluating whether latent working memory provides transparent, interpretable, and practical benefits over black-box or discrete token methods. Approximately 6 to 10 participants with computing and AI backgrounds are being recruited for this evaluation study.")
        ], space_after=140))

        # Do I Have to Take Part?
        paras.append(make_para([("4. Do I Have to Take Part?", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("No. Participation is entirely voluntary. It is completely up to you to decide whether or not to participate. You are provided with this Information Sheet to keep. If you decide to take part, you will be asked to confirm your informed consent electronically prior to accessing the evaluation survey. Even after commencing the survey, you remain free to withdraw at any time before submitting your responses without giving any reason and without penalty or negative consequence. You may also skip any individual question you do not wish to answer.")
        ], space_after=140))

        # What Will I Be Required to Do?
        paras.append(make_para([("5. What Will I Be Required to Do?", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("You will be asked to complete a brief, structured online evaluation questionnaire. The questionnaire will present: ")
        ], space_after=80))
        paras.append(make_para([
            ("A concise conceptual diagram illustrating the LIMINAL dual-memory architecture (internal graph state coupled with an external latent workspace).", False)
        ], bullet=True, space_after=60))
        paras.append(make_para([
            ("Visualised empirical benchmarking results across multi-hop reasoning tasks (e.g. ProsQA, ProntoQA, CLUTRR), contrasting internal-only baseline models against models equipped with external latent working memory.", False)
        ], bullet=True, space_after=60))
        paras.append(make_para([
            ("Diagnostic inspectability artefacts, including latent memory slot activation heatmaps, write-gate dynamics, and causal ablation findings across reasoning steps.", False)
        ], bullet=True, space_after=80))
        paras.append(make_para([
            ("Following these visualisations, you will be invited to respond to several 5-point Likert-scale statements and optional qualitative feedback prompts evaluating: (a) architectural interpretability, (b) the trade-off between latent computation and explicit token generation, and (c) practical barriers and opportunities for integrating latent working memory into real-world AI pipelines. No audio/video recording, biometric data capture, or physical testing is involved.")
        ], space_after=140))

        # Where Will This Take Place?
        paras.append(make_para([("6. Where Will This Take Place?", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("The study takes place entirely online. You can complete the survey remotely on any web browser using a desktop computer, laptop, tablet, or smartphone at a time and location of your own choosing (e.g., your home or private study space). No travel or in-person attendance is required.")
        ], space_after=140))

        # How Often & Duration
        paras.append(make_para([("7. How Often Will I Have to Take Part, and for How Long?", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("You will only need to participate once. Completing the online evaluation survey takes approximately 15 to 20 minutes in total. There are no repeat visits, follow-up testing sessions, or recurring commitments.")
        ], space_after=140))

        # Deception
        paras.append(make_para([("8. Is Deception Involved in the Study?", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("No deception is involved in this study. All details regarding the model architecture, experimental benchmarks, empirical findings, and study objectives are described truthfully and transparently from the outset.")
        ], space_after=140))

        # Risks / Disadvantages
        paras.append(make_para([("9. Are There Any Possible Risks or Disadvantages in Taking Part?", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("There are no foreseeable risks, discomforts, or disadvantages associated with taking part. The study involves low-risk, desk-based computer science evaluation tasks reviewing anonymised charts and providing technical feedback. No sensitive, distressing, or personally intrusive questions are asked. The only investment is approximately 15–20 minutes of your time.")
        ], space_after=140))

        # Benefits
        paras.append(make_para([("10. What Are the Possible Benefits of Taking Part?", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("While there is no monetary compensation, you will gain early insights into cutting-edge neuro-symbolic and continuous latent reasoning architectures that advance beyond standard autoregressive LLMs. Your contributions will directly inform the architectural refinement and validation of working memory mechanisms in artificial intelligence.")
        ], space_after=140))

        # Opportunity to Discuss
        paras.append(make_para([("11. When Will I Have the Opportunity to Discuss My Participation?", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("You may ask questions or discuss your participation with the student researcher or the academic supervisor at any time before, during, or after completing the survey using the contact details provided below. A concluding debriefing summary is provided upon survey submission.")
        ], space_after=140))

        # Confidentiality & Anonymity
        paras.append(make_para([("12. Will Anyone Be Able to Connect Me with What Is Recorded and Reported?", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("No. Survey responses are collected completely anonymously. The survey does not collect names, student/staff ID numbers, IP addresses, or location data. If you voluntarily provide an email address to request a summary of final findings, your contact detail will be severed from your responses immediately and stored in a separate, encrypted file. All reported findings in the dissertation and academic publications will be presented in aggregate form or as anonymous quotations, ensuring individual participants cannot be identified.")
        ], space_after=140))

        # Responsibility & Access
        paras.append(make_para([("13. Who Will Be Responsible for Information and Who Will Have Access?", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("Sheffield Hallam University acts as the Data Controller. The principal student researcher and the designated academic project supervisor in the Department of Computing have primary responsibility for the secure handling of collected data. Only the researcher, the supervisor, and appointed university academic examiners will have access to the raw, anonymised survey dataset. No commercial entities or third parties will be granted access.")
        ], space_after=140))

        # Data Retention & Disposal
        paras.append(make_para([("14. What Will Happen to the Information When the Study Is Over?", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("All digital survey data will be stored securely on Sheffield Hallam University's managed network storage (F-drive / OneDrive for Business protected by multi-factor authentication). In accordance with University Research Ethics and Data Management regulations, data will be retained securely for a minimum of 1 year post-examination and degree conferral, after which all files will be permanently and securely deleted.")
        ], space_after=140))

        # Use of Findings
        paras.append(make_para([("15. How Will You Use What You Find Out?", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("The findings will be analysed and presented as an empirical evaluation chapter in the student's postgraduate dissertation. They may also be incorporated into peer-reviewed academic conference or journal submissions and departmental research presentations. Complete anonymity is guaranteed throughout all dissemination channels.")
        ], space_after=140))

        # Study Duration
        paras.append(make_para([("16. How Long Is the Whole Study Likely to Last?", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("The overarching research dissertation runs from October 2026 to May 2027. The participant evaluation survey phase will remain open for approximately 3 to 4 weeks during the evaluation testing window.")
        ], space_after=140))

        # Finding Out About Results
        paras.append(make_para([("17. How Can I Find Out About the Results of the Study?", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("A summary of the overall research results and evaluation outcomes will be prepared upon completion of the project. If you wish to receive a copy of this summary, you can contact the student researcher directly via email or provide an optional email address in the designated debrief section of the online survey.")
        ], space_after=160))

        # Contact Details
        paras.append(make_para([("18. Research Team & Contact Details", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("If you have any questions, require clarification, or wish to discuss any aspect of the study, please contact: ")
        ], space_after=80))
        paras.append(make_para([
            ("Student Researcher: ", True),
            ("[Insert Student Name], Postgraduate Researcher in Computing")
        ], bullet=True, space_after=40))
        paras.append(make_para([
            ("Email: ", True),
            ("[Insert Student Email Address]@hallam.shu.ac.uk")
        ], bullet=True, space_after=40))
        paras.append(make_para([
            ("Academic Project Supervisor: ", True),
            ("[Insert Supervisor Name], Department of Computing")
        ], bullet=True, space_after=40))
        paras.append(make_para([
            ("Email: ", True),
            ("[Insert Supervisor Email Address]@shu.ac.uk")
        ], bullet=True, space_after=80))
        paras.append(make_para([
            ("Department of Computing, College of Business, Technology and Engineering (BTE), Sheffield Hallam University, Howard Street, Sheffield, S1 1WB.")
        ], space_after=140))

        # Institutional Oversight & Complaints
        paras.append(make_para([("19. University Governance, Data Protection & Complaints", True)], style="Heading2", space_before=160, space_after=80))
        paras.append(make_para([
            ("You should contact the Sheffield Hallam University Data Protection Officer (DPO) if: ")
        ], space_after=60))
        paras.append(make_para([("You have a query about how your data is used by the University;", False)], bullet=True, space_after=40))
        paras.append(make_para([("You would like to report a data security concern; or", False)], bullet=True, space_after=40))
        paras.append(make_para([("You would like to complain about how the University has handled your data.", False)], bullet=True, space_after=60))
        paras.append(make_para([("Email: ", True), ("DPO@shu.ac.uk", False, True)], space_after=100))
        
        paras.append(make_para([
            ("You should contact the Head of Research Ethics (Dr Mayur Ranchordas) if: ")
        ], space_after=60))
        paras.append(make_para([("You have concerns with how the research was undertaken or how you were treated as a participant.", False)], bullet=True, space_after=60))
        paras.append(make_para([("Email: ", True), ("ethicssupport@shu.ac.uk", False, True)], space_after=100))
        paras.append(make_para([
            ("Postal Address: ", True),
            ("Sheffield Hallam University, Howard Street, Sheffield, S1 1WB | Telephone: 0114 225 5555")
        ], space_after=120))

        # Append all paragraphs to body
        for p in paras:
            body.append(p)
            
        # Re-append sectPr at the very end
        body.append(sectPr)

        new_xml = ET.tostring(tree, encoding='utf-8')
        
        # Write to new docx by copying all other files and replacing document.xml
        with zipfile.ZipFile(out_docx, 'w', zipfile.ZIP_DEFLATED) as out_z:
            for item in z.infolist():
                if item.filename == 'word/document.xml':
                    out_z.writestr(item, new_xml)
                else:
                    out_z.writestr(item, z.read(item.filename))
                    
    print(f"Successfully generated {out_docx}")

if __name__ == '__main__':
    build_pis_document()

