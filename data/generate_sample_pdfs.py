"""
Generates three sample legal PDFs for testing the RAG pipeline.
"""
from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak,
)
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT


OUTPUT_DIR = Path(__file__).resolve().parent / "sample_pdfs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _styles():
    base = getSampleStyleSheet()
    body = ParagraphStyle(
        name="Body", parent=base["Normal"],
        fontName="Times-Roman", fontSize=11, leading=15,
        alignment=TA_JUSTIFY, spaceAfter=10,
    )
    section = ParagraphStyle(
        name="Section", parent=base["Heading2"],
        fontName="Times-Bold", fontSize=12, leading=16,
        alignment=TA_LEFT, spaceBefore=14, spaceAfter=6,
    )
    title = ParagraphStyle(
        name="Title", parent=base["Title"],
        fontName="Times-Bold", fontSize=16, alignment=TA_LEFT, spaceAfter=18,
    )
    return body, section, title


def build(filename: str, blocks: list[tuple[str, str]]):
    """blocks is a list of (kind, text) where kind in {title, section, body, pagebreak}."""
    body, section, title = _styles()
    doc = SimpleDocTemplate(
        str(OUTPUT_DIR / filename),
        pagesize=LETTER,
        topMargin=1 * inch, bottomMargin=1 * inch,
        leftMargin=1 * inch, rightMargin=1 * inch,
    )
    story = []
    for kind, text in blocks:
        if kind == "title":
            story.append(Paragraph(text, title))
        elif kind == "section":
            story.append(Paragraph(text, section))
        elif kind == "body":
            story.append(Paragraph(text, body))
        elif kind == "pagebreak":
            story.append(PageBreak())
    doc.build(story)
    print(f"  wrote {OUTPUT_DIR / filename}")


# ---------- Document 1: Mutual NDA with Acme Logistics ----------
NDA = [
    ("title", "MUTUAL NON-DISCLOSURE AGREEMENT"),
    ("body", "This Mutual Non-Disclosure Agreement (this <b>&quot;Agreement&quot;</b>) is entered into as of 14 March 2025 (the <b>&quot;Effective Date&quot;</b>) by and between Northbridge Systems Private Limited, a company incorporated in India with its registered office at Bengaluru, Karnataka (<b>&quot;Northbridge&quot;</b>), and Acme Logistics Pvt. Ltd., a company incorporated in India with its registered office at Mumbai, Maharashtra (<b>&quot;Vendor X&quot;</b>). Northbridge and Vendor X are referred to individually as a <b>&quot;Party&quot;</b> and collectively as the <b>&quot;Parties&quot;</b>."),

    ("section", "1. DEFINITIONS"),
    ("body", "1.1 <b>&quot;Confidential Information&quot;</b> means any non-public information disclosed by one Party (the <b>&quot;Disclosing Party&quot;</b>) to the other Party (the <b>&quot;Receiving Party&quot;</b>), whether orally, in writing, or in any other tangible or intangible form, that is identified as confidential at the time of disclosure or that should reasonably be understood to be confidential given the nature of the information and the circumstances of disclosure."),
    ("body", "1.2 Confidential Information includes, without limitation, technical data, trade secrets, know-how, research, product plans, customer lists, pricing, financial information, source code, and business strategies."),

    ("section", "2. OBLIGATIONS OF THE RECEIVING PARTY"),
    ("body", "2.1 The Receiving Party shall: (a) hold the Confidential Information in strict confidence; (b) not disclose Confidential Information to any third party without the prior written consent of the Disclosing Party; and (c) use the Confidential Information solely for the purpose of evaluating or pursuing a business relationship between the Parties."),
    ("body", "2.2 The Receiving Party shall protect the Confidential Information using the same degree of care it uses to protect its own confidential information of a similar nature, but in no event less than reasonable care."),

    ("pagebreak", ""),

    ("section", "3. TERM AND TERMINATION"),
    ("body", "3.1 This Agreement shall commence on the Effective Date and shall continue in effect for a period of three (3) years, unless earlier terminated in accordance with Section 3.2."),
    ("body", "3.2 Either Party may terminate this Agreement by providing the other Party with sixty (60) days' prior written notice. Upon termination, the obligations of confidentiality set forth in Section 2 shall survive for a period of five (5) years from the date of termination."),

    ("section", "4. RETURN OF MATERIALS"),
    ("body", "4.1 Upon the written request of the Disclosing Party or upon termination of this Agreement, the Receiving Party shall promptly return or, at the Disclosing Party's election, destroy all Confidential Information in its possession, including all copies, extracts, and summaries thereof, and shall certify such return or destruction in writing within fifteen (15) days."),

    ("section", "5. EXCLUSIONS"),
    ("body", "5.1 The obligations of confidentiality under this Agreement shall not apply to information that: (a) was already known to the Receiving Party prior to disclosure by the Disclosing Party; (b) is or becomes publicly available through no fault of the Receiving Party; (c) is rightfully received from a third party without restriction; or (d) is independently developed by the Receiving Party without use of or reference to the Confidential Information."),

    ("pagebreak", ""),

    ("section", "6. NO LICENSE OR WARRANTY"),
    ("body", "6.1 Nothing in this Agreement shall be construed as granting any license or other right to the Confidential Information except as expressly set forth herein. All Confidential Information is provided <b>&quot;as is&quot;</b> without any warranty of any kind, express or implied."),

    ("section", "7. REMEDIES"),
    ("body", "7.1 The Parties acknowledge that any breach of this Agreement may cause irreparable harm to the Disclosing Party for which monetary damages would be inadequate. Accordingly, the Disclosing Party shall be entitled to seek equitable relief, including injunctive relief, in addition to any other remedies available at law or in equity."),

    ("section", "8. GOVERNING LAW AND JURISDICTION"),
    ("body", "8.1 This Agreement shall be governed by and construed in accordance with the laws of India. Any dispute arising out of or in connection with this Agreement shall be subject to the exclusive jurisdiction of the courts of Bengaluru, Karnataka."),

    ("section", "9. ENTIRE AGREEMENT"),
    ("body", "9.1 This Agreement constitutes the entire agreement between the Parties with respect to the subject matter hereof and supersedes all prior or contemporaneous agreements, understandings, or representations, whether oral or written. No amendment to this Agreement shall be effective unless made in writing and signed by both Parties."),
]


# ---------- Document 2: Master Services Agreement ----------
MSA = [
    ("title", "MASTER SERVICES AGREEMENT"),
    ("body", "This Master Services Agreement (this <b>&quot;Agreement&quot;</b>) is entered into as of 22 January 2025 (the <b>&quot;Effective Date&quot;</b>) by and between Northbridge Systems Private Limited (<b>&quot;Northbridge&quot;</b>) and Helix Technologies LLP, a limited liability partnership registered in India with its principal office at Hyderabad, Telangana (<b>&quot;Helix&quot;</b> or <b>&quot;Service Provider&quot;</b>)."),

    ("section", "1. SERVICES"),
    ("body", "1.1 The Service Provider shall provide the services described in one or more Statements of Work (each, a <b>&quot;SOW&quot;</b>) executed by the Parties from time to time. Each SOW shall be incorporated into and form part of this Agreement."),
    ("body", "1.2 The Service Provider shall perform the Services in a professional and workmanlike manner, in accordance with industry standards and applicable laws."),

    ("section", "2. FEES AND PAYMENT"),
    ("body", "2.1 Fees for the Services shall be set forth in the applicable SOW. Unless otherwise specified, fees are exclusive of applicable taxes."),
    ("body", "2.2 Northbridge shall pay all undisputed invoices within thirty (30) days of receipt. Late payments shall accrue interest at the rate of 1.5% per month or the maximum rate permitted by law, whichever is lower."),

    ("pagebreak", ""),

    ("section", "3. TERM AND TERMINATION"),
    ("body", "3.1 This Agreement shall commence on the Effective Date and continue for an initial term of two (2) years, unless terminated earlier in accordance with this Section 3."),
    ("body", "3.2 Either Party may terminate this Agreement or any SOW for convenience upon ninety (90) days' prior written notice to the other Party."),
    ("body", "3.3 Either Party may terminate this Agreement immediately upon written notice if the other Party materially breaches this Agreement and fails to cure such breach within thirty (30) days of receiving written notice of the breach."),

    ("section", "4. CONFIDENTIALITY"),
    ("body", "4.1 Each Party shall maintain the confidentiality of the other Party's Confidential Information in accordance with the terms of any executed Non-Disclosure Agreement between the Parties, or, in the absence of such an agreement, in accordance with industry-standard practices."),

    ("section", "5. INDEMNIFICATION"),
    ("body", "5.1 The Service Provider shall indemnify, defend, and hold harmless Northbridge from and against any third-party claims, damages, liabilities, costs, and expenses (including reasonable attorneys' fees) arising from: (a) the Service Provider's negligent acts or omissions; (b) breach of this Agreement; or (c) infringement of any third-party intellectual property rights by the deliverables."),

    ("pagebreak", ""),

    ("section", "6. LIMITATION OF LIABILITY"),
    ("body", "6.1 EXCEPT FOR LIABILITIES ARISING FROM A PARTY'S INDEMNIFICATION OBLIGATIONS UNDER SECTION 5, BREACH OF CONFIDENTIALITY OBLIGATIONS, OR GROSS NEGLIGENCE OR WILFUL MISCONDUCT, EACH PARTY'S TOTAL AGGREGATE LIABILITY UNDER THIS AGREEMENT SHALL NOT EXCEED INR 2,50,00,000 (TWO CRORE FIFTY LAKH RUPEES) OR THE TOTAL FEES PAID BY NORTHBRIDGE UNDER THE APPLICABLE SOW IN THE TWELVE (12) MONTHS PRECEDING THE CLAIM, WHICHEVER IS HIGHER."),
    ("body", "6.2 IN NO EVENT SHALL EITHER PARTY BE LIABLE FOR ANY INDIRECT, INCIDENTAL, CONSEQUENTIAL, SPECIAL, OR PUNITIVE DAMAGES, INCLUDING LOSS OF PROFITS, REVENUE, OR DATA, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGES."),

    ("section", "7. INTELLECTUAL PROPERTY"),
    ("body", "7.1 Each Party shall retain all right, title, and interest in and to its pre-existing intellectual property. Subject to payment of all fees, all deliverables created specifically for Northbridge under a SOW shall, upon delivery and payment, be assigned to Northbridge."),

    ("section", "8. INSURANCE"),
    ("body", "8.1 The Service Provider shall maintain, at its own expense, professional liability insurance with minimum coverage of INR 5,00,00,000 (Five Crore Rupees) per occurrence and in the aggregate, throughout the term of this Agreement."),

    ("section", "9. GOVERNING LAW"),
    ("body", "9.1 This Agreement shall be governed by the laws of India. Any disputes shall be resolved by arbitration conducted in Bengaluru under the Arbitration and Conciliation Act, 1996."),
]


# ---------- Document 3: Data Processing Addendum ----------
DPA = [
    ("title", "DATA PROCESSING ADDENDUM"),
    ("body", "This Data Processing Addendum (the <b>&quot;Addendum&quot;</b>) is entered into as of 5 February 2025 between Northbridge Systems Private Limited (the <b>&quot;Controller&quot;</b>) and Cygnus Cloud Services Inc., a company incorporated in Delaware, USA (the <b>&quot;Processor&quot;</b>). This Addendum supplements and forms part of the underlying Master Services Agreement between the Parties dated 1 December 2024."),

    ("section", "1. DEFINITIONS"),
    ("body", "1.1 Capitalised terms used but not defined in this Addendum shall have the meaning given to them in the Digital Personal Data Protection Act, 2023 (DPDP Act) and the General Data Protection Regulation (GDPR), as applicable."),
    ("body", "1.2 <b>&quot;Personal Data&quot;</b> means any information relating to an identified or identifiable natural person processed by the Processor on behalf of the Controller under the Agreement."),

    ("section", "2. SCOPE OF PROCESSING"),
    ("body", "2.1 The Processor shall process Personal Data only on documented instructions from the Controller and only for the purposes set forth in Annex A of this Addendum."),
    ("body", "2.2 The Processor shall not retain Personal Data beyond what is necessary for the performance of the Services. The default data retention period is twenty-four (24) months from the date of collection, after which the data shall be deleted or anonymised."),

    ("pagebreak", ""),

    ("section", "3. SUB-PROCESSORS"),
    ("body", "3.1 The Controller authorises the Processor to engage sub-processors listed in Annex B. The Processor shall provide the Controller with at least thirty (30) days' prior written notice of any addition or replacement of a sub-processor."),
    ("body", "3.2 The Processor shall ensure that each sub-processor is bound by data protection obligations no less protective than those in this Addendum."),

    ("section", "4. SECURITY MEASURES"),
    ("body", "4.1 The Processor shall implement appropriate technical and organisational measures to protect Personal Data, including: encryption of data in transit (TLS 1.3 or higher) and at rest (AES-256); role-based access controls; multi-factor authentication for all administrative access; regular security audits at least annually; and an information security management system aligned with ISO 27001."),

    ("section", "5. DATA BREACH NOTIFICATION"),
    ("body", "5.1 The Processor shall notify the Controller of any Personal Data breach without undue delay and in any case within seventy-two (72) hours of becoming aware of the breach. The notification shall include the nature of the breach, the categories and approximate number of data subjects affected, and the measures taken or proposed to address the breach."),

    ("pagebreak", ""),

    ("section", "6. DATA SUBJECT RIGHTS"),
    ("body", "6.1 The Processor shall, taking into account the nature of the processing, assist the Controller by appropriate technical and organisational measures, insofar as possible, in fulfilling the Controller's obligation to respond to requests for exercising data subject rights under applicable data protection laws."),
    ("body", "6.2 The Processor shall respond to all such assistance requests within ten (10) business days."),

    ("section", "7. INTERNATIONAL TRANSFERS"),
    ("body", "7.1 The Processor may transfer Personal Data outside India only to jurisdictions that have been notified by the Central Government as permitted destinations under the DPDP Act, or pursuant to Standard Contractual Clauses adopted by the European Commission where GDPR applies."),

    ("section", "8. AUDIT RIGHTS"),
    ("body", "8.1 The Controller shall have the right to audit the Processor's compliance with this Addendum no more than once per calendar year, with at least thirty (30) days' prior written notice. The Processor may, in lieu of an on-site audit, provide a recent third-party audit report (e.g., SOC 2 Type II)."),

    ("section", "9. LIABILITY"),
    ("body", "9.1 The Processor's liability for any breach of this Addendum shall be subject to the limitation of liability provisions set forth in the underlying Master Services Agreement, except to the extent that mandatory law requires otherwise."),

    ("section", "10. TERMINATION"),
    ("body", "10.1 Upon termination of the Agreement, the Processor shall, at the choice of the Controller, delete or return all Personal Data within sixty (60) days, unless retention is required by applicable law."),
]


def main():
    print(f"Writing sample PDFs to {OUTPUT_DIR}/")
    build("Mutual_NDA_VendorX.pdf", NDA)
    build("Master_Services_Agreement_Helix.pdf", MSA)
    build("Data_Processing_Addendum_Cygnus.pdf", DPA)
    print("Done.")


if __name__ == "__main__":
    main()
