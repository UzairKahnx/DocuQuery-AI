"""Generate the bundled demo knowledge-base files for DocuQuery AI.

These are short, fictional documents that demonstrate the four supported file
formats (PDF, DOCX, TXT/MD and CSV). They share a neutral "company handbook"
theme so new users can try the app without providing their own document. All
content is fictional - nothing confidential.

Run: python scripts/create_samples.py
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "sample_documents"
SAMPLES.mkdir(exist_ok=True)


def _write_docx_from_paragraphs(path, paragraphs) -> None:
    """Write a minimal valid DOCX using only the standard library (fallback)."""
    import zipfile
    from xml.sax.saxutils import escape

    def para(text):
        return (
            "<w:p><w:r><w:t xml:space=\"preserve\">"
            + escape(str(text))
            + "</w:t></w:r></w:p>"
        )

    body = "".join(para(p) for p in paragraphs)
    document = (
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
        "<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\">"
        f"<w:body>{body}<w:sectPr/></w:body></w:document>"
    )
    content_types = (
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
        "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">"
        "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>"
        "<Default Extension=\"xml\" ContentType=\"application/xml\"/>"
        "<Override PartName=\"/word/document.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/>"
        "</Types>"
    )
    rels = (
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
        "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"word/document.xml\"/>"
        "</Relationships>"
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", document)


def create_docx() -> None:
    try:
        from docx import Document
        from docx.shared import Pt
    except ImportError:
        _write_docx_from_paragraphs(
            SAMPLES / "employee_guide.docx",
            [
                "Employee Guide - Acme Enterprises",
                "A short, fictional guide demonstrating Word document support in DocuQuery AI.",
                "Working hours: 8 hours per day, 40 hours per week, Monday to Friday.",
                "Annual leave: 14 days per year, increasing to 21 days after 5 years.",
                "Sick leave: 14 days per year with an approved physician report.",
                "Remote work: up to 2 days per week after 6 months of service.",
                "Security: passwords must be at least 12 characters and changed every 90 days.",
                "Fire extinguishers are located in the kitchen and the warehouse.",
            ],
        )
        print("created employee_guide.docx")
        return

    doc = Document()
    doc.add_heading("Employee Guide - Acme Enterprises", level=0)
    subtitle = doc.add_paragraph(
        "A short, fictional guide demonstrating Word (DOCX) document support "
        "in DocuQuery AI. Intended for all employees and their supervisors. "
        "Version 2.1, reviewed March 2024."
    )
    subtitle.runs[0].italic = True

    doc.add_heading("1. Purpose and scope", level=1)
    doc.add_paragraph(
        "This guide turns the company handbook into a practical checklist for "
        "every full-time and part-time employee, from the moment a job offer is "
        "accepted to the end of the first year. The people team owns the "
        "process; the direct supervisor owns job-specific training and feedback."
    )
    doc.add_paragraph(
        "This guide does not replace local law. If any provision here is less "
        "favourable than the law or the company bylaw, the law or bylaw prevails."
    )

    doc.add_heading("2. Preparation before day one", level=1)
    doc.add_paragraph(
        "The people team prepares the welcome pack at least three working days "
        "before the start date. The pack contains the organisation chart, the "
        "working-hours rule, the leave policy and the contact details of the "
        "people team and the assigned onboarding peer."
    )
    doc.add_paragraph(
        "Before the employee arrives, prepare the workstation, ID card, email "
        "account and system access. Confirm that the signed contract has been "
        "stamped and that one original copy was handed to the employee."
    )

    table = doc.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    table.rows[0].cells[0].text = "Time"
    table.rows[0].cells[1].text = "Day-one activity"
    table.rows[0].cells[2].text = "Owner"
    agenda = [
        ("09:00", "Reception, ID card and document check", "People team"),
        ("09:30", "Company tour: history, values and divisions", "People team"),
        ("10:30", "Briefing on pay, deductions and working hours", "People team"),
        ("11:30", "Security induction and device setup", "IT team"),
        ("13:00", "Introduction to the team and the onboarding peer", "Supervisor"),
        ("14:00", "Job description and evaluation review", "Supervisor"),
        ("15:00", "First feedback question: what is unclear so far?", "Supervisor"),
    ]
    for row in agenda:
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = value

    doc.add_heading("3. Review and feedback", level=1)
    doc.add_paragraph(
        "The supervisor reviews the job description with the new employee and "
        "explains how performance will be measured. A probationary period may "
        "not exceed three months, must be written into the contract, and the "
        "employee may pass through it only once. During probation the employee "
        "keeps all statutory leave rights."
    )
    doc.add_paragraph(
        "Feedback is scheduled two weeks after the first day, then after one "
        "month and after two months. Each meeting is documented on a standard "
        "form that states the milestones reached and the support needed."
    )

    doc.add_heading("4. Training and development", level=1)
    training = doc.add_table(rows=1, cols=3)
    training.style = "Table Grid"
    training.rows[0].cells[0].text = "Module"
    training.rows[0].cells[1].text = "Timing"
    training.rows[0].cells[2].text = "Evidence"
    for row in [
        ("Security and data protection", "Week 1", "Signed attendance sheet"),
        ("Job-specific on-the-job training", "Weeks 1-4", "Supervisor checklist"),
        ("Handbook and policy briefing", "Week 1", "Acknowledgement form"),
        ("Chain of command and reporting lines", "Week 2", "Org chart acknowledgement"),
    ]:
        cells = training.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = value

    doc.add_heading("5. Health and safety", level=1)
    doc.add_paragraph(
        "Every new employee receives a safety induction covering injury and "
        "accident prevention, health care, fire prevention and protection, and "
        "the correct use of extinguishers. Fire extinguishers are located in "
        "the kitchen, the warehouse and beside the main electrical panel. "
        "First-aid kits are kept in the kitchen and the warehouse."
    )
    doc.add_paragraph(
        "Work injuries and near misses must be reported to the people team "
        "within twenty-four hours using the internal incident form. The "
        "supervisor secures the area, arranges medical help and records the "
        "incident; the people team keeps the report in the employee file."
    )

    doc.add_heading("6. Employee files and records", level=1)
    doc.add_paragraph(
        "Each employee file contains the signed contract, a copy of the ID, "
        "qualification certificates, the onboarding checklist, evaluation "
        "forms and any penalty notices. Files are kept locked and are retained "
        "for five years after employment ends. Annual satisfaction surveys are "
        "run every November and discussed with the general manager."
    )

    for paragraph in doc.paragraphs:
        for run in paragraph.runs:
            run.font.size = Pt(10.5)
    doc.save(SAMPLES / "employee_guide.docx")
    print("created employee_guide.docx")


MARKDOWN = """# Company FAQ

Short answers for employees and supervisors, provided as a Markdown demo file
for DocuQuery AI. For anything not listed here, contact the people team.

## Working hours and overtime

**What are the normal working hours?**
Work days per week are five, with Saturday and Sunday as the weekly holiday.
Working hours may not exceed eight per day or forty per week; meal and rest
time is not counted. [company_handbook.pdf, page 40]

**How is overtime paid?**
Overtime with the employee's approval is paid at not less than 125% of the
normal wage. Work on a weekly holiday, a religious feast or a public holiday is
paid at not less than 150% of the normal wage. Overtime must be assigned by the
manager and approved in writing. [company_handbook.pdf, page 41]

**Can working hours be extended for stock-taking?**
Yes. For the yearly inventory, balance sheet and final accounts, hours may be
extended for up to thirty days in a year and up to ten hours per day, with
overtime pay. [company_handbook.pdf, page 40]

## Leave

**How much annual leave do employees get?**
Fourteen days with full pay per year of service. This becomes twenty-one days
after five successive years of service. Public holidays, religious feasts and
weekly holidays falling inside the leave are not counted as annual leave.
[company_handbook.pdf, page 41]

**What is the probationary period?**
If the contract provides for probation it may not exceed three months, the wage
may not be below the minimum wage, and the employee undergoes probation only
once. All statutory leaves still apply during probation. [company_handbook.pdf, page 25]

**What is the maternity leave?**
Ten weeks of fully paid maternity leave before and after delivery, with at
least six weeks after delivery. A working woman may also take unpaid leave of
up to one year to care for her children, and paid nursing breaks of up to one
hour per day for one year after delivery. [company_handbook.pdf, page 42]

**How much sick leave is allowed?**
Fourteen days with full pay per year based on a report from a physician
approved by management. It may be renewed for another fourteen days for an
in-hospital patient. [company_handbook.pdf, page 42]

**What other leave exists?**
Fourteen fully paid days for an approved education course, one unpaid leave of
up to four months for approved university or college study, and an unpaid leave
of up to two years to accompany a spouse working abroad. [company_handbook.pdf, pages 42-43]

## Pay and evaluation

**When must wages be paid?**
The wage must be paid within seven days from the start of the month. Paying
below the minimum wage or discriminating by gender for work of equal value can
lead to a fine of 500 to 1,000 JDs. [company_handbook.pdf, page 40 and page 23]

**How often are performance reviews held?**
The enterprise evaluates employees every three months and once or twice a
year. New employees are evaluated three months after appointment using the
standard review form. [company_handbook.pdf, page 30]

**How do I prepare for a new employee's first day?**
The people team prepares the welcome pack at least three working days in
advance, with the organisation chart, working hours, leave policy and penalty
list. The first-day agenda starts at 09:00 with ID and document checks.
[employee_guide.docx, paragraph 4 and table 1, row 2]

## Discipline and safety

**What limits apply to disciplinary fines?**
No fine may exceed three days' wage per month, and dismissal may not exceed
three days in a month. No action may be taken more than fifteen days after the
contravention. The employee may object to the labour inspector within one week
of being notified. [company_handbook.pdf, page 42]

**What should I do after a work injury?**
Report the injury or near miss to the people team within twenty-four hours on
the internal incident form; the supervisor secures the area and arranges
medical help. [employee_guide.docx, paragraph 16]

**Where are the fire extinguishers?**
They are located in the kitchen, the warehouse and beside the main electrical
panel; first-aid kits are kept in the kitchen and the warehouse.
[employee_guide.docx, paragraph 15]
"""


TEXT_NOTES = """INTERNAL HELP DESK NOTES
Last updated: 12 June 2024. Owner: People team.

1. Leave requests
Submit the leave form at least five working days before the first day of leave.
The direct supervisor approves the dates and the people team records them in the
annual leave plan, which is circulated before the end of January each year.
Emergency sick leave may be reported by phone on the same day; the medical
report must follow within three working days.

2. Contract and document requests
Employees may request a copy of their signed contract or a salary certificate
from the people team. The people team responds within two working days and logs
the request in the employee file.

3. New employee access
System access is requested by the people team one day before the start date.
The IT account is created with the employee's company email address. The ID
card is printed on the morning of the first day and collected from reception.

4. Escalation
Questions about pay, leave or disciplinary action go to the people team first.
If the issue is not resolved within five working days, the employee may contact
the labour inspector. The people team keeps a log of escalated questions and
reports the themes in the annual satisfaction survey.
"""


CSV_ROWS = [
    ["leave_type", "entitlement", "pay", "eligibility", "reference", "notes"],
    ["annual leave", "14 days per year; 21 days after 5 successive years", "full pay", "all employees", "company_handbook.pdf, page 41", "public holidays inside the leave are not counted"],
    ["maternity leave", "10 weeks total; at least 6 weeks after delivery", "full pay", "working women", "company_handbook.pdf, page 42", "work before the end of the post-delivery period is prohibited"],
    ["childcare leave", "up to 1 year", "unpaid", "working women", "company_handbook.pdf, page 42", "right is lost if the employee works for another employer with pay"],
    ["nursing breaks", "up to 1 hour per day for 1 year after delivery", "full pay", "working mothers", "company_handbook.pdf, page 42", "intermittent paid periods"],
    ["sick leave", "14 days per year, renewable 14 days for in-hospital care", "full pay", "all employees", "company_handbook.pdf, page 42", "approved physician report; medical committee for enterprises over 20 employees"],
    ["paternity leave", "3 days", "full pay", "all employees", "company_handbook.pdf, page 43", ""],
    ["study leave", "up to 4 months", "unpaid", "approved university, institute or college", "company_handbook.pdf, page 43", ""],
    ["public holidays", "days announced by the Council of Ministers", "full pay", "all employees", "company_handbook.pdf, page 43", "recognised religious holidays are also observed"],
]


def create_pdf() -> None:
    """Write a small valid one-page PDF with no external dependencies."""
    lines = [
        "Company Handbook - Demo Document",
        "",
        "This is a fictional handbook generated for DocuQuery AI to demonstrate",
        "PDF document support. Ask the assistant about the policies below.",
        "",
        "1. Working hours: 8 hours per day, 40 hours per week, Monday to Friday.",
        "2. Annual leave: 14 days per year, increasing to 21 days after 5 years.",
        "3. Sick leave: 14 days per year with an approved physician report.",
        "4. Remote work: up to 2 days per week after 6 months of service.",
        "5. Security: passwords must be at least 12 characters.",
    ]
    escaped = []
    for line in lines:
        safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        escaped.append(f"({safe}) Tj T*")
    stream = "BT /F1 11 Tf 14 TL 50 760 Td\n" + "\n".join(escaped) + "\nET"

    objects = []
    objects.append("<< /Type /Catalog /Pages 2 0 R >>")
    objects.append("<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
    objects.append(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        "/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
    )
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

    parts = ["%PDF-1.4\n"]
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len("".join(parts)))
        parts.append(f"{number} 0 obj\n{body}\nendobj\n")
    xref_pos = len("".join(parts))
    parts.append(f"xref\n0 {len(objects) + 1}\n")
    parts.append("0000000000 65535 f \n")
    for offset in offsets[1:]:
        parts.append(f"{offset:010d} 00000 n \n")
    parts.append(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    )
    (SAMPLES / "company_handbook.pdf").write_bytes("".join(parts).encode("latin-1"))
    print("created company_handbook.pdf")


def main() -> None:
    create_pdf()
    create_docx()
    (SAMPLES / "company_faq.md").write_text(MARKDOWN, encoding="utf-8")
    (SAMPLES / "helpdesk_notes.txt").write_text(TEXT_NOTES, encoding="utf-8")
    (SAMPLES / "company_handbook.md").write_text(
        "# Company Handbook - Demo Document\n\n"
        "A short, fictional handbook demonstrating Markdown document support in "
        "DocuQuery AI. Ask the assistant about the policies below.\n\n"
        "## 1. Working hours\n"
        "Employees work 8 hours per day, 40 hours per week, Monday to Friday.\n\n"
        "## 2. Annual leave\n"
        "Employees receive 20 days of paid annual leave per calendar year, "
        "increasing to 25 days after 3 years of service. Unused leave may be "
        "carried over, up to a maximum of 5 days.\n\n"
        "## 3. Remote work\n"
        "Employees may work remotely up to 2 days per week after completing 6 "
        "months of service, with supervisor approval.\n\n"
        "## 4. Security\n"
        "Passwords must be at least 12 characters and changed every 90 days. "
        "Never share passwords with colleagues. Report incidents within 24 hours.\n\n"
        "## 5. Expenses\n"
        "Work-related expenses up to $500 per month are reimbursable with a "
        "valid receipt and supervisor approval.\n",
        encoding="utf-8",
    )
    with (SAMPLES / "benefits.csv").open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(CSV_ROWS)
    print("Sample documents are in", SAMPLES)


if __name__ == "__main__":
    main()
