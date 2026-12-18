"""Generate the companion sample knowledge-base files.

The PDF sample is the public GIZ / Jordan Ministry of Labour HR Manual for
Small and Medium-Sized Enterprises and lives in sample_documents/. The Word,
Markdown, Text and CSV samples are short companion documents written for this
demo topic. All content is public / fictional - nothing confidential.

Run: python scripts/create_samples.py
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "sample_documents"
SAMPLES.mkdir(exist_ok=True)


def create_docx() -> None:
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    doc.add_heading("SME HR Onboarding and Safety Guide", level=0)
    subtitle = doc.add_paragraph(
        "Companion guide for the HR Manual for Small and Medium-Sized Enterprises "
        "(GIZ / Jordan Ministry of Labour, 2019). Intended for HR officers and "
        "direct supervisors. Version 2.1, reviewed March 2024."
    )
    subtitle.runs[0].italic = True

    doc.add_heading("1. Purpose and scope", level=1)
    doc.add_paragraph(
        "This guide turns the HR manual's onboarding and occupational safety "
        "chapters into a practical checklist for micro, small and medium "
        "enterprises. It applies to every full-time and part-time employee from "
        "the moment a job offer is accepted until the end of the probation "
        "period. The HR officer owns the process; the direct supervisor owns "
        "the job-specific training and the feedback meetings."
    )
    doc.add_paragraph(
        "The guide does not replace the Labour Law. If any provision here is "
        "less favourable to the employee than the Labour Law or the enterprise "
        "bylaw, the law or bylaw prevails."
    )

    doc.add_heading("2. Preparation before day one", level=1)
    doc.add_paragraph(
        "The HR officer prepares the welcome pack at least three working days "
        "before the start date. The pack contains the organisation chart, the "
        "working-hours rule (eight hours per day and forty-eight per week), the "
        "leave policy, the penalties list, and the contact details of the HR "
        "officer and the assigned onboarding peer."
    )
    doc.add_paragraph(
        "Before the employee arrives, prepare the workstation, ID card, email "
        "account and system access. Confirm that the signed work contract has "
        "been stamped and that one original copy was handed to the employee."
    )

    table = doc.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    table.rows[0].cells[0].text = "Time"
    table.rows[0].cells[1].text = "Day-one activity"
    table.rows[0].cells[2].text = "Owner"
    agenda = [
        ("09:00", "Reception, ID card and document check", "HR officer"),
        ("09:30", "Company tour: history, values and divisions", "HR officer"),
        ("10:30", "Briefing on wage, deductions and working hours", "HR officer"),
        ("11:30", "Safety induction and fire-extinguisher demonstration", "Safety officer"),
        ("13:00", "Introduction to the team and the onboarding peer", "Direct supervisor"),
        ("14:00", "Job description and evaluation mechanism review", "Direct supervisor"),
        ("15:00", "First feedback question: what is unclear so far?", "Direct supervisor"),
    ]
    for row in agenda:
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = value

    doc.add_heading("3. Emplacement and feedback", level=1)
    doc.add_paragraph(
        "The direct supervisor reviews the job description with the new employee "
        "and explains how performance will be measured. A probationary period "
        "may not exceed three months, must be written into the contract, and "
        "the employee may pass through it only once. During probation the "
        "employee keeps all statutory leave rights."
    )
    doc.add_paragraph(
        "Feedback is scheduled two weeks after the first day, then after one "
        "month and after two months. Each meeting is documented on form HR-007 "
        "and states the milestones reached and the support needed."
    )

    doc.add_heading("4. Training and development plan", level=1)
    training = doc.add_table(rows=1, cols=3)
    training.style = "Table Grid"
    training.rows[0].cells[0].text = "Module"
    training.rows[0].cells[1].text = "Timing"
    training.rows[0].cells[2].text = "Evidence"
    for row in [
        ("Occupational safety and fire response", "Week 1", "Signed attendance sheet"),
        ("Job-specific on-the-job training", "Weeks 1-4", "Supervisor checklist"),
        ("HR policy and bylaw briefing", "Week 1", "Acknowledgement form"),
        ("Chain of command and reporting lines", "Week 2", "Organisation chart acknowledgement"),
    ]:
        cells = training.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = value

    doc.add_heading("5. Occupational safety", level=1)
    doc.add_paragraph(
        "Every new employee receives a safety induction covering injury and "
        "accident prevention, health care, fire prevention and protection, and "
        "the correct use of extinguishers. Fire extinguishers are located in "
        "the kitchen, the warehouse and beside the main electrical panel. "
        "First-aid kits are kept in the kitchen and the warehouse."
    )
    doc.add_paragraph(
        "Work injuries and near misses must be reported to the HR officer "
        "within twenty-four hours using the internal incident form. The "
        "supervisor secures the area, arranges medical help and records the "
        "incident; the HR officer keeps the report in the employee's file."
    )

    doc.add_heading("6. Employee files and records", level=1)
    doc.add_paragraph(
        "Each employee file contains the signed contract, a copy of the ID, "
        "qualification certificates, the onboarding checklist, evaluation "
        "forms and any penalty notices. Files are kept locked and are retained "
        "for five years after the employment ends. Annual satisfaction surveys "
        "are run every November and discussed with the general manager."
    )

    for paragraph in doc.paragraphs:
        for run in paragraph.runs:
            run.font.size = Pt(10.5)
    output = SAMPLES / "hr_onboarding_guide.docx"
    doc.save(output)
    print("created", output.name)


MARKDOWN = """# HR Policies FAQ

Short answers for employees and supervisors. Every answer below is taken from
the company's own HR documents (the GIZ SME HR Manual and the internal
onboarding guide). For anything not listed here, ask the HR officer.

## Working hours and overtime

**What are the normal working hours?**
Work days per week are six, with Friday as the weekly holiday. Working hours
may not exceed eight per day or forty-eight per week; meal and rest time is not
counted. [giz2019 manual, page 40]

**How is overtime paid?**
Overtime with the employee's approval is paid at not less than 125% of the
normal wage. Work on a weekly holiday, a religious feast or a public holiday is
paid at not less than 150% of the normal wage. Overtime must be assigned by the
manager and approved in writing. [giz2019 manual, page 41]

**Can working hours be extended for stock-taking?**
Yes. For the yearly inventory, balance sheet and final accounts, hours may be
extended for up to thirty days in a year and up to ten hours per day, with
overtime pay. [giz2019 manual, page 40]

## Leave

**How much annual leave do employees get?**
Fourteen days with full pay per year of service. This becomes twenty-one days
after five successive years of service. Public holidays, religious feasts and
weekly holidays falling inside the leave are not counted as annual leave.
[giz2019 manual, page 41]

**What is the probationary period?**
If the contract provides for probation it may not exceed three months, the wage
may not be below the minimum wage, and the employee undergoes probation only
once. All Labour Law leaves still apply during probation. [giz2019 manual, page 25]

**What is the maternity leave?**
Ten weeks of fully paid maternity leave before and after delivery, with at
least six weeks after delivery. A working woman may also take unpaid leave of
up to one year to care for her children, and paid nursing breaks of up to one
hour per day for one year after delivery. [giz2019 manual, page 42]

**How much sick leave is allowed?**
Fourteen days with full pay per year based on a report from a physician
approved by management. It may be renewed for another fourteen days for an
in-hospital patient; for enterprises with fewer than twenty employees an
approved physician's report is accepted, and for larger enterprises a special
medical committee report is required. [giz2019 manual, page 42]

**Is paternity leave paid?**
Yes. Employees are entitled to three days of paid paternity leave.
[giz2019 manual, page 43]

**What other leaves exist?**
Fourteen fully paid days for an approved labour education course, one unpaid
leave of up to four months for approved university or college study, and an
unpaid leave of up to two years to accompany a spouse working outside the
governorate or abroad. Pilgrimage leave is fully paid, granted once after five
successive years of service. [giz2019 manual, pages 42-43]

## Pay and evaluation

**When must wages be paid?**
The wage must be paid within seven days from the start of the month. Paying
below the minimum wage or discriminating by gender for work of equal value can
lead to a fine of 500 to 1,000 JDs. [giz2019 manual, page 40 and page 23]

**How often are performance reviews held?**
The enterprise evaluates employees every three months and once or twice a
year. New employees are evaluated three months after appointment using the
standard form HR-007. [giz2019 manual, page 30]

**How do I prepare for a new employee's first day?**
The HR officer prepares the welcome pack at least three working days in
advance, with the organisation chart, working hours, leave policy and penalty
list. The first-day agenda starts at 09:00 with ID and document checks.
[hr_onboarding_guide.docx, paragraph 4 and table 1, row 2]

## Discipline and safety

**What limits apply to disciplinary fines?**
No fine may exceed three days' wage per month, and dismissal may not exceed
three days in a month. No action may be taken more than fifteen days after the
contravention. The employee may object to the labour inspector within one week
of being notified. [giz2019 manual, page 42]

**What should I do after a work injury?**
Report the injury or near miss to the HR officer within twenty-four hours on
the internal incident form; the supervisor secures the area and arranges
medical help. [hr_onboarding_guide.docx, paragraph 16]

**Where are the fire extinguishers?**
They are located in the kitchen, the warehouse and beside the main electrical
panel; first-aid kits are kept in the kitchen and the warehouse.
[hr_onboarding_guide.docx, paragraph 15]
"""


TEXT_NOTES = """HR HELPDESK NOTES - INTERNAL
Last updated: 12 June 2024. Owner: HR officer.

1. Leave requests
Submit the leave form at least five working days before the first day of leave.
The direct supervisor approves the dates and the HR officer records them in the
annual leave plan, which is circulated before the end of January each year.
Emergency sick leave may be reported by phone on the same day; the medical
report must follow within three working days.

2. Contract and document requests
Employees may request a copy of their signed work contract or a salary
certificate from the HR officer. The HR officer responds within two working
days and logs the request in the employee file.

3. New employee access
System access is requested by the HR officer one day before the start date.
The IT account is created with the employee's company email address. The ID
card is printed on the morning of the first day and collected from reception.

4. Escalation
Questions about pay, leave or disciplinary action go to the HR officer first.
If the issue is not resolved within five working days, the employee may contact
the labour inspector. The HR officer keeps a log of escalated questions and
reports the themes in the annual satisfaction survey.
"""


CSV_ROWS = [
    ["leave_type", "entitlement", "pay", "eligibility", "reference", "notes"],
    ["annual leave", "14 days per year; 21 days after 5 successive years", "full pay", "all employees", "hr_manual.pdf, page 41", "public holidays inside the leave are not counted"],
    ["maternity leave", "10 weeks total; at least 6 weeks after delivery", "full pay", "working women", "hr_manual.pdf, page 42", "work before the end of the post-delivery period is prohibited"],
    ["childcare leave", "up to 1 year", "unpaid", "working women", "hr_manual.pdf, page 42", "right is lost if the employee works for another employer with pay"],
    ["nursing breaks", "up to 1 hour per day for 1 year after delivery", "full pay", "working mothers", "hr_manual.pdf, page 42", "intermittent paid periods"],
    ["sick leave", "14 days per year, renewable 14 days for in-hospital care", "full pay", "all employees", "hr_manual.pdf, page 42", "approved physician report; medical committee for enterprises over 20 employees"],
    ["paternity leave", "3 days", "full pay", "all employees", "hr_manual.pdf, page 43", ""],
    ["pilgrimage leave", "once during service", "full pay", "5 successive years of service", "hr_manual.pdf, page 43", "granted only once"],
    ["labour education leave", "14 days", "full pay", "nominated by employer with a trade union", "hr_manual.pdf, page 42", "approved course only"],
    ["study leave", "up to 4 months", "unpaid", "approved university, institute or college", "hr_manual.pdf, page 43", ""],
    ["spouse relocation leave", "up to 2 years", "unpaid", "spouse moves outside the governorate or abroad", "hr_manual.pdf, page 43", "once during service"],
    ["public holidays", "days announced by the Council of Ministers", "full pay", "all employees", "hr_manual.pdf, page 43", "Christian employees also get recognised Christian holidays"],
]


def main() -> None:
    create_docx()
    (SAMPLES / "hr_policies_faq.md").write_text(MARKDOWN, encoding="utf-8")
    (SAMPLES / "hr_helpdesk_notes.txt").write_text(TEXT_NOTES, encoding="utf-8")
    with (SAMPLES / "leave_entitlements.csv").open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(CSV_ROWS)

    pdf_source = SAMPLES / "giz2019_en_hr-manual-small-and-medium-sized-enterprises.pdf"
    if not pdf_source.exists():
        print("WARNING: HR Manual PDF not found in sample_documents/")
    print("Sample documents are in", SAMPLES)


if __name__ == "__main__":
    main()
