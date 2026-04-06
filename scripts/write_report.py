"""Write compact experimental report into Two_heads_v2.docx after P2."""

from docx import Document
from docx.shared import Pt, Inches
from docx.oxml.ns import qn

DOC_PATH = r"C:\Users\Kinson\Desktop\RL\Project\Two_heads_v2.docx"

doc = Document(DOC_PATH)

# Remove all paragraphs and tables after P2 (paragraph index 23)
body = doc.element.body
paras = list(body.iterchildren())
# Find P2 paragraph
p2_idx = None
para_count = 0
for i, elem in enumerate(paras):
    if elem.tag.endswith('}p'):
        if elem.text and 'P2' in elem.text:
            p2_idx = i
        # Also check runs
        for run in elem.iterchildren():
            for t in run.iterchildren():
                if t.text and 'P2' in t.text:
                    p2_idx = i
        para_count += 1

# Remove everything after P2, but preserve sectPr (section properties)
found_p2 = False
to_remove = []
for elem in paras:
    if found_p2:
        # Keep section properties
        if elem.tag.endswith('}sectPr'):
            continue
        to_remove.append(elem)
    if elem.tag.endswith('}p'):
        text = ''.join(t.text or '' for t in elem.iter() if t.text)
        if 'P2' in text:
            found_p2 = True

for elem in to_remove:
    body.remove(elem)


def add(text, bold=False):
    p = doc.add_paragraph()
    run = p.add_run(text)
    if bold:
        run.bold = True
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    return p


def blank():
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)


def add_table(headers, rows):
    """Add a compact table."""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    try:
        table.style = 'Table Grid'
    except KeyError:
        pass  # style not available in this doc
    # Header row
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
    # Data rows
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            table.rows[i + 1].cells[j].text = str(val)
    return table


# ═══════════════════════════════════════════════════════════
blank()

add("Experimental Setup", bold=True)
blank()

add(
    "We implement the three architectures described above and evaluate them "
    "on two complementary benchmarks:"
)
blank()

add(
    "ALFWorld (Shridhar et al., 2021) provides 134 solvable text-based "
    "household tasks across six types with increasing horizon and "
    "constraint density: pick_and_place (24), look_at_obj_in_light (18), "
    "pick_clean_then_place (31), pick_heat_then_place (23), "
    "pick_cool_then_place (21), and pick_two_obj_and_place (17). The "
    "agent observes only its current location and must navigate rooms, "
    "manipulate objects, and complete multi-step goals under partial "
    "observability."
)
blank()

add(
    "ScienceWorld (Wang et al., 2022) provides longer-horizon science "
    "experiment tasks (e.g., boiling water, growing plants) with hidden "
    "state variables (temperature, chemical phase) that the agent must "
    "infer. This benchmark tests belief quality on truly unobservable "
    "state, complementing ALFWorld\u2019s spatial partial observability."
)
blank()

add(
    "Architecture A (ReAct) uses a sliding window of K=10 recent "
    "action\u2013observation pairs as implicit memory; its belief is the "
    "last Thought. Architecture B (ReAct+Memory) adds a structured store "
    "(max 50 entries / 2000 tokens) with three entry types: world_state, "
    "subgoal_progress, and constraint; top-5 entries are retrieved by "
    "TF-IDF each step. Architecture C (Two-Agent) separates an "
    "Observer-Planner (maintains structured belief: world state, subgoal, "
    "plan, constraints) from an Executor (sees only the belief + current "
    "observation). The Observer-Planner receives action\u2013observation "
    "pairs so it can detect execution failures."
)
blank()

add(
    "Ground-truth world state is extracted from TextWorld\u2019s internal "
    "fact predicates to compute belief F1 independent of task success. "
    "We track tokens and LLM calls per step for budget comparability. "
    "Pilot runs use Claude Haiku 4.5; formal experiments will use Claude "
    "Sonnet 4 (temperature=0)."
)
blank()

add("Rationale", bold=True)
blank()

add(
    "If B outperforms A, explicit memory helps without role separation. "
    "If C outperforms B under matched budget, role specialization adds "
    "value beyond memory. If A matches C on short tasks but C dominates "
    "on long tasks, belief quality is the bottleneck as horizon grows. "
    "If any architecture achieves high belief F1 but low task success "
    "(or vice versa), belief quality is not sufficient (or not necessary) "
    "for performance."
)
blank()

add("Preliminary Results", bold=True)
blank()

add(
    "Pilot results on two ALFWorld task types using Claude Haiku 4.5:"
)
blank()

add("Table 1: pick_and_place_simple \u2014 \u201cPut a mug on the desk.\u201d", bold=True)
add_table(
    ["Agent", "Win", "Steps", "Tokens", "LLM Calls", "Belief F1"],
    [
        ["ReAct", "Yes", "9", "11,468", "9", "0.032"],
        ["ReAct+Memory", "Yes", "9", "14,850", "9", "0.025"],
        ["TwoAgent", "Yes", "8", "17,650", "16", "0.076"],
    ],
)
blank()

add(
    "All agents succeed on this short-horizon task. TwoAgent uses one "
    "fewer step and achieves the highest belief F1, but at 1.5\u00d7 "
    "the token cost. The gap is minimal because the task requires no "
    "complex state tracking."
)
blank()

add(
    "Table 2: look_at_obj_in_light \u2014 \u201cExamine the alarmclock "
    "with the desklamp.\u201d",
    bold=True,
)
add_table(
    ["Agent", "Win", "Steps", "Tokens", "LLM Calls", "Belief F1"],
    [
        ["ReAct", "Yes", "6", "6,268", "6", "0.046"],
        ["ReAct+Memory", "No", "15", "26,409", "15", "0.070"],
        ["TwoAgent", "Yes", "8", "21,148", "16", "0.123"],
    ],
)
blank()

add(
    "This task requires discovering that the desklamp cannot be picked "
    "up, so the alarmclock must be brought to it. ReAct succeeds in 6 "
    "steps via implicit trial-and-error. TwoAgent succeeds in 8 steps: "
    "its Observer-Planner detects the constraint and revises the plan. "
    "ReAct+Memory correctly records the constraint but cannot infer the "
    "alternative strategy."
)
blank()

add("Key Findings", bold=True)
blank()

add(
    "(1) Action\u2013observation feedback is essential. Without seeing "
    "the Executor\u2019s actions, the Observer-Planner repeated "
    "\u201cexamine desk 1\u201d nine times. Adding action\u2013result "
    "pairs resolved this immediately (15+ steps \u2192 6-step success)."
)
blank()

add(
    "(2) Memory write strategy matters as much as capacity. Requiring "
    "explicit constraint entries when outcomes deviate from intent "
    "improved memory quality, but did not suffice for task success\u2014"
    "the bottleneck shifted from memory to reasoning."
)
blank()

add(
    "(3) Belief quality and task success are correlated but not "
    "equivalent. TwoAgent has the highest F1 across tasks; ReAct has "
    "the lowest F1 but succeeds through trial-and-error. Better belief "
    "is neither necessary nor sufficient\u2014it must be paired with "
    "effective plan revision. Full-scale experiments across all 134 tasks "
    "using Sonnet 4 will test whether this pattern holds at scale."
)

doc.save(DOC_PATH)
print("Done.")
