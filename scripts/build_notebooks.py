"""Build the teaching notebooks from reviewable, versionable lesson sources.

This overwrites notebook files. Do not run after starting the exercises unless
your edited notebooks have been backed up. Validation never invokes this script.
"""
from pathlib import Path
from textwrap import dedent
import nbformat as nbf

from course_basics import LESSONS as BASICS
from course_attention import LESSONS as ATTENTION
from course_structure import LESSONS as STRUCTURE
from pytorch_drills import DRILLS

ROOT = Path(__file__).resolve().parents[1]
LESSONS = BASICS + ATTENTION + STRUCTURE


def clean(text):
    return dedent(text).strip() + "\n"


def md(text):
    return nbf.v4.new_markdown_cell(clean(text))


def code(text, tags=()):
    return nbf.v4.new_code_cell(clean(text), metadata={"tags": list(tags)})


SETUP = '''
import math
import torch
import matplotlib.pyplot as plt

plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False,
                     'axes.spines.right': False, 'font.size': 10})


def softmax(logits):
    """Normalize the token axis in demonstrations and baseline comparisons."""
    return torch.softmax(logits, dim=-1)


def assert_tensor_close(actual, expected, **kwargs):
    assert isinstance(actual, torch.Tensor), 'Expected a torch.Tensor'
    if not isinstance(expected, torch.Tensor):
        expected = actual.new_tensor(expected)
    torch.testing.assert_close(actual, expected, **kwargs)


def assert_tensor_equal(actual, expected):
    assert_tensor_close(actual, expected, rtol=0, atol=0)


def assert_ids(actual, expected):
    assert isinstance(actual, torch.Tensor), 'Expected a torch.Tensor'
    assert actual.ndim == 1 and actual.dtype == torch.long, 'Expected one-dimensional torch.long IDs/counts'
    assert_tensor_equal(actual, expected)


def assert_independent(source, result):
    if source.numel() and result.numel():
        assert source.untyped_storage().data_ptr() != result.untyped_storage().data_ptr(), (
            'The result must not share backing storage with its input')


def run_when_implemented(thunk, success_message):
    """Skip unfinished exercises, but never suppress a failed assertion."""
    try:
        thunk()
    except NotImplementedError as error:
        print('Exercise not implemented yet:', error)
    else:
        print(success_message)

print('Ready. PyTorch:', torch.__version__)
'''

TEST_SETUP = """from unittest import TestCase

expect_raises = TestCase().assertRaises
"""


def build_lesson(index, lesson):
    axis, drill, drill_code = DRILLS[index]
    expects_errors = "with expect_raises(" in lesson["tests"]
    expected_error_notes = (
        "**Expected errors:** An invalid-input call inside `with expect_raises(ValueError):` "
        "passes when your function raises `ValueError`; the test catches it and continues. "
        "A normal return or a different exception fails that check. A `ValueError` outside "
        "the block is unexpected and stays visible.\n\n"
    ) if expects_errors else ""
    previous = f"[Previous]({LESSONS[index-1]['slug']}.ipynb)" if index else "Start here"
    following = f"[Next]({LESSONS[index+1]['slug']}.ipynb)" if index+1 < len(LESSONS) else "Course complete"
    title = f"""
    # {index+1:02d}. {lesson['title']}

    **Priority:** {lesson['priority']} · **Challenge:** {lesson['difficulty']} · **Time:** {lesson['minutes']} minutes

    **Prerequisites:** {lesson['prerequisites']}.

    **Design decision:** {axis}.

    [Course guide](../README.md) · {previous} · {following}

    By the end, you should be able to explain this policy's assumptions, trace a concrete
    retention decision, implement its exact contract from scratch, and discuss memory,
    runtime, and quality tradeoffs in an interview.
    """
    hints = "## Progressive hints\n\nTry the tests before opening these.\n\n"
    for i, hint in enumerate(lesson["hints"], 1):
        hints += f"<details><summary>Hint {i}</summary>\n\n{hint}\n\n</details>\n\n"
    interview = "## Interview rehearsal\n\nAnswer aloud before expanding the discussion.\n\n"
    for question, answer in lesson["interview"]:
        interview += f"**{question}**\n\n<details><summary>Discussion</summary>\n\n{answer}\n\n</details>\n\n"
    interview += "Explain your implementation's time and space costs, including output copies. "
    interview += "State one workload on which it fails and one change you would evaluate.\n"
    sources = "## Research connections\n\n"
    for label, url, description in lesson["sources"]:
        sources += f"- [{label}]({url}): {description}\n"
    sources += "\nThese are primary-source reading links. Exercises have their own explicit contracts; "
    sources += "they do not claim benchmark reproduction or paper-equivalent behavior.\n"

    cells = [
        md(title), md("## The concept\n\n" + lesson["lesson"]), code(SETUP, ["setup"]),
        md("## Trace it by hand\n\n" + lesson["example"]),
        code(lesson["demo"], ["teaching-demo"]),
        md("## Predict before coding\n\n" + lesson["predict"] +
           "\n\nWrite your prediction below and explain which assumption determines the outcome."),
        md("*Your prediction and explanation:*\n\n…"),
        md("## PyTorch warm-up\n\n" + drill +
           "\n\nPredict the result, run the cell, then make the suggested change. The example is separate from the challenge."),
        code(drill_code, ["pytorch-warmup"]),
        md("## Coding challenge\n\n" + lesson["problem"] +
           "\n\n**Before writing code:** state your invariant and work the example by hand. "
           "Use PyTorch tensor operations and ordinary Python control flow; don't convert tensors "
           "to other array libraries. Positions refer to sequence locations, not vocabulary IDs "
           "or local cache offsets. Position and index tensors use `torch.long`; scalar arguments "
           "marked Python int or float are ordinary numbers. Unless stated otherwise, tensor "
           "inputs are on the same device, floating tensors share a dtype, gradients are not "
           "required, and outputs preserve dtype and device. Treat the assumptions above as "
           "guarantees from the caller; implement only the validation explicitly requested. "
           "The tests run on CPU."),
        code(lesson["starter"], ["exercise"]),
        md("## Test your implementation\n\nThese are executable specifications, including boundaries and adversarial cases. "
           "Read a failed assertion as a clue to a violated contract. They check policy mechanics, "
           "not language-model quality.\n\n" + expected_error_notes +
           "After editing the exercise cell, rerun that cell and the "
           "two cells below. Write one additional counterexample of your own."),
        code((TEST_SETUP + "\n" if expects_errors else "") + lesson["tests"] +
             "\n\ndef test_my_case():\n    \"\"\"Add a test that would fail for a plausible wrong solution.\"\"\"\n    pass", ["tests"]),
        code("def run_tests():\n    test_exercise()\n    test_my_case()\n\n\nrun_when_implemented(run_tests, 'All exercise tests passed.')", ["test-runner"]),
        md("## Put the policy in context\n\nRun this lab after your tests pass. Change a budget, score pattern, "
           "or schedule and explain the observed behavior. The lab calls **your** functions."),
        code(lesson["lab"] + "\nrun_when_implemented(run_lab, 'Lab completed.')", ["integration-lab"]),
        md("**Lab notes:** What changed? What did the measurements actually establish? "
           "Which conclusion would require a real model or hardware benchmark?\n\n…"),
        md(hints), md("## Systems implications and failure modes\n\n" + lesson["systems"]),
        md(interview),
        md("## Stretch exercise\n\n" + lesson["extensions"] +
           "\n\n**Mastery check:** implement the core function again in a blank file without hints, "
           "explain its invariants, and design a test that would fail if two aligned arrays "
           "were gathered inconsistently (or, for allocation/training, if the objective were updated incorrectly)."),
        md(sources),
    ]
    # Keep published cell IDs after removing the overview and moving the concept ahead of setup.
    cell_numbers = [0, 3, 2, *range(4, len(cells) + 1)]
    for number, cell in zip(cell_numbers, cells, strict=True):
        cell["id"] = f"{lesson['slug']}-{number:02d}"
    return nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "eviction_course": {"version": 2, "framework": "pytorch", "reference_symbols": lesson["functions"],
                            "priority": lesson["priority"]},
    })


def main():
    output = ROOT / "notebooks"
    output.mkdir(exist_ok=True)
    for i, lesson in enumerate(LESSONS):
        notebook = build_lesson(i, lesson)
        nbf.validate(notebook)
        nbf.write(notebook, output / f"{lesson['slug']}.ipynb")
    print(f"Built {len(LESSONS)} notebooks in {output}")


if __name__ == "__main__":
    main()
