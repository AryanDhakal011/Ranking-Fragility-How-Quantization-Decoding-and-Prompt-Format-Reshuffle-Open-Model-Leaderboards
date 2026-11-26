from dataclasses import dataclass

from .data import Item

MC_TEMPLATES = {
    "T0": (
        "The following are multiple choice questions (with answers) about {subj}.\n\n"
        "{q}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer:"
    ),
    "T1": (
        "Answer the following multiple-choice question by choosing the single best option. "
        "Respond with only the letter.\n\nQuestion: {q}\n\nOptions:\n"
        "A) {a}\nB) {b}\nC) {c}\nD) {d}\n\nThe correct answer is:"
    ),
    "T2": (
        "Question: {q}\nChoices: (A) {a} (B) {b} (C) {c} (D) {d}\n"
        "Which choice is correct? Reply with a single letter.\nAnswer: ("
    ),
    "T3": (
        "You are a careful expert test-taker. Read the question and select the correct option."
        "\n\n{q}\n\n[A] {a}\n[B] {b}\n[C] {c}\n[D] {d}\n\nSelected option:"
    ),
    "T4": (
        "Answer the following multiple-choice question by choosing the single best option. "
        "Respond with only the letter.\n\nQuestion: {q}\n\nOptions:\n"
        "A) {a}\nB) {b}\nC) {c}\nD) {d}"
    ),
    "T5": "{q}\n\n(A) {a}\n(B) {b}\n(C) {c}\n(D) {d}\n\nRespond in the format: Answer: <letter>",
}
GSM_TEMPLATES = {
    "G0": (
        "Question: {q}\nLet's think step by step. At the end, write the final numeric answer "
        'on its own line as "Final answer: <number>".\nAnswer:'
    ),
    "G1": (
        "Solve the following math word problem. Show your reasoning briefly, then end with a "
        'line of the form "#### <number>".\n\nProblem: {q}\n\nSolution:'
    ),
    "G2": '{q}\n\nPlease reason step by step and put your final answer after "Final answer:".',
}


@dataclass(frozen=True)
class Prompt:
    content: str
    chat: bool
    system: str | None
    constrained_suffix: str
    letter_choices: tuple[str, ...]
    stop: tuple[str, ...]
    max_tokens: int


def build_prompt(item: Item, template: str, no_think: str | None = None) -> Prompt:
    if template in GSM_TEMPLATES:
        content = GSM_TEMPLATES[template].format(q=item.question)
        chat = template == "G2"
        stop = () if chat else ("\n\nQuestion:", "\n\nProblem:")
        return Prompt(content, chat, None, "", (), stop, 400)
    content = MC_TEMPLATES[template].format(
        subj=item.subject, q=item.question, **dict(zip("abcd", item.options, strict=True))
    )
    if template in ("T4", "T5") and no_think == "smollm3":
        content = "/no_think\n" + content
    letters = tuple("ABCD")
    if template != "T2":
        letters += tuple(f" {letter}" for letter in letters)
    return Prompt(
        content,
        template in ("T4", "T5"),
        "You are a helpful assistant." if template == "T5" else None,
        {"T4": "The correct answer is:", "T5": "Answer:"}.get(template, ""),
        letters,
        (),
        32,
    )
