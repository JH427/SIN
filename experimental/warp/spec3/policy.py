"""Causal proposal controls for verification-only fixed-length experiments."""

from itertools import permutations

ARMS = ("wide", "brake", "burst")
ORDERS = tuple(permutations(ARMS))
COUNT = 42
CASES = {
    "prose": (
        "Three people brought different objects to the lost property office on Tuesday. The first, an elderly diver, insisted that",
        "Before the city voted on the orchard proposal the treasurer disclosed two recurring expenses that nobody had considered:",
        "The field biologist marked the edge of the migration corridor with colored string. Two weeks later she returned to find",
        "Explain the difference between a forecast being reliable and being informative. Use two examples from an amateur sailing club.\n",
    ),
    "language": (
        "駅前の古い映画館が閉館する日、最後の上映を見に来た人たちに小さな封筒が配られた。中には",
        "Los vecinos organizaron una exposición de fotografías tomadas desde las ventanas de sus casas. La imagen que ganó el primer premio mostraba",
        "Составьте краткую памятку для посетителей заповедника, которые впервые идут по тропе вдоль болот. Укажите три основные опасности.\n",
        "पहली बार नाव चलाना सीखने वाले बच्चों के लिए झील के किनारे लगाए गए सूचना पत्र पर लिखा था कि",
    ),
    "code": (
        "# Return the inclusive integer ranges from the first list that do not intersect any interval of the second list. Both inputs are sorted.\ndef disjoint_from(left, right):\n",
        "// Store the median of the last five nonzero samples. Before the window fills return None.\nstruct Filter { history: [u32; 5], size: usize, next: usize }\nimpl Filter {\n    fn observe(&mut self, sample: u32) -> Option<u32> {\n",
    ),
    "regular": (
        "".join(f"labels[{i}] = format_label(items[{i}]);\n" for i in range(9)),
        "".join(f"<tr><td>{i}</td><td>item_{i}</td></tr>\n" for i in range(7)),
    ),
}


def order(index, turn):
    return ORDERS[(index + turn) % len(ORDERS)]


class Control:
    """No oracle access. Called after a target check, never on prefill."""

    def __init__(self, name):
        if name not in ARMS[1:]:
            raise ValueError("unknown control")
        self.name = name
        self.debt = 0
        self.window = 0
        self.prefix = 8192
        self.threshold = 1.0
        self.hits = self.checks = self.proposals = self.active = 0

    def verified(self, drafts, answers):
        if len(answers) != len(drafts) + 1:
            raise ValueError("verification size")
        self.checks += 1
        self.proposals += len(drafts)
        self.active += int(self.threshold > 1 or self.prefix > 8192)
        hits = 0
        for proposal, actual in zip(drafts, answers):
            if proposal != actual:
                break
            hits += 1
        self.hits += hits
        wasted = len(drafts) - hits
        if self.name == "brake":
            # Charge only the rejected suffix after the first wrong guess;
            # shortening can't save the first proposal of an ordinary check.
            self.debt = max(0, min(6, self.debt + 2 * max(0, wasted - 1) - 1 - hits))
            self.threshold = 1 + 0.25 * self.debt
        else:
            # Only a correction, not any hypothetical future target row,
            # can suggest paying for more candidates on the next checks.
            self.window = max(0, self.window - 1)
            if not self.window:
                self.prefix = 8192
            if wasted and 8192 <= answers[hits] < 65536:
                self.prefix = max(self.prefix, 1 << answers[hits].bit_length())
                self.window = 2
