# lerobot-data-quality

Question: which measurable properties of a robot demonstration dataset predict
the real-robot success of a policy trained on it?

## How to work with me
- I am learning this codebase. Before writing code, explain your plan in a few
  sentences and wait for my OK.
- Small steps: one module or one script per change, then stop. One commit per step.
- Explain each new concept (KD-tree, standardisation, Wilcoxon test...) in 2-3
  plain sentences the first time it appears.
- Keep explanations short. No long documents.

## Rules
- Python 3.12, uv for everything (`uv add`, `uv run`). Tests with pytest.
- Videos may be read for analysis but never committed. No frames or clips in
  the repo, posts or emails: the footage belongs to Dream Machines. Only
  derived numbers and our own figures are published.
- Never commit data or caches. results/ holds only small CSVs and figures.
- Our numbers in README or RESEARCH.md come from a script in analysis/.
  Numbers quoted from a source (e.g. the Dream Machines blog) are marked
  with that source.
- Dream Machines wording: "Idea suggested by Dream Machines (Zurich); built
  independently on their public dataset and robot URDF." Never "collaboration".
- No phone numbers or private details in any file.
- Work on a branch. I review and merge pull requests myself.
