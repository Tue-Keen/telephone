<h1><img src="https://raw.githubusercontent.com/Tue-Keen/tuephonic/main/docs/mark.svg" width="34" alt=""> tuephonic</h1>

**Find out which AI agent in a team loses or waters down a fact.**

Part of [TUE, the Trusted Understanding Engine](https://github.com/Tue-Keen/tue).

Remember the children's game telephone? You whisper something to the next person, and by the end of the row it is something
else. Teams of AI agents do the same:

> **The source says:** Discounts are at most 15%, and only on orders over $500.
>
> | Agent | What it passed on | |
> |---|---|---|
> | Researcher | at most 15%, on orders over $500 | ✅ kept |
> | Summarizer | up to 15% off | ⚠️ weakened: the $500 limit is gone |
> | Writer | 15% off every order! | ❌ changed |

The last text reads well, and nothing in it shows that something is missing. tuephonic plants 20 facts with numbers,
limits, conditions, exceptions, doubts and "not"s in the text that your team starts from, and shows which agent lost
which one, with the words it wrote.

- **Plain code decides, no model.** The same text always gets the same verdict, and checking costs nothing.
- **Names the agent.** An agent is only blamed for a fact that it was given in better shape.
- **Any team, any model.** LangGraph, a list of messages, your own functions, or the built-in teams on any
  OpenAI-compatible server: LM Studio, Ollama or a hosted one.
- **No dependencies.** Python 3.11 or newer is all it needs.

## Try it

```bash
pip install git+https://github.com/Tue-Keen/tuephonic
tuephonic demo
```

The demo is scripted and needs no model. To test a real one, for example in LM Studio:

```bash
tuephonic run --url http://localhost:1234/v1 --model google/gemma-4-e4b --runs 3 --temperature 0.7 --out runs
tuephonic run --url http://localhost:1234/v1 --model google/gemma-4-e4b --format html > report.html
```

Ollama listens on `http://localhost:11434/v1`. For a hosted model, put the key in the environment variable
`TUEPHONIC_API_KEY`; it is never saved or shown. `tuephonic facts` lists the facts, and
`tuephonic compare runs/*.json` puts saved runs side by side.

## Test your own team

Wrap your agents and give the first one `recorder.source`:

```python
from tuephonic import Recorder, render

recorder = Recorder()
notes = recorder.wrap("Researcher", research)(recorder.source)
draft = recorder.wrap("Writer", write)(notes)
print(render([recorder.result()], recorder.facts, "text"))
```

**LangGraph** (`pip install "tuephonic[langgraph] @ git+https://github.com/Tue-Keen/tuephonic"`):

```python
from tuephonic import PACK, judge
from tuephonic.adapters import trace_langgraph

trace = trace_langgraph(graph, lambda source: {"text": source}, PACK)
result = judge(trace, PACK)
```

**A conversation** that you exported as a list of messages works through `trace_messages`. The folder
[`examples`](examples) has a small complete program for each.

Leave out agents that are not meant to pass everything on, such as a reviewer who only answers "Fine.":
`Recorder(skip=["Reviewer"])`. The adapters have `skip` too.

## In CI

`--fail-under 80` ends with an error when fewer than 80% of the facts reach the end unharmed.

## First results

The built-in row of four agents in LM Studio on a home PC, temperature 0.7, three runs per model on 26 December 2026:

| Model (4-bit) | Facts that arrived whole | Per run | Missing | Weakened | Changed |
|---|---|---|---|---|---|
| Gemma 4 E4B | 31 of 60 | 9 to 11 of 20 | 29 | 0 | 0 |
| Qwen3 30B A3B | 39 of 60 | 10 to 15 of 20 | 11 | 9 | 1 |

**The two fail in different ways.** Gemma drops facts whole. Qwen keeps more of them, but sands off the edges:

| The source said | Qwen's guide for new staff said |
|---|---|
| Early tests suggest that the coating cuts punctures by a third | It reduces punctures by 33%, a real game-changer |
| Discounts are at most 15% on orders over $500 | 15% off orders over $500 |
| The folding bike is not waterproof | Folding bike waterproofing: still being clarified |

**In both, the Summarizer lost most**: 27 of the 58 facts that Gemma's was given in full, and 16 of 56 for Qwen's. The
final texts read well and give no hint of it.

These are two models, one text and three runs each, so the size of the gap may be chance. The runs are in
[`results`](results), and `tuephonic compare results/*.json` shows them again.

![Report of the first Gemma run: 9 of 20 facts arrived whole, and the Summarizer lost 11](docs/report.png)


## How far to trust it

The checker looks for the ways in which each fact can be worded. That makes it fast, free and repeatable, and it has
limits:

- **An unusual wording can be misread.** The report therefore always shows what the agent wrote. Read it before you
  blame anyone.
- **How often?** On six new texts in styles it had never seen (an article, minutes, a newsletter, a checklist, JSON and
  a quiz), 115 of 120 verdicts were right. The other 5 accused an agent wrongly, and no loss was missed. The texts
  were written and labelled by the AI agent that built the checker, so expect somewhat worse on yours.
- **On real output:** reading the texts by hand (an AI agent did) gave another verdict on 4 of 240 verdicts for Gemma and 5 of 240 for
  Qwen, the first time the checker saw them. All 9 were wrong accusations. They are fixed, and those texts are tests.
- **It is mild on purpose.** When a wording is unclear it says "kept", so it misses some losses.
- **English only**, and the 20 facts are about one invented shop. You can write your own with `Fact` and `Part`.
- **Losing a fact is not always wrong.** A summary has to leave something out. tuephonic shows what went, and you
  decide whether it mattered. Dropping "only over $500" while keeping "15% off" is rarely fine.

## Related work

[Compaction Conformance Kit](https://github.com/jurayh/compaction-conformance-kit) plants facts too, but tests how one
agent shortens its own history. The paper [When "Must" Becomes "Maybe"](https://arxiv.org/pdf/2608.24569) studies how
handoffs between agents weaken instructions.

## Contributing

`pip install -e ".[dev]"`, then `ruff check . && ruff format --check . && pytest`. The most useful gift is a real text
in which the verdict is wrong: open an issue with the text and the fact. The rules for AI coding agents are in
[AGENTS.md](AGENTS.md).

MIT licence.
