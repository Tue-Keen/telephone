# Telephone 📞

**Find out which AI agent in a team loses or waters down a fact.**

Remember the children's game? You whisper something to the next person, and by the end of the row it is something
else. Teams of AI agents do the same:

> **The source says:** Discounts are at most 15%, and only on orders over $500.
>
> | Agent | What it passed on | |
> |---|---|---|
> | Researcher | at most 15%, on orders over $500 | ✅ kept |
> | Summarizer | up to 15% off | ⚠️ weakened: the $500 limit is gone |
> | Writer | 15% off every order! | ❌ changed |

The last text reads well, and nothing in it shows that something is missing. Telephone plants 20 facts with numbers,
limits, conditions, exceptions, doubts and "not"s in the text that your team starts from, and shows which agent lost
which one, with the words it wrote.

- **Plain code decides, no model.** The same text always gets the same verdict, and checking costs nothing.
- **Names the agent.** An agent is only blamed for a fact that it was given in better shape.
- **Any team, any model.** LangGraph, a list of messages, your own functions, or the built-in teams on any
  OpenAI-compatible server: LM Studio, Ollama or a hosted one.
- **No dependencies.** Python 3.11 or newer is all it needs.

## Try it

```bash
pip install git+https://github.com/Tue-Keen/telephone
telephone demo
```

The demo is scripted and needs no model. To test a real one, for example in LM Studio:

```bash
telephone run --url http://localhost:1234/v1 --model google/gemma-4-e4b --runs 3 --temperature 0.7 --out runs
telephone run --url http://localhost:1234/v1 --model google/gemma-4-e4b --format html > report.html
```

Ollama listens on `http://localhost:11434/v1`. For a hosted model, put the key in the environment variable
`TELEPHONE_API_KEY`; it is never saved or shown. `telephone facts` lists the facts, and
`telephone compare runs/*.json` puts saved runs side by side.

## Test your own team

Wrap your agents and give the first one `recorder.source`:

```python
from telephone import Recorder, render

recorder = Recorder()
notes = recorder.wrap("Researcher", research)(recorder.source)
draft = recorder.wrap("Writer", write)(notes)
print(render([recorder.result()], recorder.facts, "text"))
```

**LangGraph** (`pip install "telephone-test[langgraph] @ git+https://github.com/Tue-Keen/telephone"`):

```python
from telephone import PACK, judge
from telephone.adapters import trace_langgraph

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

Gemma 4 E4B (4-bit) in LM Studio, the built-in row of four agents, temperature 0.7, three runs on 26 December 2026:

| Agent | Given in full | Kept | Missing |
|---|---|---|---|
| Researcher | 60 | 58 | 2 |
| Summarizer | 58 | 31 | **27** |
| Writer | 31 | 31 | 0 |
| Reviewer | 31 | 31 | 0 |

**31 of 60 facts arrived whole** (9 to 11 of 20 per run). In these runs the model never told an untruth: whatever got
lost simply went missing. The final guides read well and give no hint that there was a deadline, a weight limit or a
second set of rules. The 180 kg limit of the cargo bike did not survive a single run.

This is one small model, one text and three runs, so it says little about other models. The runs are in
[`results`](results), and `telephone compare results/*.json` shows them again.

![Report of the first run: 9 of 20 facts arrived whole, and the Summarizer lost 11](docs/report.png)


## How far to trust it

The checker looks for the ways in which each fact can be worded. That makes it fast, free and repeatable, and it has
limits:

- **An unusual wording can be misread.** The report therefore always shows what the agent wrote. Read it before you
  blame anyone.
- **How often?** On the 12 real texts above, labelled by hand first, an earlier version was wrong about 4 of 151 kept
  facts; those cases are fixed. On six new texts in styles it had never seen, 93 of 120 verdicts were right. In
  ordinary prose that was 74 of 80. **YAML and true/false quizzes confuse it**: do not use it on those yet. The new
  texts were written and labelled by an AI agent, so take the numbers as a rough guide.
- **It is mild on purpose.** When a wording is unclear it says "kept", so it misses some losses.
- **English only**, and the 20 facts are about one invented shop. You can write your own with `Fact` and `Part`.
- **Losing a fact is not always wrong.** A summary has to leave something out. Telephone shows what went, and you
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
