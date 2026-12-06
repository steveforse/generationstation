"""Decision-model worker: one situation and one question in, a probability for each answer out.

The model stays resident, so a request takes the model's forward pass only (0.15 to 0.5 s for a short situation on an M5 Max).
Config options (from runtimes.json, per preset):
    engine     "mlx_decision": pplx-decider, H2O-Lightning and the other models the mlx-decision package loads; they
               also read pictures.
               "torchcast": the vendor's torchcast_decision package on the Mac GPU (torch MPS, bf16) or an NVIDIA card (`device`
               "cuda"; `graphs` true records CUDA graphs); it keeps the vendor's non-causal attention, which stock MLX and
               llama.cpp get wrong. Text only.
               "torchcast_mlx31": Torchcast 31B on MLX, 8-bit (torchcast_mlx.py; needs weights_dir, made by
               torchcast31_convert.py). Text only.
               "pplx": pplx-decider through Perplexity's own package (`source/src/pplx_decider` in the model folder) on an
               NVIDIA card; reads pictures.
               "h2o_linux": H2O-Lightning through H2O's own serve.sh (stock vLLM and its shim) in WSL, one-way (h2o_linux.py);
               reads pictures.
    quantize   torchcast and pplx on CUDA: "mix", "w4" or "fp8" quantises the decoder onto the card as it loads (decide_quant.py),
               for models whose BF16 weights do not fit (Torchcast 31B, pplx-decider 27B on the RTX 5090).
    reading    mlx_decision only: "two-way" (default) or "one-way" (H2O: questions share one pass over the situation).
    model_dir  The model folder.
Inputs: state, question_type ("choose" | "yesno" | "score"), instructions, options (one per line, "name: meaning"),
levels (one per line, lowest first), pictures (uploaded images, for engines that read them).
Writes decision.json (the answer in TypeSafe's System One shape) and result.md (what the page shows).
Mode "batch" (inputs: table, column, and the same question fields) asks the question about each row of an uploaded .csv or
.tsv and writes result.md, results.csv (the rows with the answers added) and decision.json (settings and counts); see run_batch.
"""
import csv
import io
import json
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from decide_render import bar, close_call, pct, render
from gs_worker import JobCancelled, serve

MAX_OPTIONS = 255
MAX_STATE = 20000  # characters of one situation
MAX_ROWS = 2000  # situations in one spreadsheet
FAILURES_IN_A_ROW = 3  # engine errors on consecutive rows that stop the batch


def lines(text):
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def load(config):
    """MLX keeps its streams per thread, and the worker loads the model in one thread and runs jobs in another, so the
    model is built, and every question answered, on one thread of its own."""
    options = config["options"]
    engine = options["engine"]
    model_dir = Path(options["model_dir"])
    if engine not in ("mlx_decision", "torchcast", "torchcast_mlx31", "pplx", "h2o_linux"):
        raise ValueError(f"Unknown decision engine {engine!r}")
    thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="decide")
    if engine == "torchcast_mlx31":
        weights_dir = Path(options["weights_dir"])
        if not (weights_dir / "config.json").is_file() or not (model_dir / "torchcast_decision").is_dir():
            raise FileNotFoundError(f"Torchcast 31B needs the vendor folder {model_dir} and the 8-bit MLX copy {weights_dir}")

        def build():
            from torchcast_mlx import TorchcastMLX31B

            engine_object = TorchcastMLX31B(model_dir, weights_dir)
            engine_object.decide("Warm-up.", {"q": {"type": "noul", "instructions": "Is this a test?"}})  # MLX reads the weights on first use

            def decide(state, questions, images):
                if images:
                    raise ValueError("This model reads text only. Start pplx-decider or H2O-Lightning to use a picture.")
                started = time.perf_counter()
                answers, usage = engine_object.decide(state, questions)
                return answers, usage.get("input_tokens"), (time.perf_counter() - started) * 1000
            return decide
        name = options.get("model_name", "Torchcast 31B")
    elif engine == "torchcast":
        if not (model_dir / "torchcast_decision").is_dir():
            raise FileNotFoundError(f"No torchcast_decision package in {model_dir}")

        def build():
            import os

            os.environ.setdefault("TC_ALLOW_SLOW", "1")  # no flash-linear-attention on a Mac or on Windows: the plain torch path is used
            import inspect

            sys.path.insert(0, str(model_dir))
            from torchcast_decision.model import TorchcastDecision

            device = options.get("device", "mps")
            if options.get("quantize"):
                _load_quantised(str(model_dir), options["quantize"])
                device = "cuda"
            # The 4B package reads pictures unless told not to; the 31B one reads text only and takes no such argument.
            extra = {"images": False} if "images" in inspect.signature(TorchcastDecision.__init__).parameters else {}
            # CUDA graphs answer a little faster (40-48 ms against 60 ms on the RTX 4080) but take 52 s to record and 2.4 GiB more.
            engine_object = TorchcastDecision(str(model_dir), device=device, graphs=bool(options.get("graphs", False)), **extra)

            def decide(state, questions, images):
                if images:
                    raise ValueError("This model reads text only. Start pplx-decider or H2O-Lightning to use a picture.")
                started = time.perf_counter()
                answers, usage = engine_object.decide(state, questions)
                return answers, usage.get("input_tokens"), (time.perf_counter() - started) * 1000
            return decide
        name = options.get("model_name", "Torchcast")
    elif engine == "h2o_linux":
        def build():
            from h2o_linux import H2OServer

            return H2OServer(config).decide
        name = options.get("model_name", "H2O-Lightning 4B")
    elif engine == "pplx":
        if not (model_dir / "source" / "src" / "pplx_decider").is_dir():
            raise FileNotFoundError(f"No pplx_decider package in {model_dir / 'source' / 'src'}")

        def build():
            sys.path.insert(0, str(model_dir / "source" / "src"))
            import torch
            import pplx_decider.model as pplx

            mode = options.get("quantize")
            if mode:
                from decide_quant import quantise_on_card

                original = pplx._backbone

                def backbone(checkpoint, config, dtype):
                    model = original(checkpoint, config, torch.bfloat16)  # read into system RAM, then quantised onto the card
                    return quantise_on_card(model, mode, body=model.language_model)
                pplx._backbone = backbone
            engine_object = pplx.Decider(model_dir, device=options.get("device", "cuda"), locate=False)

            def decide(state, questions, images):
                started = time.perf_counter()
                request = {"state": state, "questions": questions}
                if images:
                    request["images"] = list(images)
                response = engine_object.decide(request)
                return response["answers"], response["usage"]["input_tokens"], (time.perf_counter() - started) * 1000
            return decide
        name = options.get("model_name", "pplx-decider")
    else:
        def build():
            import mlx_decision

            kwargs = {"reading": options["reading"]} if options.get("reading") else {}
            engine_object = mlx_decision.load(str(model_dir), **kwargs)

            def decide(state, questions, images):
                started = time.perf_counter()
                result = engine_object.decide(state, questions, images=images or None)
                wire = result.to_wire()
                return wire["answers"], wire["usage"]["input_tokens"], (time.perf_counter() - started) * 1000
            return decide
        name = options.get("model_name", "Decision model")
    decide = thread.submit(build).result()
    return {"engine": engine, "name": name, "decide": lambda state, questions, images: thread.submit(decide, state, questions, images).result()}


def _load_quantised(model_dir, mode):
    """Make transformers read a Torchcast model into system RAM and quantise it onto the card (decide_quant.py) instead of
    loading the BF16 model straight onto the card."""
    import transformers
    from decide_quant import quantise_on_card

    cls = getattr(transformers, transformers.AutoConfig.from_pretrained(model_dir).architectures[0])
    original = cls.from_pretrained.__func__

    def from_pretrained(klass, path, *args, **kwargs):
        kwargs["device_map"] = {"": "cpu"}
        model = original(klass, path, *args, **kwargs).eval()
        return quantise_on_card(model, mode, body=getattr(model.model, "language_model", model.model))
    cls.from_pretrained = classmethod(from_pretrained)


def question_for(inputs):
    """The question as System One takes it, and the names the page shows for options or levels."""
    kind = inputs.get("question_type") or "choose"
    instructions = (inputs.get("instructions") or "").strip()
    if kind == "yesno":
        return {"type": "noul", "instructions": instructions}, []
    if kind == "score":
        levels = lines(inputs.get("levels"))
        return {"type": "score", "instructions": instructions, "criteria": levels}, levels
    criteria = {}
    for line in lines(inputs.get("options")):
        name, _, meaning = line.partition(":")
        criteria[name.strip()] = meaning.strip() or name.strip()
    if len(criteria) > MAX_OPTIONS or len(criteria) < 2:
        raise ValueError(f"A choice needs 2 to {MAX_OPTIONS} different options.")
    return {"type": "choice", "instructions": instructions, "criteria": criteria}, list(criteria)


def normal(question, answer):
    """The model's answer in one shape for every engine: noul with a confidence, score with an integer level and the
    expected level, choice as given."""
    kind = question["type"]
    if kind == "noul":
        yes = float(answer["noul"])
        return {"type": "noul", "noul": yes, "confidence": answer.get("confidence", abs(2 * yes - 1))}
    probabilities = {str(key): float(value) for key, value in (answer.get("probabilities") or {}).items()}
    if kind == "score":
        top = max(probabilities, key=probabilities.get)
        expected = answer.get("score")
        expected = sum(int(key) * value for key, value in probabilities.items()) if not isinstance(expected, (int, float)) else float(expected)
        return {"type": "score", "score": int(top), "expected_level": expected, "probabilities": probabilities,
                "confidence": answer.get("confidence")}
    return {"type": "choice", "choice": answer.get("choice") or max(probabilities, key=probabilities.get),
            "probabilities": probabilities, "confidence": answer.get("confidence")}


def read_table(path, original):
    """A spreadsheet as (header, rows): UTF-8 (a byte-order mark is fine), comma, semicolon or tab separated (a .tsv is
    tab separated; any other file is sniffed). Blank lines are dropped and short rows are padded to the header."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        text = handle.read()
    if str(original).lower().endswith(".tsv"):
        delimiter = "\t"
    else:
        try:
            delimiter = csv.Sniffer().sniff(text[:8192], delimiters=",;\t").delimiter
        except csv.Error:
            delimiter = ","
    rows = [row for row in csv.reader(io.StringIO(text, newline=""), delimiter=delimiter) if any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError("The spreadsheet is empty. It needs a header row and one row for each situation.")
    header = [name.strip() for name in rows[0]]
    body = [(row + [""] * len(header))[:len(header)] for row in rows[1:]]
    return header, body


def answer_columns(question, names):
    """The columns that follow the original ones: what each answer type adds to a row."""
    kind = question["type"]
    if kind == "noul":
        return ["p_yes"]
    columns = [f"p_{name}" for name in names]
    return columns + ["expected_level"] if kind == "score" else columns


def decision_of(question, names, answer):
    """(decision, probability of it, the p_ columns' values) for one normal() answer."""
    kind = question["type"]
    if kind == "noul":
        yes = answer["noul"]
        return ("yes" if yes >= 0.5 else "no"), max(yes, 1 - yes), [yes]
    probabilities = answer["probabilities"]
    if kind == "score":
        level = answer["score"]
        chosen = names[level] if level < len(names) else f"Level {level}"
        return chosen, probabilities.get(str(level), 0.0), [probabilities.get(str(index), 0.0) for index in range(len(names))] + [answer["expected_level"]]
    chosen = answer["choice"]
    return chosen, probabilities.get(chosen, 0.0), [probabilities.get(name, 0.0) for name in names]


def plural(count, word):
    return word if count == 1 else word + "s"


def cell(value):
    """A table cell in the Markdown summary: one line, no pipes."""
    return " ".join(str(value).split()).replace("|", "/")


def run_batch(model, inputs, job):
    """The same question for every row of a spreadsheet. Writes result.md, results.csv and decision.json; a job
    cancelled part-way still writes the rows it finished, and ends as done with "stopped at row N of M" in its summary."""
    question, names = question_for(inputs)
    table = inputs["table"][0]
    header, rows = read_table(table["path"], table.get("original") or table.get("name") or "")
    column = (inputs.get("column") or "").strip()
    if column not in header:
        raise ValueError(f"The spreadsheet has no column {column!r}. Its columns are: {', '.join(name or '(blank)' for name in header)}.")
    if not rows:
        raise ValueError("The spreadsheet has a header but no rows. It needs one row for each situation.")
    if len(rows) > MAX_ROWS:
        raise ValueError(f"The spreadsheet has {len(rows):,} rows; the most one run takes is {MAX_ROWS:,}. Split it into smaller files.")
    index = header.index(column)
    total = len(rows)
    taken = set(header)
    extra = []
    for name in ["row_status", "decision", "probability", "close_call"] + answer_columns(question, names):
        while name in taken:
            name += "_2"
        taken.add(name)
        extra.append(name)
    results, counts, answered, skipped, close_calls, failures, first_error = [], {}, 0, 0, 0, 0, ""
    started = time.perf_counter()
    stopped = None
    for number, row in enumerate(rows, 1):
        try:
            job.report(f"Row {number} of {total}")
        except JobCancelled:
            stopped = number - 1
            break
        situation = row[index].strip()
        blank = [""] * (len(extra) - 4)
        if not situation:
            results.append(row + ["empty", "", "", ""] + blank)
            skipped += 1
            continue
        if len(situation) > MAX_STATE:
            results.append(row + ["too long", "", "", ""] + blank)
            skipped += 1
            continue
        try:
            answers, _tokens, _ms = model["decide"](situation, {"q": question}, [])
            answer = normal(question, answers["q"])
            decision, probability, values = decision_of(question, names, answer)
        except Exception as exc:  # one row's failure is recorded, not fatal, unless it keeps happening
            failures += 1
            first_error = first_error or f"{type(exc).__name__}: {exc}"
            if failures >= FAILURES_IN_A_ROW:
                raise RuntimeError(f"{failures} rows in a row failed (row {number} of {total}). First error: {first_error}"[:1500]) from exc
            results.append(row + [f"error: {type(exc).__name__}: {exc}"[:200], "", "", ""] + blank)
            skipped += 1
            continue
        failures = 0
        close = bool(close_call(question, answer))
        close_calls += close
        answered += 1
        counts[decision] = counts.get(decision, 0) + 1
        results.append(row + ["ok", decision, f"{probability:.4f}", "yes" if close else "no"] + [f"{value:.4f}" for value in values])
    seconds = time.perf_counter() - started
    done = len(results)
    job.detail(engine=model["engine"], model=model["name"], rows=total, rows_done=done, answered=answered, skipped=skipped,
               close_calls=close_calls, stopped_at=stopped, question=question)
    page = ["**" + (question.get("instructions") or "Question") + "**", ""]
    page.append(f"{answered:,} of {total:,} rows answered by {model['name']} in {seconds:.0f} s"
                + (f" ({seconds / answered:.2f} s a row)." if answered else "."))
    if stopped is not None:
        page += ["", f"_Stopped at row {stopped:,} of {total:,}. The rows after it were not read._"]
    if counts:
        page += ["", "| Answer | Rows | Share | |", "| --- | ---: | ---: | --- |"]
        for name, count in sorted(counts.items(), key=lambda item: item[1], reverse=True):
            page.append(f"| {cell(name)} | {count:,} | {pct(count / answered)} | `{bar(count / answered)}` |")
    notes = [f"{close_calls:,} close {plural(close_calls, 'call')} (the top two answers within 10 points)"] if close_calls else []
    empty = sum(1 for result in results if result[len(header)] == "empty")
    if empty:
        notes.append(f"{empty:,} {plural(empty, 'row')} with no text in {cell(column)}")
    long = sum(1 for result in results if result[len(header)] == "too long")
    if long:
        notes.append(f"{long:,} {plural(long, 'row')} over {MAX_STATE:,} characters")
    errors = skipped - empty - long
    if errors:
        notes.append(f"{errors:,} {plural(errors, 'row')} the model could not answer (see row_status)")
    if notes:
        page += ["", "Also: " + "; ".join(notes) + "."]
    shown = results[:25]
    if shown:
        page += ["", f"First {len(shown)} rows:" if done > len(shown) else "Rows:", "", "| Row | Situation | Answer | Probability |", "| ---: | --- | --- | ---: |"]
        for number, result in enumerate(shown, 1):
            text = cell(result[index])
            text = text if len(text) <= 90 else text[:87] + "..."
            status = result[len(header)]
            page.append(f"| {number} | {text} | {cell(result[len(header) + 1]) if status == 'ok' else '_' + cell(status) + '_'} | "
                        f"{pct(float(result[len(header) + 2])) if status == 'ok' else ''} |")
    page += ["", f"Download results.csv for all {done:,} rows: your columns, then {', '.join(extra[:4])} and the probability of each answer."]
    job.output("result.md", "text/markdown").write_text("\n".join(page) + "\n", encoding="utf-8")
    with job.output("results.csv", "text/csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\r\n")
        writer.writerow(header + extra)
        writer.writerows(results)
    summary = {"mode": "batch", "question": question, "file": table.get("original") or table.get("name"), "column": column, "rows": total,
               "rows_done": done, "answered": answered, "skipped": skipped, "close_calls": close_calls, "counts": counts,
               "stopped_at": stopped, "seconds": round(seconds, 1), "model": model["name"]}
    job.output("decision.json", "application/json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    job.progress = f"Stopped at row {stopped} of {total}" if stopped is not None else "Done"


def generate(model, inputs, job):
    if inputs.get("mode") == "batch":
        run_batch(model, inputs, job)
        return
    question, _ = question_for(inputs)
    state = inputs["state"].strip()
    job.report("Reading the situation")
    started = time.perf_counter()
    images = [picture["path"] for picture in inputs.get("pictures") or []]
    answers, tokens, forward_ms = model["decide"](state, {"q": question}, images)
    seconds = time.perf_counter() - started
    answer = normal(question, answers["q"])
    job.detail(engine=model["engine"], model=model["name"], input_tokens=tokens, forward_ms=round(forward_ms), pictures=len(images), question=question)
    job.output("decision.json", "application/json").write_text(
        json.dumps({"question": question, "answer": answer, "model": model["name"], "input_tokens": tokens}, indent=1), encoding="utf-8")
    job.output("result.md", "text/markdown").write_text(render(question, answer, model=model["name"], seconds=seconds), encoding="utf-8")
    job.report("Done")


MAX_QUESTIONS = 64


def systemone(model, method, path, body):
    """TypeSafe's System One API on the worker's own port: POST /v1/systemone {state, questions, images?} ->
    {id, model, answers, usage}, and GET /healthz. Questions are {type: choice|noul|score, instructions?, criteria?}."""
    if path == "/healthz" and method == "GET":
        return 200, {"ok": model is not None, "model": model["name"] if model else None}
    if path != "/v1/systemone":
        return None
    if method != "POST":
        return 405, {"error": {"message": "use POST"}}
    if model is None:
        return 503, {"error": {"message": "the model is still loading"}}

    def refuse(message):
        return 400, {"error": {"message": message}}
    try:
        request = json.loads(body or b"")
    except ValueError:
        return refuse("the body must be JSON")
    if not isinstance(request, dict) or "state" not in request:
        return refuse("state is required")
    questions = request.get("questions")
    if not isinstance(questions, dict) or not 1 <= len(questions) <= MAX_QUESTIONS:
        return refuse(f"questions must be an object of 1 to {MAX_QUESTIONS} questions")
    for key, question in questions.items():
        if not isinstance(question, dict) or question.get("type", "choice") not in ("choice", "noul", "score"):
            return refuse(f"questions.{key}.type must be choice, noul or score")
        criteria = question.get("criteria")
        if question.get("type", "choice") == "choice" and (not isinstance(criteria, dict) or not 1 <= len(criteria) <= MAX_OPTIONS):
            return refuse(f"questions.{key}.criteria: a choice needs 1 to {MAX_OPTIONS} options as {{name: description}}")
    state = request["state"] if isinstance(request["state"], str) else json.dumps(request["state"])
    images = request.get("images") or []
    if not isinstance(images, list) or not all(isinstance(item, str) for item in images):
        return refuse("images must be a list of data URLs or base64 strings")
    try:
        answers, tokens, _ms = model["decide"](state, questions, images)
    except ValueError as exc:
        return refuse(str(exc))
    return 200, {"id": uuid.uuid4().hex, "model": model["name"], "answers": answers, "usage": {"input_tokens": tokens, "output_tokens": 0}}


if __name__ == "__main__":
    serve(load, generate, api=systemone)
