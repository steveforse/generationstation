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
               "h2o_wsl": H2O-Lightning through H2O's own serve.sh (stock vLLM and its shim) in WSL, one-way (h2o_wsl.py);
               reads pictures.
    quantize   torchcast and pplx on CUDA: "mix", "w4" or "fp8" quantises the decoder onto the card as it loads (decide_quant.py),
               for models whose BF16 weights do not fit (Torchcast 31B, pplx-decider 27B on the RTX 5090).
    reading    mlx_decision only: "two-way" (default) or "one-way" (H2O: questions share one pass over the situation).
    model_dir  The model folder.
Inputs: state, question_type ("choose" | "yesno" | "score"), instructions, options (one per line, "name: meaning"),
levels (one per line, lowest first), pictures (uploaded images, for engines that read them).
Writes decision.json (the answer in TypeSafe's System One shape) and result.md (what the page shows).
"""
import json
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from decide_render import render
from gs_worker import serve

MAX_OPTIONS = 255


def lines(text):
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def load(config):
    """MLX keeps its streams per thread, and the worker loads the model in one thread and runs jobs in another, so the
    model is built, and every question answered, on one thread of its own."""
    options = config["options"]
    engine = options["engine"]
    model_dir = Path(options["model_dir"])
    if engine not in ("mlx_decision", "torchcast", "torchcast_mlx31", "pplx", "h2o_wsl"):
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
    elif engine == "h2o_wsl":
        def build():
            from h2o_wsl import H2OServer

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


def generate(model, inputs, job):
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
