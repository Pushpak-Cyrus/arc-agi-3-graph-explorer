"""Generate object-based goal heuristics from Level 1 text descriptions only."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TEXT_DIR = ROOT / "research" / "goal_data" / "text"
CACHE_DIR = ROOT / "research" / "llm_cache"
RUN_DIR = ROOT / "research" / "llm_runs"
CANDIDATE_DIR = ROOT / "research" / "goal_eval" / "candidates_llm"
PROMPT_DIR = ROOT / "research" / "llm_prompts"
DEFAULT_GAMES = ("cd82", "lf52", "lp85", "ls20", "r11l", "sp80", "tn36", "tu93", "vc33")
FORMAT_DESCRIPTION = (
    "The input is compact text: colour-grouped four-connected objects encoded "
    "as cN/sS/bWxH/dx,dy@positions. Bboxes are inclusive; centroids are offsets "
    "from bbox origins. Actions use IDs, and clicks are 6xy. Sections describe "
    "the start inventory, winning action sequence, components before and after "
    "the final action, and observed changes. Coordinates use the documented "
    "Base64URL alphabet. The text contains no raw pixel dump and no goal "
    "interpretation."
)


def build_prompt(game_id: str) -> tuple[str, Path]:
    if not re.fullmatch(r"[a-z0-9]{4}", game_id):
        raise ValueError(f"Invalid game id: {game_id!r}")
    path = (TEXT_DIR / f"{game_id}_L1.txt").resolve()
    expected = (TEXT_DIR / f"{game_id}_L1.txt").resolve()
    assert path == expected and path.parent == TEXT_DIR.resolve()
    assert re.fullmatch(r"[a-z0-9]{4}_L1\.txt", path.name)
    if not path.is_file():
        raise FileNotFoundError(f"Missing Level 1 description: {path.name}")
    text = path.read_text(encoding="utf-8")
    prompt = (
        "You are writing a compact heuristic for an offline visual-puzzle "
        "evaluation. Use only the Level 1 description below; do not infer facts "
        "from another level or game.\n\n"
        f"TEXT FORMAT:\n{FORMAT_DESCRIPTION}\n\n"
        "Return exactly one JSON object with these fields:\n"
        "1. goal: one sentence stating the observed goal, without extra claims.\n"
        "2. code: Python source defining h(objects) -> float, where lower means "
        "closer to the stated goal. It may import math only and use only object "
        "fields colour, size, bbox, centroid. Do not use eval, exec, file, "
        "process, network, or environment access. Return finite numbers.\n"
        "3. confidence: a number from 0 to 1.\n"
        "Use temperature 0. No markdown fences or additional keys.\n\n"
        f"GAME: {game_id}\n"
        f"LEVEL 1 DESCRIPTION:\n{text}"
    )
    return prompt, path


def http_error_message(service: str, exc: HTTPError) -> str:
    response_body = exc.read().decode("utf-8", errors="replace").strip()
    detail = f"{service} returned HTTP {exc.code} ({exc.reason})"
    if response_body:
        detail += f": {response_body[:500]}"
    else:
        detail += ": empty response body"
    return detail


def request_hosted(prompt: str) -> dict:
    key = os.environ.get("LLM_API_KEY", "")
    if not key:
        raise RuntimeError("LLM_API_KEY is not set")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    endpoint = os.environ.get(
        "LLM_API_URL", "https://api.openai.com/v1/chat/completions"
    )
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": "Return the requested JSON object only."},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    request = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=120) as response:
            body = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise RuntimeError(http_error_message("Hosted API", exc)) from None
    except URLError as exc:
        raise RuntimeError(f"Hosted API connection failed ({type(exc.reason).__name__})") from None
    content = body["choices"][0]["message"]["content"]
    usage = body.get("usage", {})
    return {
        "model": body.get("model", model),
        "response": content,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }


def request_local(prompt: str) -> dict:
    model = os.environ.get("CYRUS_LOCAL_LLM_MODEL", "qwen3.5:4b").strip()
    endpoint = os.environ.get(
        "CYRUS_LOCAL_LLM_URL", "http://127.0.0.1:11434/api/chat"
    ).strip()
    parsed = urlparse(endpoint)
    if parsed.scheme != "http" or parsed.hostname not in {
        "127.0.0.1", "localhost", "::1",
    } or parsed.username or parsed.password:
        raise ValueError("Local LLM URL must be credential-free HTTP on loopback")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "think": False,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
    }
    request = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        timeout = float(os.environ.get("CYRUS_LOCAL_LLM_TIMEOUT", "600"))
        with urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise RuntimeError(http_error_message("Local LLM", exc)) from None
    except URLError as exc:
        raise RuntimeError(f"Local LLM connection failed ({type(exc.reason).__name__})") from None
    return {
        "model": body.get("model", model),
        "response": body.get("message", {}).get("content", ""),
        "thinking": body.get("message", {}).get("thinking", ""),
        "prompt_tokens": body.get("prompt_eval_count"),
        "completion_tokens": body.get("eval_count"),
    }


def strip_thinking(response: str, thinking: object = None) -> tuple[str, bool]:
    cleaned = response
    stripped = isinstance(thinking, str) and bool(thinking.strip())
    tagged_sections = (
        r"<think(?:ing)?\b[^>]*>.*?</think(?:ing)?\s*>",
        r"<\|(?:think|thinking)\|>.*?<\|/think(?:ing)?\|>",
    )
    for pattern in tagged_sections:
        cleaned, count = re.subn(pattern, "", cleaned, flags=re.IGNORECASE | re.DOTALL)
        stripped = stripped or count > 0
    cleaned, count = re.subn(
        r"(?ims)^\s*(?:\*\*)?(?:thinking|reasoning)(?:\*\*)?\s*:\s*"
        r".*?(?=^\s*(?:\{|```)|\Z)",
        "",
        cleaned,
    )
    stripped = stripped or count > 0
    return cleaned.strip(), stripped


class NoCodeBlockError(ValueError):
    pass


def parse_response(response: str) -> dict:
    cleaned = response.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Model response must be a JSON object")
    if not isinstance(parsed.get("code"), str) or not parsed["code"].strip():
        raise NoCodeBlockError("Model response contains no heuristic code")
    return parsed


def validate_code(code: object, goal: object, confidence: object) -> str:
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("Response is missing a goal sentence")
    if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise ValueError("Confidence must be a number from 0 to 1")
    if not isinstance(code, str):
        raise ValueError("Response code field must be a string")
    code = re.sub(r"^```(?:python)?\s*|\s*```$", "", code.strip(), flags=re.I)
    tree = ast.parse(code, filename="<generated-heuristic>")
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1 or functions[0].name != "h":
        raise ValueError("Code must define exactly one top-level function named h")
    for node in tree.body:
        if isinstance(node, ast.Import):
            if any(alias.name != "math" for alias in node.names):
                raise ValueError("Only math may be imported")
        elif isinstance(node, ast.ImportFrom):
            if node.module != "math" or node.level:
                raise ValueError("Only math may be imported")
        elif not isinstance(node, (ast.FunctionDef, ast.Expr)):
            raise ValueError("Only the h function and its docstring are allowed at top level")
    signature = functions[0].args
    if (
        [arg.arg for arg in signature.args] != ["objects"]
        or signature.posonlyargs or signature.vararg or signature.kwarg
        or signature.kwonlyargs or signature.defaults or signature.kw_defaults
    ):
        raise ValueError("h must have the signature h(objects)")
    for node in tree.body:
        if isinstance(node, ast.Expr) and not (
            isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            raise ValueError("Only a module docstring is allowed outside h")
    return f"{goal.strip()!r}\n{code}\n"


def log_record(record: dict) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    with (RUN_DIR / "runs.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def extract_manual_response(response: str) -> tuple[object, object]:
    try:
        parsed = parse_response(response)
    except (json.JSONDecodeError, ValueError):
        parsed = None
    if isinstance(parsed, dict) and "goal" in parsed and "code" in parsed:
        return parsed["goal"], parsed["code"]

    blocks = list(re.finditer(
        r"```(?P<language>[a-zA-Z0-9_-]*)[ \t]*\r?\n(?P<code>.*?)```",
        response,
        flags=re.DOTALL,
    ))
    code_blocks = [
        match for match in blocks
        if match.group("language").lower() in {"python", "py"}
        or re.search(r"(?m)^\s*def\s+h\s*\(", match.group("code"))
    ]
    if len(code_blocks) != 1:
        raise ValueError("Response must contain exactly one Python code block")
    goal_match = re.search(
        r"(?im)^\s*(?:\*\*)?goal(?: sentence)?(?:\*\*)?\s*:\s*(.+?)\s*$",
        response[:code_blocks[0].start()],
    )
    if goal_match is None:
        raise ValueError(
            "Response must include a 'Goal: <one sentence>' line before the code"
        )
    return goal_match.group(1).strip(), code_blocks[0].group("code").strip()


def write_dry_run_prompt(game_id: str) -> dict:
    prompt, source_path = build_prompt(game_id)
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    prompt_path = PROMPT_DIR / f"{game_id}.txt"
    prompt_path.write_text(prompt, encoding="utf-8")
    result = {
        "game_id": game_id,
        "status": "prompt_written",
        "input_file": source_path.name,
        "prompt_file": str(prompt_path.relative_to(ROOT)),
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }
    print(json.dumps(result, separators=(",", ":")))
    return result


def import_response(game_id: str, response_path: Path, model_name: str) -> dict:
    if not re.fullmatch(r"[a-z0-9]{4}", game_id):
        raise ValueError(f"Invalid game id: {game_id!r}")
    response = response_path.read_text(encoding="utf-8")
    response_hash = hashlib.sha256(response.encode("utf-8")).hexdigest()
    record: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "game_id": game_id,
        "source": "manual",
        "model": model_name,
        "response_sha256": response_hash,
        "input_file": response_path.name,
        "status": "invalid_code",
    }
    try:
        goal, code = extract_manual_response(response)
        candidate_source = validate_code(code, goal, 0)
        graph_path = ROOT / "research" / "goal_eval" / f"{game_id}_L1.jsonl"
        if not graph_path.is_file():
            raise FileNotFoundError(f"Missing L1 graph: {graph_path.name}")
        graph_states = [
            json.loads(line)
            for line in graph_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not graph_states:
            raise ValueError(f"L1 graph contains no states: {graph_path.name}")
        object_lists = [state["objects"] for state in graph_states]
        from research.goal_eval.evaluate import candidate_scores_from_source

        candidate_scores_from_source(candidate_source, object_lists, timeout=5.0)
        CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
        candidate_path = CANDIDATE_DIR / f"h_{game_id}.py"
        candidate_path.write_text(candidate_source, encoding="utf-8")
        record.update({
            "status": "imported",
            "goal": goal.strip(),
            "candidate_file": candidate_path.name,
            "validated_state_count": len(object_lists),
        })
    except (RuntimeError, ValueError, SyntaxError, TypeError, TimeoutError) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["status"] = "invalid_code"
    except (OSError, KeyError) as exc:
        record["status"] = "validation_unavailable"
        record["error"] = f"{type(exc).__name__}: {exc}"
    log_record(record)
    print(json.dumps({
        "game_id": game_id,
        "source": "manual",
        "model": model_name,
        "response_sha256": response_hash,
        "status": record["status"],
        "candidate_file": record.get("candidate_file"),
        "validated_state_count": record.get("validated_state_count"),
        "error": record.get("error"),
    }, separators=(",", ":")))
    return record


def generate(
    game_id: str,
    backend: str,
    force: bool,
    candidate_dir: Path = CANDIDATE_DIR,
) -> dict:
    prompt, source_path = build_prompt(game_id)
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    candidate_dir.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{prompt_hash}.json"
    selected_backend = backend
    if backend == "auto":
        selected_backend = "hosted" if os.environ.get("LLM_API_KEY") else "local"
    model = (
        os.environ.get("LLM_MODEL", "gpt-4o-mini")
        if selected_backend == "hosted"
        else os.environ.get("CYRUS_LOCAL_LLM_MODEL", "qwen3.5:4b")
    )
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "game_id": game_id,
        "input_file": source_path.name,
        "backend": selected_backend,
        "model": model,
        "prompt_sha256": prompt_hash,
        "prompt": prompt,
        "prompt_tokens": None,
        "completion_tokens": None,
        "tokens_incurred_this_run": 0,
        "cache_hit": False,
        "thinking_stripped": False,
        "status": "error",
    }
    try:
        if cache_path.exists() and not force:
            response_data = json.loads(cache_path.read_text(encoding="utf-8"))
            record["cache_hit"] = True
            record["model"] = response_data["model"]
        else:
            response_data = (
                request_hosted(prompt) if selected_backend == "hosted"
                else request_local(prompt)
            )
            response_data["prompt_sha256"] = prompt_hash
            response_data["created_utc"] = datetime.now(timezone.utc).isoformat()
            cache_path.write_text(
                json.dumps(response_data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        prompt_tokens = response_data.get("prompt_tokens")
        completion_tokens = response_data.get("completion_tokens")
        record["prompt_tokens"] = prompt_tokens
        record["completion_tokens"] = completion_tokens
        if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int):
            record["tokens_incurred_this_run"] = prompt_tokens + completion_tokens
        record["model"] = response_data.get("model", model)
        response = response_data.get("response")
        if not isinstance(response, str):
            raise ValueError("Model response is missing or not text")
        record["response"] = response
        thinking = response_data.get("thinking")
        if isinstance(thinking, str) and thinking:
            record["thinking"] = thinking
        parseable_response, thinking_stripped = strip_thinking(response, thinking)
        record["thinking_stripped"] = thinking_stripped
        parsed = parse_response(parseable_response)
        generated_source = validate_code(
            parsed.get("code"), parsed.get("goal"), parsed.get("confidence")
        )
        from research.goal_eval.evaluate import candidate_scores_from_source

        graph_path = ROOT / "research" / "goal_eval" / f"{game_id}_L1.jsonl"
        graph_states = [
            json.loads(line)
            for line in graph_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not graph_states:
            raise ValueError(f"L1 graph contains no states: {graph_path.name}")
        candidate_scores_from_source(
            generated_source,
            [state["objects"] for state in graph_states],
            timeout=5.0,
        )
        candidate_path = candidate_dir / f"h_{game_id}.py"
        candidate_path.write_text(generated_source, encoding="utf-8")
        record.update({
            "status": "generated",
            "candidate_file": candidate_path.name,
            "goal": parsed["goal"].strip(),
            "confidence": float(parsed["confidence"]),
            "sandbox_validated_states": len(graph_states),
        })
    except (OSError, RuntimeError, ValueError, SyntaxError, KeyError, TypeError) as exc:
        if isinstance(exc, NoCodeBlockError):
            record["status"] = "no_code_block"
        elif record.get("response") is not None:
            record["status"] = "invalid_code"
        else:
            record["status"] = "backend_unavailable"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["response"] = record.get("response")
    log_record(record)
    return {
        "game_id": game_id,
        "status": record["status"],
        "model": record["model"],
        "prompt_tokens": record["prompt_tokens"],
        "completion_tokens": record["completion_tokens"],
        "tokens_incurred_this_run": record["tokens_incurred_this_run"],
        "cache_hit": record["cache_hit"],
        "thinking_stripped": record["thinking_stripped"],
        "error": record.get("error"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument(
        "--import-response", nargs=2, metavar=("GAME", "RESPONSE_FILE")
    )
    parser.add_argument("--games", default=",".join(DEFAULT_GAMES))
    parser.add_argument("--backend", choices=("auto", "hosted", "local"), default="auto")
    parser.add_argument("--force", action="store_true", help="ignore prompt-hash cache")
    parser.add_argument("--model-name")
    parser.add_argument("--candidate-dir", type=Path, default=CANDIDATE_DIR)
    args = parser.parse_args()
    if args.import_response:
        if not args.model_name:
            parser.error("--model-name is required with --import-response")
        game_id, response_file = args.import_response
        result = import_response(game_id, Path(response_file), args.model_name)
        if result["status"] != "imported":
            raise SystemExit(1)
        return
    if args.model_name:
        parser.error("--model-name is only valid with --import-response")
    if args.dry_run:
        for game in args.games.split(","):
            if game.strip():
                write_dry_run_prompt(game.strip())
        return
    results = [
        generate(game.strip(), args.backend, args.force, args.candidate_dir)
        for game in args.games.split(",") if game.strip()
    ]
    summary = {
        "backend": args.backend,
        "candidate_dir": str(args.candidate_dir),
        "results": results,
        "invalid_code_games": [
            row["game_id"] for row in results if row["status"] == "invalid_code"
        ],
        "no_code_block_games": [
            row["game_id"] for row in results if row["status"] == "no_code_block"
        ],
        "token_usage_by_game": {
            row["game_id"]: {
                "prompt_tokens": row["prompt_tokens"],
                "completion_tokens": row["completion_tokens"],
                "tokens_incurred_this_run": row["tokens_incurred_this_run"],
            }
            for row in results
        },
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "latest_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    for row in results:
        print(json.dumps(row, separators=(",", ":")))


if __name__ == "__main__":
    main()
