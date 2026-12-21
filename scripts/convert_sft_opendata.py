"""Convert agent SFT JSONL to pretokenized JSONL for prepare_data.py.

Use Qwen ChatML or the TeleChat checkpoint chat template.
Ignore incoming select flags. By default supervise all bot content in one row.
Explicit split, last and sampling modes supervise only their chosen turn per row.
"""

import argparse
import bisect
import gzip
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


def render(row):
    parts, spans = [], []
    offset = 0

    def append(text, supervised=False):
        nonlocal offset
        parts.append(text)
        if supervised and text:
            spans.append([offset, offset + len(text)])
        offset += len(text)

    if row.get("system"):
        append("<|im_start|>system\n" + row["system"] + "<|im_end|>\n")
    messages = row["dialog"]
    if not isinstance(messages, list):
        raise ValueError("dialog must be an array")
    for i, message in enumerate(messages):
        role, content, selected = (message[k] for k in ("role", "content", "select"))
        if not isinstance(content, str):
            raise ValueError(f"dialog[{i}].content must be a string")
        if type(selected) is not bool or (selected and role != "bot"):
            raise ValueError(f"Unexpected supervision for role {role!r}")
        if role == "tool":
            if i == 0 or messages[i - 1]["role"] != "tool":
                append("<|im_start|>user\n")
            else:
                append("\n")
            if not (content.strip().startswith("<tool_response>")
                    and content.strip().endswith("</tool_response>")):
                raise ValueError("Expected pre-wrapped tool response")
            append(content)
            if i + 1 == len(messages) or messages[i + 1]["role"] != "tool":
                append("<|im_end|>\n")
        elif role in ("bot", "user"):
            wire_role = "assistant" if role == "bot" else "user"
            append(f"<|im_start|>{wire_role}\n")
            append(content, selected)
            append("<|im_end|>\n")
        else:
            raise ValueError(f"Unknown role {role!r}")
    return "".join(parts), spans


def telechat_messages(row):
    messages = []
    selected = []
    if row.get("system"):
        messages.append({"role": "system", "content": row["system"]})
    for turn in row["dialog"]:
        role, content, train = (turn[k] for k in ("role", "content", "select"))
        if role not in ("user", "tool", "bot") or not isinstance(content, str):
            raise ValueError("Invalid dialog role or content")
        if type(train) is not bool or (train and role != "bot"):
            raise ValueError(f"Unexpected select for {role}")
        if role == "bot":
            selected.append(train)
        if role == "tool":
            # This TeleChat template supplies the wrapper around the tool payload.
            clean = content.strip()
            if clean.startswith("<tool_response>") and clean.endswith("</tool_response>"):
                content = clean[len("<tool_response>"):-len("</tool_response>")]
        messages.append({"role": "assistant" if role == "bot" else role, "content": content})

    for message in messages:
        if any(tag in message["content"] for tag in ("<_bot>", "<_end>")):
            raise ValueError("Literal TeleChat role delimiter inside message content")
    return messages, selected


def render_telechat(row, tokenizer):
    messages, selected = telechat_messages(row)
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    spans = []
    cursor = 0
    for train in selected:
        header = text.find("<_bot>", cursor)
        end = text.find("<_end>", header + 6)
        if header < 0 or end < 0 or "<_bot>" in text[header + 6:end]:
            raise ValueError("Template did not delimit each assistant turn with <_bot> and <_end>")
        if train:
            spans.append((header + 6, end))
        cursor = end + 6
    if "<_bot>" in text[cursor:]:
        raise ValueError("Template emitted an unexpected assistant turn")
    return text, spans


def encode_slow(text, spans, tokenizer, max_length):
    # Slow tokenizers lack character offsets. Accept segmented masking only
    # when it reproduces the full tokenizer's IDs across every boundary.
    ids = tokenizer.encode(text, add_special_tokens=False, truncation=max_length is not None, max_length=max_length)
    parts, mask = [], []
    cursor = 0
    for left, right in [*spans, (len(text), len(text))]:
        for fragment, flag in ((text[cursor:left], 0), (text[left:right], 1)):
            if fragment and len(parts) < len(ids):
                piece = tokenizer.encode(fragment, add_special_tokens=False)
                piece = piece[:len(ids) - len(parts)]
                parts.extend(piece)
                mask.extend([flag] * len(piece))
        cursor = right
        if len(parts) == len(ids):
            break
    if parts != ids:
        raise ValueError("Token IDs change at a supervision boundary with this slow tokenizer")
    return {"input_ids": ids, "loss_mask": mask} if any(mask) else None


def encode(row, tokenizer, max_length, chat_format="qwen"):
    text, spans = render_telechat(row, tokenizer) if chat_format == "telechat" else render(row)
    if not spans:
        return None
    if not tokenizer.is_fast:
        return encode_slow(text, spans, tokenizer, max_length)
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        return_attention_mask=False,
        truncation=max_length is not None,
        max_length=max_length,
    )
    starts = [start for start, _ in spans]
    mask = []
    for left, right in encoded["offset_mapping"]:
        index = bisect.bisect_right(starts, left) - 1
        mask.append(int(index >= 0 and left < right <= spans[index][1]))
    if not any(mask):
        return None
    return {"input_ids": encoded["input_ids"], "loss_mask": mask}


def progress_lines(src, total):
    """Report completed input lines, including blank and filtered lines."""
    last_report = time.monotonic()
    for number, line in enumerate(src, 1):
        yield number, line
        now = time.monotonic()
        if now - last_report >= 5 and number < total:
            # Truncate so rounding cannot display 100% before publication.
            percent = (1000 * number // total) / 10
            print(f"Progress {percent:.1f}% ({number}/{total} lines)",
                  file=sys.stderr, flush=True)
            last_report = now


def selected_bot_prefixes(row, last_only=False):
    history = []
    last_index = None
    for turn in row["dialog"]:
        role, selected = turn["role"], turn["select"]
        if role not in ("bot", "user", "tool") or not isinstance(turn["content"], str):
            raise ValueError("Invalid dialog role or content")
        if type(selected) is not bool or (selected and role != "bot"):
            raise ValueError(f"Unexpected select for {role}")
        if selected:
            last_index = len(history)
            if not last_only:
                yield {**row, "dialog": [*history, turn]}
        history.append({**turn, "select": False})
    if last_only and last_index is not None:
        yield {**row, "dialog": [*history[:last_index], row["dialog"][last_index]]}


def parse_token_range(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)([kK]?)-(\d+)([kK]?)", value)
    if not match:
        raise argparse.ArgumentTypeError("expected a range such as 64k-128k or 65536-131072")
    lo, hi = (int(match[i]) * (1024 if match[i + 1] else 1) for i in (1, 3))
    if lo > hi:
        raise argparse.ArgumentTypeError("lower token bound must not exceed upper bound")
    return lo, hi


def choose_bot_indices(lengths, bounds, limit):
    """Spread distinct turns over token positions, keeping both endpoints when possible."""
    lo, hi = bounds
    candidates = [(idx, size) for idx, size in lengths if lo <= size <= hi]
    if not candidates:
        return [idx for idx, size in lengths if size < lo][-1:]
    if len(candidates) <= limit:
        return [idx for idx, _ in candidates]
    if limit == 1:
        return [candidates[-1][0]]

    # Order by token position even when a template drops earlier reasoning.
    candidates.sort(key=lambda pair: (pair[1], pair[0]))
    first, last = candidates[0][1], candidates[-1][1]
    selected = [0]
    for step in range(1, limit - 1):
        ideal = first + (last - first) * step / (limit - 1)
        # Reserve enough distinct candidates for the remaining targets.
        choices = range(selected[-1] + 1, len(candidates) - (limit - step - 1))
        ideal_rank = step * (len(candidates) - 1) / (limit - 1)
        selected.append(min(choices, key=lambda j: (abs(candidates[j][1] - ideal), abs(j - ideal_rank))))
    selected.append(len(candidates) - 1)
    return sorted(candidates[j][0] for j in selected)


def length_sampled_prefixes(row, tokenizer, chat_format, bounds, limit):
    """Select by untruncated prompt length, then supervise only the chosen reply."""
    history = []
    lengths = []
    for i, turn in enumerate(row["dialog"]):
        role, selected = turn["role"], turn["select"]
        if role not in ("bot", "user", "tool") or not isinstance(turn["content"], str):
            raise ValueError(f"Invalid dialog role or content at turn {i}")
        if type(selected) is not bool or (selected and role != "bot"):
            raise ValueError(f"Unexpected select at turn {i}")
        if role == "bot":
            prefix = {**row, "dialog": history}
            if chat_format == "telechat":
                messages, _ = telechat_messages(prefix)
                if not messages:
                    raise ValueError(f"Empty bot prompt at turn {i}")
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                text, _ = render(prefix)
                text += "<|im_start|>assistant\n"
            size = len(tokenizer.encode(text, add_special_tokens=False, truncation=False))
            lengths.append((i, size))
        history.append({**turn, "select": False})

    for i in choose_bot_indices(lengths, bounds, limit):
        yield {**row, "dialog": [*history[:i], {**history[i], "select": True}]}


def convert(source, output, tokenizer, max_length, chat_format="qwen", split_selected_bot=False,
            last_selected_bot=False, agent_max_bot_turns=None, agent_prompt_range=None):
    if output.suffix != ".jsonl":
        raise ValueError("Output must end in .jsonl for prepare_data.py")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter(read=0, written=0, dropped_no_supervision=0, supervised_tokens=0)
    length_bounds = (8192, 24576, 32768)
    length_counts = [0] * (len(length_bounds) + 1)
    opener = gzip.open if source.suffix == ".gz" else open
    print("Counting input lines...", file=sys.stderr, flush=True)
    with opener(source, "rt", encoding="utf-8-sig") as src:
        total = sum(1 for _ in src)
    print(f"Progress 0.0% (0/{total} lines)", file=sys.stderr, flush=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "rows.jsonl"
        with opener(source, "rt", encoding="utf-8-sig") as src, staged.open(
            "w", encoding="utf-8"
        ) as dst:
            for number, line in progress_lines(src, total):
                if not line.strip():
                    continue
                stats["read"] += 1
                try:
                    row = json.loads(line)
                    # Apply the OpenData policy before any optional prefix selection.
                    # Prefix modes can still mask earlier replies in each emitted row.
                    if not isinstance(row["dialog"], list):
                        raise ValueError("dialog must be an array")
                    for turn in row["dialog"]:
                        turn["select"] = turn["role"] == "bot"
                    samples = (row,)
                    if agent_max_bot_turns is not None:
                        samples = length_sampled_prefixes(
                            row, tokenizer, chat_format, agent_prompt_range, agent_max_bot_turns
                        )
                    elif split_selected_bot or last_selected_bot:
                        samples = selected_bot_prefixes(row, last_only=last_selected_bot)
                    for sample in samples:
                        stats["candidate_samples"] += 1
                        item = encode(sample, tokenizer, max_length, chat_format)
                        if item is None:
                            stats["dropped_no_supervision"] += 1
                            continue
                        dst.write(json.dumps(item, separators=(",", ":")) + "\n")
                        bucket = bisect.bisect_right(length_bounds, len(item["input_ids"]))
                        length_counts[bucket] += 1
                        stats["written"] += 1
                        stats["supervised_tokens"] += sum(item["loss_mask"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{source}, line {number}: {exc}") from exc
        if not stats["written"] and agent_max_bot_turns is None:
            raise ValueError(f"No supervised rows written: {dict(stats)}")
        os.link(staged, output)
    print(f"Progress 100.0% ({total}/{total} lines)", file=sys.stderr, flush=True)
    print(f"Output JSONL token lengths ({stats['written']} rows; 1K = 1024 tokens):", file=sys.stderr)
    for label, count in zip(("[0, 8K)", "[8K, 24K)", "[24K, 32K)", "[32K, +inf)"), length_counts):
        print(f"  {label}: {count}", file=sys.stderr)
    return dict(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="UTF-8 JSONL or JSONL.gz")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", "--agent-tokenizer", required=True, help="Target tokenizer directory or model ID")
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--seq-length", type=int, default=4096, help="Token limit per output row (default: 4096)")
    length.add_argument("--no-truncation", dest="seq_length", action="store_const", const=None,
                        help="Keep the full token sequence for each output row")
    parser.add_argument("--chat-format", choices=("qwen", "telechat"), default="qwen")
    turns = parser.add_mutually_exclusive_group()
    turns.add_argument("--all-selected-bots-one-sample", action="store_true",
                       help="Keep the conversation as one sample and supervise all bot replies regardless of select (default).")
    turns.add_argument("--split-selected-bot", action="store_true",
                        help="Emit one conversation prefix per bot, supervising only its final reply.")
    turns.add_argument("--last-selected-bot", action="store_true",
                       help="Emit only the prefix ending at the last bot and supervise that reply.")
    turns.add_argument("--agent-every-bot", action="store_true",
                       help="Sample all bot turns by prompt length, including select=false bots")
    parser.add_argument("--agent-max-bot-turns", type=int, help="Maximum chosen replies per source row")
    parser.add_argument("--agent-prompt-range", type=parse_token_range, metavar="LOW-HIGH",
                        help="Inclusive prompt-token range, e.g. 64k-128k")
    parser.add_argument("--trust-remote-code", "--agent-trust-remote-code", action="store_true")
    args = parser.parse_args()
    if args.seq_length is not None and args.seq_length < 1:
        parser.error("--seq-length must be positive")
    if args.agent_every_bot:
        if args.agent_prompt_range is None or args.agent_max_bot_turns is None or args.agent_max_bot_turns < 1:
            parser.error("--agent-every-bot requires --agent-prompt-range and positive --agent-max-bot-turns")
    elif args.agent_prompt_range is not None or args.agent_max_bot_turns is not None:
        parser.error("--agent-prompt-range and --agent-max-bot-turns require --agent-every-bot")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, use_fast=True, trust_remote_code=args.trust_remote_code
    )
    if args.chat_format == "qwen":
        if not {"<|im_start|>", "<|im_end|>"} <= set(tokenizer.all_special_tokens):
            parser.error("Qwen ChatML markers missing. For TeleChat use --chat-format telechat.")
    else:
        template = tokenizer.get_chat_template()
        required = ("<_bot>", "<_end>", "<tool_response>")
        if not all(marker in template for marker in required):
            parser.error("TeleChat template does not match the supported role and tool delimiters")
    tokenizer.truncation_side = "right"
    print(convert(args.input, args.output, tokenizer, args.seq_length, args.chat_format,
                  split_selected_bot=args.split_selected_bot, last_selected_bot=args.last_selected_bot,
                  agent_max_bot_turns=args.agent_max_bot_turns, agent_prompt_range=args.agent_prompt_range))


if __name__ == "__main__":
    main()
