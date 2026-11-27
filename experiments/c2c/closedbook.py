"""Closed-book free-form QA for the C2C unified evaluator (note appendix A2, the free-form E split).

Copied by eval_released.sh (and setup_venv.sh) into the clone as
``script/evaluation/closedbook_evaluator.py`` and run from the clone root in place of
``unified_evaluator.py``:

    python script/evaluation/closedbook_evaluator.py --config <job>/config.yaml

Upstream's only "triviaqa" is the LongBench task (with passages), so this file adds two closed-book
datasets without touching ``unified_evaluator.py``: it subclasses ``UnifiedEvaluator`` and keeps
upstream's model loading (``evaluate_on_gpu``), chat-template input preparation
(``prepare_model_inputs``, non-thinking template), generation call and result writer
(``save_results``, so the per-item ``*_cot.csv`` and ``*_summary.json`` keep their format). Only
the per-item loop differs: it loads the closed-book question, generates greedily, and scores the
first output line.

  triviaqa-cb  mandarjoshi/trivia_qa, config rc.nocontext, split validation (gold = aliases + value)
  nq-open      google-research-datasets/nq_open, split validation (gold = answer list)

Scoring (pre-registered, plan-adw-c2c-freeform-esplit.md): exact match after SQuAD normalisation of
the first line of the output against any gold alias. CSV fields reused: ``true_answer`` holds the
gold aliases as JSON, ``pred`` the first line, ``ground_truth_normalized`` the normalised aliases
(JSON), ``extracted_normalized`` the normalised first line.

The scoring helpers below import nothing heavy so CPU tests can load this file; the evaluator class
is built lazily by ``build_evaluator()`` on dl385. Python 3.10.
"""
from __future__ import annotations

import json
import re
import string
import sys
from typing import Any, Dict, List, Optional, Tuple

CLOSEDBOOK: Dict[str, Dict[str, Any]] = {
    "triviaqa-cb": {"dataset_name": "mandarjoshi/trivia_qa", "config": "rc.nocontext", "test_split": "validation",
                    "subjects": ["triviaqa-cb"]},
    "nq-open": {"dataset_name": "google-research-datasets/nq_open", "config": None, "test_split": "validation",
                "subjects": ["nq-open"]},
}
# Smoke test 2026-11-04 (20 items/arm): a zero-shot instruction, and then three exemplars inside the user
# turn, both left the released fuser writing a full sentence on the first line ("The next British Prime
# Minister after Arthur Balfour was ..."), which first-line EM cannot score. The exemplars are therefore
# real chat turns (user / assistant pairs) before the item's user turn. None is from either eval set. The
# prompt is not part of the pre-registration.
INSTRUCTION = "Answer with the answer only: a name, number, date or short phrase. Do not write a sentence."
PROMPT = INSTRUCTION + "\n\nQuestion: {question}"
FEWSHOT = (("What is the capital of France?", "Paris"),
           ("Who wrote the novel Nineteen Eighty-Four?", "George Orwell"),
           ("In which year did the Second World War end?", "1945"))
FEWSHOT_MESSAGES: List[Dict[str, str]] = [
    m for q, a in FEWSHOT for m in ({"role": "user", "content": PROMPT.format(question=q)},
                                     {"role": "assistant", "content": a})]
_THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


def normalize_answer(s: str) -> str:
    """SQuAD v1.1 normalisation: lower case, drop punctuation, drop articles, collapse whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def strip_think(content: str) -> Tuple[str, bool]:
    """Remove a leading <think>...</think> block (non-thinking template should emit none)."""
    m = _THINK.match(content)
    return (content[m.end():], True) if m else (content, False)


def first_line(content: str) -> str:
    text = content.strip()
    return text.split("\n", 1)[0].strip() if text else ""


def gold_aliases(dataset: str, example: Dict[str, Any]) -> List[str]:
    """Gold answer strings, de-duplicated, order kept."""
    if dataset == "triviaqa-cb":
        ans = example["answer"]
        cands = list(ans.get("aliases") or []) + [ans.get("value") or ""]
    elif dataset == "nq-open":
        cands = list(example["answer"])
    else:
        raise ValueError(f"not a closed-book dataset: {dataset}")
    out: List[str] = []
    for c in cands:
        c = str(c).strip()
        if c and c not in out:
            out.append(c)
    return out


def exact_match(pred_line: str, aliases: List[str]) -> bool:
    p = normalize_answer(pred_line)
    return bool(p) and any(p == normalize_answer(a) for a in aliases)


def build_prompt(question: str) -> str:
    q = question.strip()
    return PROMPT.format(question=q)


def build_evaluator():
    """Return the UnifiedEvaluator subclass (imports torch and the clone's evaluator)."""
    import os

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import numpy as np
    import torch
    from datasets import load_dataset
    from tqdm import tqdm

    import unified_evaluator as ue
    from rosetta.model.wrapper import RosettaModel

    for k, v in CLOSEDBOOK.items():
        ue.DATASET_CONFIGS.setdefault(k, v)

    class ClosedBookEvaluator(ue.UnifiedEvaluator):
        def _load_items(self):
            cfg = CLOSEDBOOK[self.dataset_name]
            if cfg["config"]:
                return load_dataset(cfg["dataset_name"], cfg["config"], split=cfg["test_split"])
            return load_dataset(cfg["dataset_name"], split=cfg["test_split"])

        def prepare_model_inputs(self, prompt, tokenizer, *args, **kwargs):
            """Upstream input preparation with the few-shot turns prepended to its one-message chat."""
            if self.dataset_name not in CLOSEDBOOK:
                return super().prepare_model_inputs(prompt, tokenizer, *args, **kwargs)
            orig = tokenizer.apply_chat_template

            def with_fewshot(messages, *a, **k):
                return orig(FEWSHOT_MESSAGES + list(messages), *a, **k)

            tokenizer.apply_chat_template = with_fewshot  # instance attribute shadows the method
            try:
                return super().prepare_model_inputs(prompt, tokenizer, *args, **kwargs)
            finally:
                del tokenizer.apply_chat_template

        @torch.no_grad()
        def evaluate_subject(self, subject, model, tokenizer, device, model_type="hf", llm_tokenizer=None):
            if self.dataset_name not in CLOSEDBOOK:
                return super().evaluate_subject(subject, model, tokenizer, device, model_type, llm_tokenizer)
            if model_type in ("two_stage", "two_stage_rosetta"):
                raise ValueError("closed-book adapter covers receiver / sharer / rosetta only")
            data = self._load_items()
            idx = list(range(0, len(data), int(self.eval_config.get("sample_interval", 1))))
            limit = self.eval_config.get("limit")
            if isinstance(limit, int) and limit > 0:
                idx = idx[:limit]
            cors: List[bool] = []
            length_stats: List[Dict[str, Any]] = []
            cot_logs: List[Dict[str, Any]] = []
            skipped = think_blocks = 0
            printed = False
            for i in tqdm(idx, desc=f"Evaluating {subject} (closed-book generate)"):
                ex = data[i]
                try:
                    aliases = gold_aliases(self.dataset_name, ex)
                    prompt = build_prompt(ex["question"])
                    prepared = self.prepare_model_inputs(
                        prompt=prompt, tokenizer=tokenizer, device=device, model_type=model_type,
                        llm_tokenizer=llm_tokenizer, answer_method="generate",
                        proportion=self.eval_config.get("kv_cache_proportion", 1.0),
                        order_mode=self.eval_config.get("kv_cache_order_mode", "front"))
                    inputs = prepared["inputs"]
                    outputs, latency_ms = self._measure_latency_ms(
                        lambda: model.generate(**inputs, **self.generation_config), device)
                    ids = inputs["input_ids"]
                    input_length = (ids[0] if isinstance(ids, list) else ids).shape[1]
                    if isinstance(model, RosettaModel):
                        gen = outputs[0][input_length:]
                    else:
                        gen = outputs[0][ids.shape[1]:]
                    content = tokenizer.decode(gen, skip_special_tokens=True).strip("\n")
                    body, had_think = strip_think(content)
                    think_blocks += int(had_think)
                    pred = first_line(body)
                    ok = exact_match(pred, aliases)
                except Exception as e:  # keep upstream's skip-and-count behaviour, but loudly
                    print(f"closedbook: error on {subject} #{i}: {e}", flush=True)
                    skipped += 1
                    continue
                if not printed:
                    print("\n================ Example IO ({}) ================".format(subject))
                    print("[Input with chat template]:\n" + str(prepared.get("printable_text", "")))
                    print("\n[Generated output]:\n" + content)
                    print(f"[first line] {pred!r}  [gold] {aliases[:5]}  [EM] {ok}")
                    print("================ End Example IO ================\n", flush=True)
                    printed = True
                cors.append(ok)
                gen_len = int(gen.shape[0])
                length_stats.append({"subject": subject, "question_id": i, "input_length": input_length,
                                     "gen_length": gen_len, "length_ratio": gen_len / max(input_length, 1),
                                     "is_correct": ok, "pred": pred, "true_answer": aliases[0] if aliases else ""})
                cot_logs.append({
                    "subject": subject, "question_id": i, "question": ex["question"],
                    "true_answer": json.dumps(aliases, ensure_ascii=False), "pred": pred, "is_correct": ok,
                    "answer_method": "generate", "cot_pred": pred, "cot_input_length": input_length,
                    "cot_gen_length": gen_len, "cot_output": content, "answer_latency_ms": float(latency_ms),
                    "extraction_method_used": "first_line_em",
                    "ground_truth_normalized": json.dumps([normalize_answer(a) for a in aliases], ensure_ascii=False),
                    "extracted_normalized": normalize_answer(pred),
                })
            acc = float(np.mean(cors)) if cors else 0.0
            print(f"{subject} accuracy: {acc*100:.2f}% (evaluated on {len(cors)} samples, skipped {skipped}, "
                  f"think blocks stripped {think_blocks})", flush=True)
            return (np.array(cors) if cors else None), acc, None, length_stats, cot_logs

        def run(self):
            """Single GPU, in process (no mp.spawn): the shuffle hook's previous-item state stays in one process."""
            if self.dataset_name not in CLOSEDBOOK:
                return super().run()
            res: Dict[int, Any] = {}
            self.evaluate_on_gpu(0, self.eval_config["gpu_ids"][0], [self.dataset_name], res)
            self.save_results(*self.merge_results(res))

    return ClosedBookEvaluator


def main(argv: Optional[list] = None) -> int:
    import argparse

    import yaml

    ap = argparse.ArgumentParser(description="closed-book C2C evaluator")
    ap.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    print("Using config: ", a.config)
    cls = build_evaluator()
    cls(cfg).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
