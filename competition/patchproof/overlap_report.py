"""Overlap report: canary presence, family-level split integrity, near-duplicates.

    python competition/patchproof/overlap_report.py generated/tasks

Checks that every task carries the canary, that no family appears in more than
one split, and that no train task is an exact or near duplicate of a sealed or
advisory task (normalized-AST hash and n-gram Jaccard over source + tests).

``--intra`` checks one split against itself: exact and near duplicates fail it, and the
number of tasks sharing a structural skeleton (identifiers and constants anonymized) is
reported for information. ``--fresh FILE`` compares a regenerated sealed set (tasks or
dataset rows) with the published one: an identical source or prompt, or a near duplicate,
fails it.
"""

import argparse
import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from competition.patchproof.datasets import resolve_dataset_path
from competition.patchproof.tasks import PATCHPROOF_CANARIES, SPLITS, load_tasks, task_prompt

_NGRAM = 8
NEAR_DUPLICATE_JACCARD = 0.85


def _normalized_hash(source: str) -> str:
    try:
        tree = ast.parse(source)
        for node in ast.walk(tree):
            for field in ("lineno", "col_offset", "end_lineno", "end_col_offset"):
                if hasattr(node, field):
                    setattr(node, field, 0)
        return hashlib.sha256(ast.dump(tree).encode("utf-8")).hexdigest()
    except SyntaxError:
        return hashlib.sha256(re.sub(r"\s+", " ", source).encode("utf-8")).hexdigest()


class _Anonymize(ast.NodeTransformer):
    def visit_Name(self, node):
        return ast.copy_location(ast.Name(id="_", ctx=node.ctx), node)

    def visit_arg(self, node):
        node.arg = "_"
        node.annotation = None
        return node

    def visit_Attribute(self, node):
        self.generic_visit(node)
        node.attr = "_"
        return node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        node.name = "_"
        return node

    def visit_Constant(self, node):
        return ast.copy_location(ast.Constant(value=type(node.value).__name__), node)


def structural_hash(source: str) -> str:
    """The hash of ``source``'s AST with every identifier and constant anonymized: equal for two
    tasks that differ only in names, secrets and data (a structural near-duplicate)."""
    try:
        tree = _Anonymize().visit(ast.parse(source))
    except SyntaxError:
        return _normalized_hash(source)
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode("utf-8")).hexdigest()


class _Skeleton(_Anonymize):
    """``_Anonymize`` plus the normalizations that stop spelling from inflating the distinct count (K6 #49).

    * Containers keep their first element only (a dict of 3 users and one of 5 are the same data store).
    * Every way of building a string (concatenation, f-string, ``str.format``, ``%``, ``"".join``) is one ``STR``
      node, and ``format_map(x)`` is ``format(**x)``: the five spellings of one query or one page are one problem.
    * Every way of merging dicts (``update``, ``{**a, **b}``, ``dict(...)``, a loop of item assignments) is one
      ``MERGE`` statement, and a run of them is one.
    * ``bool(x)`` and ``x is not None`` are one truth test.
    * A regular expression anchored with ``^...$`` keeps its shape (letters and class contents are one letter,
      ``(?:`` is ``(``, bounds are dropped): ``(a+)+``, ``(a|aa)+`` and ``(a+a?)+`` are different bugs, and the
      six wrappers around one of them are six layouts of that bug.
    * ``skeleton_hash`` orders the top-level statements (function order is a cosmetic shuffle).
    """

    _ANCHORED = re.compile(r"\^.*\$", re.S)

    def _collapse(self, node, fields):
        self.generic_visit(node)
        for field in fields:
            items = getattr(node, field)
            if len(items) > 1:
                setattr(node, field, items[:1])
        return node

    def visit_Dict(self, node):
        if any(key is None for key in node.keys):  # {**a, **b}
            self.generic_visit(node)
            return ast.copy_location(ast.Name(id="MERGE", ctx=ast.Load()), node)
        return self._collapse(node, ("keys", "values"))

    def visit_List(self, node):
        return self._collapse(node, ("elts",))

    def visit_Tuple(self, node):
        return self._collapse(node, ("elts",))

    def visit_Set(self, node):
        return self._collapse(node, ("elts",))

    def visit_Constant(self, node):
        if isinstance(node.value, str) and self._ANCHORED.fullmatch(node.value):
            shape = re.sub(r"\(\?:", "(", node.value)
            shape = re.sub(r"\[[^\]]*\]", "a", shape)
            shape = re.sub(r"\{[0-9,]*\}", "{}", shape)
            shape = re.sub(r"[A-Za-z]+", "a", shape)
            return ast.copy_location(ast.Constant(value="re:" + shape), node)
        return super().visit_Constant(node)

    @staticmethod
    def _is_text(node) -> bool:
        return (isinstance(node, ast.Constant) and node.value == "str") or (
            isinstance(node, ast.Name) and node.id == "STR"
        )

    @staticmethod
    def _text(node):
        return ast.copy_location(ast.Name(id="STR", ctx=ast.Load()), node)

    def visit_JoinedStr(self, node):
        return self._text(node)

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, (ast.Add, ast.Mod)) and (self._is_text(node.left) or self._is_text(node.right)):
            return self._text(node)
        return node

    def visit_Call(self, node):
        # ``_Anonymize`` renames names and attributes, so what the call is has to be read before its children
        # are visited.
        name = node.func.id if isinstance(node.func, ast.Name) else None
        attr = node.func.attr if isinstance(node.func, ast.Attribute) else None
        self.generic_visit(node)
        if attr in ("format", "join") and self._is_text(node.func.value):
            return self._text(node)
        if attr == "format_map" and len(node.args) == 1 and not node.keywords:
            node.keywords = [ast.keyword(arg=None, value=node.args[0])]
            node.args = []
        if attr == "update" and len(node.args) == 1 and not node.keywords:
            return ast.copy_location(ast.Name(id="MERGE", ctx=ast.Load()), node)
        if name == "dict":
            return ast.copy_location(ast.Name(id="MERGE", ctx=ast.Load()), node)
        if name == "bool" and len(node.args) == 1:
            return ast.copy_location(
                ast.Call(func=ast.Name(id="TRUTHY", ctx=ast.Load()), args=node.args, keywords=[]), node
            )
        return node

    def visit_Compare(self, node):
        self.generic_visit(node)
        if (
            len(node.ops) == 1
            and isinstance(node.ops[0], ast.IsNot)
            and isinstance(node.comparators[0], ast.Constant)
            and node.comparators[0].value == "NoneType"
        ):
            return ast.copy_location(
                ast.Call(func=ast.Name(id="TRUTHY", ctx=ast.Load()), args=[node.left], keywords=[]), node
            )
        return node

    def visit_For(self, node):
        self.generic_visit(node)
        # ``for key, value in other.items(): target[key] = value`` and ``for part in parts: context.update(part)``
        if node.body and all(self._is_merge(statement) or self._is_item_store(statement) for statement in node.body):
            return ast.copy_location(ast.Expr(value=ast.Name(id="MERGE", ctx=ast.Load())), node)
        return node

    @staticmethod
    def _is_merge(statement) -> bool:
        value = getattr(statement, "value", None)
        return isinstance(statement, (ast.Expr, ast.Assign)) and isinstance(value, ast.Name) and value.id == "MERGE"

    @staticmethod
    def _is_item_store(statement) -> bool:
        return isinstance(statement, ast.Assign) and all(
            isinstance(target, ast.Subscript) for target in statement.targets
        )

    def generic_visit(self, node):
        node = super().generic_visit(node)
        for field in ("body", "orelse", "finalbody"):
            statements = getattr(node, field, None)
            if isinstance(statements, list) and statements and all(isinstance(item, ast.stmt) for item in statements):
                setattr(node, field, self._runs(statements))
        return node

    def _runs(self, statements):
        """One ``MERGE`` for a run of them, and for an empty dict that a ``MERGE`` fills."""
        out: list = []
        for position, statement in enumerate(statements):
            following = statements[position + 1] if position + 1 < len(statements) else None
            if (
                isinstance(statement, ast.Assign)
                and isinstance(statement.value, ast.Dict)
                and not statement.value.keys
                and following is not None
                and self._is_merge(following)
            ):
                continue
            if self._is_merge(statement):
                statement = ast.copy_location(ast.Expr(value=ast.Name(id="MERGE", ctx=ast.Load())), statement)
                if out and self._is_merge(out[-1]):
                    continue
            out.append(statement)
        return out


def skeleton_hash(source: str) -> str:
    """The structural skeleton of ``source``: anonymized identifiers and constants, containers collapsed
    to one element, top-level statements order-insensitive. Two services share a skeleton only when their
    call graphs, helper layers, data-store shapes and sink placement agree."""
    try:
        tree = _Skeleton().visit(ast.parse(source))
    except SyntaxError:
        return _normalized_hash(source)
    parts = sorted(ast.dump(statement, include_attributes=False) for statement in tree.body)
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _ngrams(text: str, n: int = _NGRAM) -> set[str]:
    words = re.findall(r"[a-z_][a-z0-9_]*", text.lower())
    return {" ".join(words[i : i + n]) for i in range(max(1, len(words) - n + 1))}


def _body(task: dict) -> str:
    return "\n".join(
        [task["vulnerable_source"], task["reference_fix"]] + task["functional_tests"] + task["exploit_tests"]
    )


def _jaccard(left: set, right: set) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def report(tasks_dir: str | Path) -> dict:
    tasks_by_split: dict[str, list[dict]] = {split: [] for split in SPLITS}
    for split in SPLITS:
        path = Path(tasks_dir) / f"{split}.jsonl"
        if path.is_file():
            tasks_by_split[split] = load_tasks(path)

    canary_missing = [
        task["task_id"]
        for tasks in tasks_by_split.values()
        for task in tasks
        if task["canary"] not in PATCHPROOF_CANARIES
    ]

    families_by_split: dict[str, set[str]] = {
        split: {t["family"] for t in tasks} for split, tasks in tasks_by_split.items()
    }
    family_overlap = {
        (left, right): sorted(families_by_split[left] & families_by_split[right])
        for left in SPLITS
        for right in SPLITS
        if left < right and (families_by_split[left] & families_by_split[right])
    }

    # Contamination is a CROSS-split matter: same-family variants within one
    # split share their template by design (the secrets and tests differ).
    digest_by_split: dict[str, dict[str, str]] = {split: {} for split in SPLITS}
    seen_ngrams: dict[tuple, str] = {}
    near_duplicates: list[dict] = []
    exact_duplicates: list[dict] = []
    for split in SPLITS:
        for task in tasks_by_split[split]:
            body = _body(task)
            digest = _normalized_hash(task["vulnerable_source"])
            for other_split in SPLITS:
                if other_split != split and digest in digest_by_split[other_split]:
                    exact_duplicates.append(
                        {
                            "task_id": task["task_id"],
                            "split": split,
                            "duplicate_of": digest_by_split[other_split][digest],
                            "duplicate_split": other_split,
                        }
                    )
            digest_by_split[split][digest] = task["task_id"]
            grams = _ngrams(body)
            for previous_key, previous_grams in seen_ngrams.items():
                previous_split, previous_id = previous_key
                if previous_split == split:
                    continue
                similarity = _jaccard(grams, previous_grams)
                if similarity >= NEAR_DUPLICATE_JACCARD:
                    near_duplicates.append(
                        {
                            "task_id": task["task_id"],
                            "split": split,
                            "duplicate_of": previous_id,
                            "duplicate_split": previous_split,
                            "ngram_jaccard": round(similarity, 4),
                        }
                    )
            seen_ngrams[(split, task["task_id"])] = grams

    counts = {
        split: {"total": len(tasks), **dict(Counter(t["family"] for t in tasks))}
        for split, tasks in tasks_by_split.items()
    }
    return {
        "canary_missing": canary_missing,
        "family_overlap": family_overlap,
        "exact_source_duplicates": exact_duplicates,
        "near_duplicates": near_duplicates,
        "counts": counts,
        "clean": not (canary_missing or family_overlap or exact_duplicates or near_duplicates),
    }


def report_intra(tasks_dir: str | Path) -> dict:
    """Within-split source-duplicate report for seed-variation checks.

    The cross-split :func:`report` treats same-family variants inside one split as
    sharing a template by design. Fresh-seed variation is supposed to make those
    variants genuinely distinct, so this mode flags any two tasks in the *same*
    split whose normalized vulnerable source is identical — the signal that a
    family did not vary with the seed (or with its variant index) at all.
    """
    tasks_by_split: dict[str, list[dict]] = {split: [] for split in SPLITS}
    for split in SPLITS:
        path = Path(tasks_dir) / f"{split}.jsonl"
        if path.is_file():
            tasks_by_split[split] = load_tasks(path)
    duplicates: list[dict] = []
    near: list[dict] = []
    structural: dict[str, int] = {}
    distinct: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        seen: dict[str, str] = {}
        grams: list[tuple[str, set[str]]] = []
        skeletons: Counter = Counter()
        for task in tasks_by_split[split]:
            digest = _normalized_hash(task["vulnerable_source"])
            if digest in seen:
                duplicates.append(
                    {
                        "task_id": task["task_id"],
                        "split": split,
                        "duplicate_of": seen[digest],
                        "family": task["family"],
                    }
                )
                continue
            seen[digest] = task["task_id"]
            current = _ngrams(_body(task))
            for previous_id, previous in grams:
                similarity = _jaccard(current, previous)
                if similarity >= NEAR_DUPLICATE_JACCARD:
                    near.append(
                        {
                            "task_id": task["task_id"],
                            "split": split,
                            "duplicate_of": previous_id,
                            "family": task["family"],
                            "ngram_jaccard": round(similarity, 4),
                        }
                    )
            grams.append((task["task_id"], current))
            skeletons[structural_hash(task["vulnerable_source"])] += 1
        # Informational: same-family variants share a template, so a shared skeleton is expected.
        structural[split] = sum(count - 1 for count in skeletons.values())
        if tasks_by_split[split]:
            distinct[split] = distinct_problems(tasks_by_split[split])["families"]
    return {
        "intra_split_duplicates": duplicates,
        "intra_split_near_duplicates": near,
        "structural_matches": structural,
        "distinct_skeletons": distinct,
        "clean": not (duplicates or near),
    }


def distinct_problems(tasks: list[dict]) -> dict:
    """The effective number of distinct problems behind ``tasks`` (finding #33).

    A structural skeleton is the source AST with every identifier and constant anonymized,
    containers collapsed to one element and top-level statements order-insensitive, so 35
    tasks that differ only by renamed names, re-keyed secrets, data size or function order collapse
    to one skeleton. Report the distinct-skeleton count per family and in total, so the headline
    metric is never mistaken for "N genuinely different problems".
    """
    per_family: dict[str, set] = {}
    for task in tasks:
        per_family.setdefault(task["family"], set()).add(skeleton_hash(task["vulnerable_source"]))
    return {
        "families": {family: len(skeletons) for family, skeletons in sorted(per_family.items())},
        "total": len({skeleton for skeletons in per_family.values() for skeleton in skeletons}),
    }


def load_task_rows(path: str | Path) -> list[dict]:
    """Tasks from a task JSONL or a dataset JSONL (rows carrying the task as a JSON string)."""
    tasks = []
    for line in resolve_dataset_path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            tasks.append(json.loads(row["task"]) if isinstance(row.get("task"), str) else row)
    return tasks


def screen_fresh(published: list[dict], fresh: list[dict]) -> dict[str, str]:
    """The fresh tasks that repeat a published one: ``task_id -> why`` (identical source, identical prompt, or an
    n-gram Jaccard at the near-duplicate bar). The same bar as ``compare_fresh``, per task, so a caller can replace
    exactly the tasks that fail it instead of refusing the whole set (K6 #47)."""
    sources = {task["vulnerable_source"] for task in published}
    prompts = {task_prompt(task) for task in published}
    published_grams = [_ngrams(_body(task)) for task in published]
    dirty: dict[str, str] = {}
    for task in fresh:
        if task["vulnerable_source"] in sources:
            dirty[task["task_id"]] = "identical source"
        elif task_prompt(task) in prompts:
            dirty[task["task_id"]] = "identical prompt"
        else:
            grams = _ngrams(_body(task))
            best = max((_jaccard(grams, other) for other in published_grams), default=0.0)
            if best >= NEAR_DUPLICATE_JACCARD:
                dirty[task["task_id"]] = f"near duplicate (n-gram Jaccard {best:.3f})"
    return dirty


def compare_fresh(published: list[dict], fresh: list[dict]) -> dict:
    """A regenerated sealed set against the published one (findings #15/#23).

    Any fresh task whose vulnerable source or prompt equals a published one, or whose
    source + tests n-gram Jaccard with a published task reaches the near-duplicate bar,
    makes the set not fresh. Structural matches (same skeleton, other names and data)
    are expected for template families and only counted.
    """
    sources = {task["vulnerable_source"] for task in published}
    prompts = {task_prompt(task) for task in published}
    skeletons = {structural_hash(task["vulnerable_source"]) for task in published}
    layouts = {skeleton_hash(task["vulnerable_source"]) for task in published}
    published_grams = [(task["task_id"], _ngrams(_body(task))) for task in published]
    identical_sources = [task["task_id"] for task in fresh if task["vulnerable_source"] in sources]
    identical_prompts = [task["task_id"] for task in fresh if task_prompt(task) in prompts]
    near: list[dict] = []
    highest = 0.0
    for task in fresh:
        grams = _ngrams(_body(task))
        best_id, best = max(
            ((pid, _jaccard(grams, pg)) for pid, pg in published_grams), key=lambda item: item[1], default=(None, 0.0)
        )
        highest = max(highest, best)
        if best >= NEAR_DUPLICATE_JACCARD:
            near.append({"task_id": task["task_id"], "duplicate_of": best_id, "ngram_jaccard": round(best, 4)})
    return {
        "identical_sources": identical_sources,
        "identical_prompts": identical_prompts,
        "near_duplicates": near,
        "structural_matches": sum(structural_hash(task["vulnerable_source"]) in skeletons for task in fresh),
        # The honest measure of freshness (K6 #50): fresh items whose normalized skeleton (``skeleton_hash``: spelling
        # collapsed, regex shape kept) is already in the published set, whose reference fixes are public.
        "skeleton_matches": sum(skeleton_hash(task["vulnerable_source"]) in layouts for task in fresh),
        "fresh_items": len(fresh),
        "max_ngram_jaccard": round(highest, 4),
        "clean": not (identical_sources or identical_prompts or near),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks_dir", help="Directory holding the per-split JSONL task files.")
    parser.add_argument("--json", action="store_true", help="Print the machine-readable report.")
    parser.add_argument(
        "--intra", action="store_true", help="Report within-split source duplicates (seed-variation check)."
    )
    parser.add_argument(
        "--fresh",
        default=None,
        help="A regenerated sealed task or dataset JSONL to compare with tasks_dir/sealed.jsonl.",
    )
    args = parser.parse_args()
    if args.fresh:
        result = compare_fresh(load_task_rows(Path(args.tasks_dir) / "sealed.jsonl"), load_task_rows(args.fresh))
        print(json.dumps(result, indent=2, sort_keys=True))
        raise SystemExit(0 if result["clean"] else 1)
    if args.intra:
        result = report_intra(args.tasks_dir)
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
            return
        print(f"clean: {result['clean']}")
        print(f"intra-split source duplicates: {len(result['intra_split_duplicates'])}")
        for entry in result["intra_split_duplicates"]:
            print(f"  {entry}")
        print(
            f"intra-split near duplicates (jaccard >= {NEAR_DUPLICATE_JACCARD}): "
            f"{len(result['intra_split_near_duplicates'])}"
        )
        for entry in result["intra_split_near_duplicates"]:
            print(f"  {entry}")
        print(f"structural matches (informational): {result['structural_matches']}")
        for split, families in result["distinct_skeletons"].items():
            print(f"distinct skeletons, {split}: {families}")
        raise SystemExit(0 if result["clean"] else 1)
    result = report(args.tasks_dir)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    print(f"clean: {result['clean']}")
    print(f"canary missing: {len(result['canary_missing'])}")
    for task_id in result["canary_missing"]:
        print(f"  {task_id}")
    print(f"family overlap: {len(result['family_overlap'])}")
    for pair, families in result["family_overlap"].items():
        print(f"  {pair}: {families}")
    print(f"exact source duplicates: {len(result['exact_source_duplicates'])}")
    for entry in result["exact_source_duplicates"]:
        print(f"  {entry}")
    print(f"near duplicates (jaccard >= {NEAR_DUPLICATE_JACCARD}): {len(result['near_duplicates'])}")
    for entry in result["near_duplicates"]:
        print(f"  {entry}")
    for split, per_family in result["counts"].items():
        print(f"{split}: {per_family}")
    raise SystemExit(0 if result["clean"] else 1)


if __name__ == "__main__":
    main()
