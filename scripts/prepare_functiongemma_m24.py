"""Private M24 preparation: cross-operation connected families and interleaved order."""
import collections
import hashlib
import json
import random
import re
from pathlib import Path
import pyarrow.parquet as pq
from prepare_functiongemma_m23 import abstract, key

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'runs/functiongemma-m24'
POS = ['draft_reminder', 'find_reminders', 'preview_removal']
read = lambda p: json.loads(p.read_text())


def save(p, value):
    assert not p.exists(), p
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2) + '\n')


def masked_text(row):
    """No operation identity or task/time label in the lexical family key."""
    text = row.get('family_template', row['text'])
    ranges = []
    if row.get('source_parse'):
        _, _, ranges, _ = abstract({'utterance': text, 'semantic_parse': row['source_parse']})
    elif 'family_template' not in row:
        for field, value in row['arguments'].items():
            if field in {'task', 'when'} and value in text:
                start = text.index(value)
                ranges.append((start, start + len(value), 'VALUE'))
    for a, b, label in sorted(ranges, reverse=True):
        token = ' PERSON ' if label == 'PERSON_REMINDED' else ' VALUE '
        text = text[:a] + token + text[b:]
    text = re.sub(r'\{(?:task|when|v|activity)\}', ' VALUE ', text)
    text = re.sub(r'\b(?:me|my|i|myself|mine)\b', ' PERSON ', text, flags=re.I)
    return key(text)


def family_components(rows):
    """Link lexical aliases and declared contrast families across every label."""
    parent = {}
    def find(a):
        parent.setdefault(a, a)
        if parent[a] != a:
            parent[a] = find(parent[a])
        return parent[a]
    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)
    aliases = []
    for row in rows:
        keys = ['text:' + key(row['text']), 'mask:' + masked_text(row)]
        if row.get('contrast_family'):
            keys.append('contrast:' + row['contrast_family'])
        aliases.append(keys)
        for item in keys:
            union(keys[0], item)
    return [hashlib.sha256(find(keys[0]).encode()).hexdigest() for keys in aliases]


def interleave(rows, seed=42):
    """Deterministic weighted buckets; shuffle small blocks, never repeat a row."""
    rng = random.Random(seed)
    buckets = collections.defaultdict(list)
    for row in rows:
        buckets[row.get('clarification_subtype') or row['operation']].append(row)
    for values in buckets.values():
        rng.shuffle(values)
    sizes = {k: len(v) for k, v in buckets.items()}
    used = collections.Counter()
    ordered = []
    for offset in range(0, len(rows), 40):
        block = []
        for position in range(offset, min(offset + 40, len(rows))):
            eligible = [k for k, v in buckets.items() if v]
            chosen = max(eligible, key=lambda k: ((position + 1) * sizes[k] / len(rows) - used[k], k))
            block.append(buckets[chosen].pop())
            used[chosen] += 1
        rng.shuffle(block)
        ordered.extend(block)
    assert len({x['source_id'] for x in ordered}) == len(rows)
    return ordered


def subtype(row):
    if row['operation'] != 'request_clarification':
        return None
    if row['arguments'].get('field') == 'operation':
        return 'conflicting_operations'
    return ('removal_missing_or_unresolved_selector' if re.search(
        r'\b(?:delete|remove|cancel|erase|get rid|clear|discard|drop|purge)\b', row['text'], re.I)
        else 'creation_missing_task')


def main():
    rng = random.Random(42)
    old = []
    m23spec = read(ROOT / 'runs/functiongemma-m23/synthetic-spec.json')
    for milestone, directory in [('m22', 'data-v2'), ('m23', 'data')]:
        for split in ['train', 'selection', 'comparison']:
            for original in read(ROOT / f'runs/functiongemma-{milestone}/{directory}/{split}.json'):
                row = dict(original, old_exposure='train' if split == 'train' else 'evaluation')
                if milestone == 'm23' and row['source_id'].startswith('constructed:'):
                    _, _, category, family, _ = row['source_id'].split(':')
                    pattern = m23spec[category][split][int(family)]
                    row['family_template'] = pattern[0] if isinstance(pattern, list) else pattern
                old.append(row)
    excluded = read(ROOT / 'runs/functiongemma-m23/eligible-inventory.json')['excluded_positive_source_ids']
    bad_ids = {v for values in excluded.values() for v in values}
    natural = [dict(x, source_kind='natural_TOPv2_train') for x in read(
        ROOT / 'runs/functiongemma-m22/data-v2/pool.json') if x['source_id'] not in bad_ids]
    reject = collections.Counter()
    for row in read(ROOT / 'runs/functiongemma-m23/data/natural-negative-pool.json'):
        if row['operation'] == 'request_clarification' and re.search(r'\b(?:all|every|any)\b', row['text'], re.I):
            reject['ambiguous_plural_or_bulk_negative_quarantine'] += 1
            continue
        natural.append(dict(row))
    # Reuse valid prior constructed supervision; prior evaluation never becomes training.
    reused = [dict(x) for x in old if x['old_exposure'] == 'train' and x['source_id'].startswith('constructed:')]
    curated = read(R / 'curated-spec.json')['records']
    held_texts = set()
    for split in ['eval', 'test']:
        held_texts.update(key(x) for x in pq.read_table(next((ROOT / 'runs/functiongemma-m22/raw').glob(split+'*.parquet')),
                         columns=['utterance']).column('utterance').to_pylist())
    candidates = []
    for row in natural + reused + curated:
        if key(row['text']) in held_texts:
            reject['reserved_source_text_collision'] += 1
        else:
            candidates.append(row)
    curated = [x for x in candidates if x['source_kind'] == 'agent_constructed_m24']
    groups = family_components(old + candidates)
    for row, group in zip(old + candidates, groups):
        row['group'] = group
    exposed = {x['group'] for x in old if x['old_exposure'] == 'evaluation'}
    trained = {x['group'] for x in old if x['old_exposure'] == 'train'}
    old_ids = {x['source_id'] for x in old}
    old_texts = {key(x['text']) for x in old}
    used_groups, used_ids, used_texts = set(), set(), set()
    splits = {s: [] for s in ['comparison', 'selection', 'train']}

    def choose(pool, n, split):
        groups = collections.defaultdict(list)
        for row in pool:
            if row['group'] in used_groups or row['group'] in exposed:
                continue
            if split != 'train' and (row['group'] in trained or row['source_id'] in old_ids or key(row['text']) in old_texts):
                continue
            groups[row['group']].append(row)
        names = sorted(groups)
        rng.shuffle(names)
        # Small natural groups avoid wasting the scarce fresh search/removal capacity.
        names.sort(key=lambda g: len(groups[g]))
        result = []
        for g in names:
            if len(result) >= n:
                break
            values = groups[g]
            rng.shuffle(values)
            for row in values:
                if len(result) == n:
                    break
                if row['source_id'] in used_ids or key(row['text']) in used_texts:
                    continue
                result.append(row)
                used_ids.add(row['source_id']); used_texts.add(key(row['text']))
            if values and any(x['group'] == g for x in result):
                used_groups.add(g)
        assert len(result) == n, (split, n, len(result))
        splits[split].extend(result)

    # Reserve entire authored contrast bundles before any natural training choice.
    for split in ['comparison', 'selection']:
        for row in curated:
            if row['partition'] == split and row['group'] not in exposed | trained:
                if row['source_id'] not in used_ids and key(row['text']) not in used_texts:
                    splits[split].append(row);used_ids.add(row['source_id']);used_texts.add(key(row['text']));used_groups.add(row['group'])
        assert all(x['group'] not in exposed | trained for x in splits[split])
    for split, counts in [('comparison', [130, 70, 40]), ('selection', [40, 15, 15])]:
        for op, count in zip(POS, counts):
            choose([x for x in natural if x['operation'] == op], count, split)
        for op, target in [('request_clarification', 100 if split == 'comparison' else 60),
                           ('unsupported_request', 100 if split == 'comparison' else 60)]:
            have = sum(x['operation'] == op for x in splits[split])
            choose([x for x in natural if x['operation'] == op], target - have, split)
    # Select all useful authored training contrasts first; bounded final quotas remain.
    pool = [x for x in candidates if x.get('partition', 'train') == 'train' and x['group'] not in used_groups | exposed]
    quotas = {'draft_reminder': 700, 'find_reminders': 400, 'preview_removal': 340,
              'request_clarification': 400, 'unsupported_request': 360}
    # Training can share a family internally; reservation is across partitions only.
    for op, count in quotas.items():
        values = [x for x in pool if x['operation'] == op]
        rng.shuffle(values)
        authored = [x for x in values if x['source_kind'] == 'agent_constructed_m24']
        remainder = [x for x in values if x['source_kind'] != 'agent_constructed_m24']
        if op in POS:
            shapes = collections.defaultdict(list)
            for row in remainder:
                shapes[tuple(sorted(row['arguments']))].append(row)
            pattern = ([('task','when')]*3 + [('task',)]*2 + [('when',)]*2 + [()] if op == 'find_reminders'
                       else [('task','when')]*2 + [('task',)])
            balanced = []
            while any(shapes.values()):
                progressed = False
                for shape in pattern:
                    if shapes[shape]:
                        balanced.append(shapes[shape].pop());progressed = True
                if not progressed:
                    for shape in sorted(shapes):
                        if shapes[shape]:balanced.append(shapes[shape].pop())
            values = authored + balanced
        else:
            values = authored + remainder
        chosen = []
        for row in values:
            if len(chosen) == count:
                break
            if row['source_id'] in used_ids or key(row['text']) in used_texts:
                continue
            chosen.append(row);used_ids.add(row['source_id']);used_texts.add(key(row['text']))
        assert len(chosen) == count, (op, len(chosen), count)
        splits['train'].extend(chosen)
    for split, rows in splits.items():
        for row in rows:
            row['clarification_subtype'] = row.get('clarification_subtype') or subtype(row)
            row.pop('old_exposure', None)
        if split == 'train':
            rows = interleave(rows)
        else:
            rng.shuffle(rows)
        splits[split] = rows
        save(R / f'data/{split}.json', rows)
    for a, b in [('train', 'selection'), ('train', 'comparison'), ('selection', 'comparison')]:
        assert not {x['group'] for x in splits[a]} & {x['group'] for x in splits[b]}
    summary = {'distribution': {s: {'n': len(xs), 'operations': dict(collections.Counter(x['operation'] for x in xs)),
        'origin': dict(collections.Counter(x['source_kind'] for x in xs)),
        'clarification_subtypes': dict(collections.Counter(x['clarification_subtype'] for x in xs if x['clarification_subtype'])),
        'families': len({x['group'] for x in xs})} for s, xs in splits.items()},
        'excluded': dict(reject), 'family_rule': 'Connected exact text, label-independent source-span masking and explicit authored contrast parent; no operation in keys',
        'training_clarification_target_adjustment': '400 rather than600: scarce clean natural clarification and maximum two contextual variants per new authored frame; no entity permutation inflation.',
        'human_review': 'Agent-authored and agent-reviewed references only; owner review not yet performed',
        'training_blocks': [{'start': i + 1, 'operations': dict(collections.Counter(x['operation'] for x in splits['train'][i:i+100]))} for i in range(0, len(splits['train']), 100)]}
    save(R / 'data/preparation.json', summary)
    sample = []
    for op in POS + ['request_clarification', 'unsupported_request']:
        values = [x for x in splits['selection'] if x['operation'] == op]
        sample += rng.sample(values, min(8, len(values)))
    save(R / 'data/owner-review.json', {'instructions': 'Judge intent/outcome first. task/when must be exact source spans; no inferred dates. Clarify essential missing task/selector or multiple operations; task-only draft and unfiltered search are supported. Mark ambiguity rather than repair references. This is not yet human-reviewed.', 'records': sample})
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
