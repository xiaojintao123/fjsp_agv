"""Input-only alias groups registered before completion; descriptive MC follow-up."""
from collections import defaultdict
import csv
from pathlib import Path
import shutil

from .aligned_value_calibration import read
from .atomic_io import atomic_json
from .paired_common import digest, fingerprint


def register(root):
    root = Path(root).resolve()
    if (root/'complete.json').exists():
        raise RuntimeError('Input-group protocol must be frozen before completed MC outcomes')
    p = read(root/'plan.json')
    groups = defaultdict(dict)
    for spec in p['states']:
        row = read(spec['source_result'])
        groups[spec['seed'], spec['data_seed'], spec['horizon']][spec['choice']] = row
    pairs = []
    for key, sides in sorted(groups.items()):
        a, b = sides[0], sides[1]
        resource_equal = a['post_g'] == b['post_g'] and a['post_extra'][:36] == b['post_extra'][:36]
        operation_equal = a['post_g'] == b['post_g'] and a['post_extra'] == b['post_extra']
        pairs.append({'seed': key[0], 'data_seed': key[1], 'horizon': key[2],
                      'resource_inputs_identical': resource_equal, 'operation_inputs_identical': operation_equal,
                      'category': 'both_alias' if operation_equal else ('resource_alias_operation_separates' if resource_equal else 'both_different'),
                      'source_feature_hashes': [fingerprint((r['post_g'], r['post_extra'])) for r in (a, b)],
                      'block_delta': b['block_reward']-a['block_reward']})
    archive = root/'analysis_source'
    archive.mkdir(exist_ok=True)
    shutil.copy2(__file__, archive/Path(__file__).name)
    protocol = {'purpose': 'Secondary diagnostic only; categories use prior frozen input arrays, never new tail outcomes.',
                'registered_before_complete': True, 'pairs': pairs,
                'analysis': 'Tail-only mean delta=paired entry-Q mean minus known block delta. Flag abs(delta)>max(1e-6,2paired_SE) descriptively, not significance. No training/selection or primary-threshold changes.',
                'source_sha256': digest(archive/Path(__file__).name), 'plan_sha256': digest(root/'plan.json')}
    atomic_json(root/'alias_diagnostic_protocol.json', protocol)
    (root/'alias_diagnostic_protocol.sha256').write_text(digest(root/'alias_diagnostic_protocol.json'), encoding='utf-8')
    counts = {name: sum(r['category'] == name for r in pairs) for name in ('both_alias', 'resource_alias_operation_separates', 'both_different')}
    print(counts)


def analyze(root):
    root = Path(root).resolve()
    protocol = read(root/'alias_diagnostic_protocol.json')
    if digest(root/'alias_diagnostic_protocol.json') != (root/'alias_diagnostic_protocol.sha256').read_text().strip():
        raise RuntimeError('Alias input groups changed')
    if digest(__file__) != protocol['source_sha256']:
        raise RuntimeError('Alias analyzer changed after registration')
    with (root/'paired_state_noise.csv').open(encoding='utf-8-sig') as f:
        outcomes = {(int(r['seed']), int(r['data_seed']), int(r['horizon'])): r for r in csv.DictReader(f)}
    rows = []
    for row in protocol['pairs']:
        value = outcomes[row['seed'], row['data_seed'], row['horizon']]
        delta = float(value['mean_actual_delta'])-row['block_delta']
        sem = float(value['paired_mean_SE'])
        rows.append({**{k: v for k, v in row.items() if k != 'source_feature_hashes'},
                     'mean_tail_delta': delta, 'paired_MC_SE': sem,
                     'tail_gap_descriptive': abs(delta) > max(1e-6, 2*sem)})
    with (root/'input_alias_conditional_gaps.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = [{'category': name, 'state_pairs': sum(r['category'] == name for r in rows),
                'tail_gaps_descriptive': sum(r['category'] == name and r['tail_gap_descriptive'] for r in rows)}
               for name in ('both_alias', 'resource_alias_operation_separates', 'both_different')]
    atomic_json(root/'input_alias_conditional_gaps.json', {'summary': summary,
        'limits': '8draws only; multiple descriptive comparisons. A gap is not proof of a general feature defect; a null result is not proof of equivalent states.'})
    manifest = read(root/'report_manifest.json')
    manifest['supplementary_alias_audit'] = {name: digest(root/name) for name in (
        'alias_diagnostic_protocol.json', 'alias_diagnostic_protocol.sha256', 'input_alias_conditional_gaps.csv',
        'input_alias_conditional_gaps.json', 'analysis_source/audit_fixed_tail_aliases.py')}
    atomic_json(root/'report_manifest.json', manifest)
    print(summary)


if __name__ == '__main__':
    import sys
    (register if sys.argv[1] == 'register' else analyze)(sys.argv[2])
