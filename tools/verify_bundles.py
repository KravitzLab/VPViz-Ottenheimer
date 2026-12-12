"""Independently verify browser-only candidate artifacts before publication."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil

import numpy as np

STUDY = 'Ottenheimer 2025'
EXPECTED = {
    'ottenheimer_mouse': {'species': 'mouse', 'nuclei': 38971, 'genes': 32285,
                          'pools': 4, 'libraries': {'HS', 'CS', 'HL', 'CL'}, 'maximum_umi': 20000},
    'ottenheimer_rat': {'species': 'rat', 'nuclei': 25182, 'genes': 25627,
                        'pools': 1, 'libraries': {'V1', 'V2'}, 'maximum_umi': 40000},
}


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, separators=(',', ':'), allow_nan=False))


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def order_hash(values):
    assert all('\n' not in str(v) for v in values)
    return hashlib.sha256(('\n'.join(map(str, values)) + '\n').encode()).hexdigest()


def verify_checksums(artifact):
    expected = {}
    for line in (artifact / 'checksums.sha256').read_text().splitlines():
        digest, relative = line.split('  ', 1)
        assert re.fullmatch('[0-9a-f]{64}', digest)
        path = Path(relative)
        assert not path.is_absolute() and '..' not in path.parts and relative not in expected
        assert not (artifact / path).is_symlink()
        expected[relative] = digest
    observed = {str(p.relative_to(artifact)) for p in artifact.rglob('*') if p.is_file()
                and p != artifact / 'checksums.sha256'}
    assert observed == set(expected), 'Artifact file inventory differs from checksum manifest'
    assert not any(Path(p).suffix in {'.h5ad', '.h5', '.zip', '.rds'} for p in observed), 'Raw source files are not browser artifacts'
    for relative, digest in expected.items():
        assert file_hash(artifact / relative) == digest, ('Artifact checksum mismatch', relative)
    return {'files_verified': len(expected), 'checksum_manifest_sha256': file_hash(artifact / 'checksums.sha256')}


def verify_dataset(artifact, dataset_id, build_run):
    expected = EXPECTED[dataset_id]
    checksum_report = verify_checksums(artifact)
    root = artifact / 'data' / dataset_id
    release = read_json(artifact / 'data/version.json')
    declared = release['datasets'][dataset_id]
    d = read_json(root / 'index.json')
    qc = read_json(root / 'qc.json')
    provenance = read_json(root / 'provenance.json')
    mapping = read_json(root / 'mapping-validation.json')
    discovery = read_json(root / 'discovery/index.json')
    assert release['schema'] == 1 and set(release['datasets']) == {dataset_id}
    assert declared['verified'] is True
    assert d['dataset_id'] == dataset_id and d['species'] == expected['species']
    assert d['study'] == provenance['study'] == STUDY and d['source'] == 'GSE262729'
    assert provenance['source_run'] == 48922537048
    assert provenance['dataset_id'] == dataset_id and provenance['mapping_run'] == declared['mapping_run']
    assert provenance['pipeline_commit'] == declared['pipeline_commit']
    assert d['encoding'] == 'u16-gzip'
    for field in ('annotation_status', 'qc_scope'):
        assert d[field] == qc[field] == provenance[field] == declared[field]
    assert 'regenerated' in d['annotation_status'].lower() and 'not author' in d['annotation_status'].lower()
    assert 'candidate' in d['qc_scope'].lower() and 'SOLO' in d['qc_scope']
    assert 'Recomputed' in d['embedding'] and provenance['embedding']['umap']['random_state'] == 42
    assert provenance['count_mt_qc'] == {'minimum_umi': 1000, 'maximum_umi': expected['maximum_umi'],
                                        'mitochondrial_pct_strictly_below': 10}
    assert mapping['csv_json_source_barcode_match'] is True
    assert mapping['hierarchy_consistency_verified'] is True
    assert mapping['backfilled_levels'] == ['supertype']
    assert mapping['assignment_config']['bootstrap_iteration'] == 100
    assert mapping['assignment_config']['chunk_size'] == 1000
    assert mapping['assignment_config']['rng_seed'] == 11235813
    genes, cells = d['genes'], d['cells']
    n, g = expected['nuclei'], expected['genes']
    assert len(cells) == len(d['totals']) == qc['nuclei'] == declared['nuclei'] == mapping['barcodes'] == n
    assert len(genes) == len(d['gene_ids']) == len(d['gene_symbols']) == qc['genes'] == declared['genes'] == g
    assert len(set(genes)) == len(set(v.upper() for v in genes)) == len(set(d['gene_ids'])) == g
    ids = [c['id'] for c in cells]
    assert len(set(ids)) == n and order_hash(ids) == qc['barcode_order_sha256'] == mapping['barcode_order_sha256']
    assert order_hash(d['gene_ids']) == qc['gene_id_order_sha256']
    totals = np.asarray(d['totals'], dtype=np.float64)
    assert np.all(np.isfinite(totals) & (totals == np.floor(totals)) & (totals >= 1000)
                  & (totals <= expected['maximum_umi']))
    assert qc['genes_roundtrip_verified'] == g and qc['every_cell_total_verified'] is True
    assert int(totals.sum()) == qc['total_umi'] == declared['total_umi']
    assert len({c['pool_id'] for c in cells}) == expected['pools']
    assert {c['library'] for c in cells} == expected['libraries']
    for i, cell in enumerate(cells):
        assert cell['id'] == cell['library'] + ':' + cell['barcode']
        assert cell['dataset_id'] == dataset_id and cell['species'] == expected['species']
        assert cell['study'] == STUDY and cell['region'] == 'VP'
        assert cell['annotation_status'] == 'regenerated_mapmycells' and cell['qc_status'] == 'count_mt_candidate'
        assert cell['cluster'] == cell['subclass_name']
        assert cell['library_umis'] == totals[i]
        assert 0 <= cell['mitochondrial_pct'] < 10
        assert all(np.isfinite(cell[axis]) for axis in ('x', 'y'))
        assert cell['is_neuronal'] == (1 <= int(cell['class_name'].split(' ', 1)[0]) <= 29)
        for level in ('class', 'subclass', 'supertype', 'cluster'):
            assert isinstance(cell[level + '_name'], str) and cell[level + '_name']
            probability = cell[level + '_bootstrapping_probability']
            assert np.isfinite(probability) and 0 <= probability <= 1
    assert sum(c['is_neuronal'] for c in cells) == qc['neuronal_nuclei']
    assert Counter(c['celltype'] for c in cells) == qc['broad_celltypes']
    assert Counter(c['library'] for c in cells) == qc['sample_counts']
    if dataset_id == 'ottenheimer_rat':
        assert provenance['gene_mapping']['verified_orthology'] is False
        assert qc['native_and_query_totals_independently_verified'] is True and qc['query_genes'] == 15392
        assert all(0 < c['query_library_umis'] <= c['library_umis'] for c in cells)
        assert sum(c['query_library_umis'] for c in cells) == qc['query_total_umi'] < qc['total_umi']
        assert all(c['pool_id'] == 'rat-VP-pooled' and c['diet_weeks'] is None for c in cells)
        assert all(c['gene_mapping_status'] == 'exact_symbol_mouse_reference_not_verified_orthology' for c in cells)
    return verify_vectors(root, dataset_id, build_run, d, qc, provenance, discovery, totals, checksum_report)


def verify_vectors(root, dataset_id, build_run, d, qc, provenance, discovery, totals, checksum_report):
    expected = EXPECTED[dataset_id]
    genes, cells = d['genes'], d['cells']
    n, g = len(cells), len(genes)
    labels, group = np.unique([c['cluster'] for c in cells], return_inverse=True)
    sizes = np.bincount(group, minlength=len(labels))
    assert len(labels) == qc['subclass_groups']
    assert discovery['version'] == 1 and discovery['species'] == expected['species'] and discovery['genes'] == genes
    assert [c['label'] for c in discovery['clusters']] == labels.tolist()
    assert [c['n'] for c in discovery['clusters']] == sizes.tolist()
    assert {p.name for p in (root / 'genes').iterdir()} == {f'{j}.bin.gz' for j in range(g)}
    detected = np.zeros((len(labels), g), dtype=np.uint32)
    sums = np.zeros((len(labels), g), dtype=np.float64)
    observed = np.zeros(n, dtype=np.int64)
    nonzero = 0
    for j in range(g):
        raw = gzip.decompress((root / 'genes' / f'{j}.bin.gz').read_bytes())
        assert len(raw) % 4 == 0, ('Invalid sparse length', j)
        idx, count = np.split(np.frombuffer(raw, dtype='<u2'), 2)
        assert np.all(idx < n) and np.all(idx[1:] > idx[:-1]) and np.all(count > 0)
        assert np.all(count <= totals[idx])
        observed[idx] += count
        nonzero += len(idx)
        detected[:, j] = np.bincount(group[idx], minlength=len(labels))
        sums[:, j] = np.bincount(group[idx], weights=np.log1p(10000.0 * count / totals[idx]), minlength=len(labels))
    assert np.array_equal(observed, totals) and nonzero == qc['nonzero_entries']
    for i, cluster in enumerate(discovery['clusters']):
        relative = Path(cluster['file'])
        assert len(relative.parts) == 1 and str(relative) == f'{i}.json.gz'
        summary = json.loads(gzip.decompress((root / 'discovery' / relative).read_bytes()))
        assert np.array_equal(summary['detected'], detected[i])
        np.testing.assert_allclose(summary['sum_log1p_cp10k'], sums[i], rtol=1e-12, atol=1e-9)
    entry = {'dataset_id': dataset_id, 'species': expected['species'], 'study': STUDY, 'region': 'VP',
             'verified': True, 'source': 'GSE262729', 'nuclei': n, 'genes': g,
             'neuronal_candidates': qc['neuronal_nuclei'], 'subclass_groups': len(labels),
             'total_umi': qc['total_umi'], 'annotation_status': d['annotation_status'], 'qc_scope': d['qc_scope'],
             'sample_pools': expected['pools'], 'technical_libraries': len(expected['libraries']),
             'sample_units': provenance['sample_units'], 'mapping_run': provenance['mapping_run'],
             'build_run': int(build_run), 'build_commit': provenance['pipeline_commit'],
             'expression_denominator': 'All native deposited features; no gene aggregation',
             'bootstrap_interpretation': 'Branch-conditional voting fractions, not calibrated posterior probabilities',
             'embedding': d['embedding'], **checksum_report}
    if dataset_id == 'ottenheimer_rat':
        entry['gene_mapping'] = 'Exact symbol match to mouse reference for taxonomy only; not verified orthology'
        entry['mapper_query_genes'] = qc['query_genes']
    print(json.dumps({'validated': dataset_id, 'nuclei': n, 'genes': g, 'nonzero_entries': nonzero,
                      'total_umi': qc['total_umi'], 'subclass_groups': len(labels)}, indent=2), flush=True)
    return root, entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mouse', type=Path, required=True)
    parser.add_argument('--rat', type=Path, required=True)
    parser.add_argument('--mouse-build', required=True)
    parser.add_argument('--rat-build', required=True)
    parser.add_argument('--site', type=Path, default=Path('site'))
    args = parser.parse_args()
    assert not args.site.exists(), 'Refusing to replace existing publication directory'
    verified = {}
    for artifact, dataset_id, build_run in ((args.mouse, 'ottenheimer_mouse', args.mouse_build),
                                           (args.rat, 'ottenheimer_rat', args.rat_build)):
        source, entry = verify_dataset(artifact, dataset_id, build_run)
        shutil.copytree(source, args.site / 'data' / dataset_id)
        verified[dataset_id] = entry
    marker = {'schema': 1, 'study': STUDY, 'source': 'GSE262729',
              'annotation_status': 'Independently regenerated Allen MapMyCells annotations; not author annotations',
              'qc_scope': 'Count/mitochondrial candidates; author ribosomal, SOLO and neuron-selection filters not reproduced',
              'pipeline_commit': os.environ.get('GITHUB_SHA', 'local'),
              'generated_utc': datetime.now(timezone.utc).isoformat(),
              'nuclei': sum(v['nuclei'] for v in verified.values()), 'datasets': verified}
    write_json(args.site / 'data/version.json', marker)
    rows = ''.join(f'<tr><td>{html.escape(v["species"])}</td><td>{v["nuclei"]:,}</td><td>{v["genes"]:,}</td><td>{v["subclass_groups"]}</td></tr>' for v in verified.values())
    page = ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Ottenheimer rodent VP data for VPViz</title><style>body{font:17px/1.5 system-ui;max-width:850px;margin:3rem auto;padding:0 1rem}table{border-collapse:collapse}td,th{padding:.5rem 1rem;border:1px solid #bbb}</style>'
            '<h1>Ottenheimer rodent VP data</h1><p>Candidate nuclei from <a href="https://doi.org/10.1126/sciadv.adp3059">Ottenheimer et al., 2025</a> and <a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE262729">GEO GSE262729</a>, prepared for <a href="https://kravitzlab.github.io/VPViz/">VPViz</a>.</p>'
            '<table><thead><tr><th>Species</th><th>Candidate nuclei</th><th>Native genes</th><th>Allen subclasses</th></tr></thead><tbody>'+rows+'</tbody></table>'
            '<p>These are independently regenerated Allen MapMyCells labels for count/mitochondrial-filtered candidates, including neuronal and nonneuronal nuclei. They are not the authors’ final QC dataset or original annotations. The authors’ ribosomal, SOLO doublet, and neuronal selection filters have not been reproduced.</p>'
            '<p>Every deposited native feature and count for retained nuclei is preserved. Expression uses log1p(counts per 10,000) with all native features in each library denominator. Each study and species has a separately recomputed UMAP. Four native taxonomy levels and branch-conditional bootstrap vote fractions are retained.</p>'
            '<p>Mouse samples are four six-mouse pools. Rat V1 and V2 are technical libraries from one shared four-rat pool. Individual animal and sex cannot be assigned to a nucleus. Comparisons are descriptive; nuclei and technical replicates are not independent animals.</p>'
            '<p>Rat taxonomy mapping uses exact symbol matching to a mouse reference. This is not verified orthology. Rat expression and embedding retain all native rat genes.</p>'
            '<p><a href="data/version.json">Verified release manifest</a> · <a href="https://github.com/KravitzLab/VPViz-Ottenheimer">Reproducible processing and provenance</a></p></html>')
    (args.site / 'index.html').write_text(page)
    checksums = [file_hash(p)+'  '+str(p.relative_to(args.site)) for p in sorted(args.site.rglob('*')) if p.is_file()]
    (args.site / 'checksums.sha256').write_text('\n'.join(checksums)+'\n')
    size = sum(p.stat().st_size for p in args.site.rglob('*') if p.is_file())
    assert size < 1000000000, f'Combined data site exceeds 1 GB: {size}'
    assert not any(p.suffix in {'.h5ad', '.h5', '.zip', '.rds'} for p in args.site.rglob('*') if p.is_file())
    print(json.dumps({'site_bytes': size, 'datasets': list(verified), 'nuclei': marker['nuclei']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
