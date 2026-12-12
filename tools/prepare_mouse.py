"""Build a lossless VPViz bundle of regenerated Ottenheimer mouse candidates.

This preserves all count/mitochondrial QC candidates, including nonneuronal
cells, and does not claim to reproduce author ribosomal QC or SOLO filtering.
Native Allen taxonomy assignments and bootstrap voting fractions are retained.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import scipy.sparse as sp

LEVELS = ('class', 'subclass', 'supertype', 'cluster')
STUDY = 'Ottenheimer 2025'
DATASET = 'ottenheimer_mouse'
QC_SCOPE = 'Count/mitochondrial QC candidates; author ribosomal and SOLO filters not reproduced'
ANNOTATIONS = 'Independently regenerated Allen MapMyCells assignments; not author annotations'


def write_json(path, value):
    Path(path).write_text(json.dumps(value, separators=(',', ':'), allow_nan=False))


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def order_hash(ids):
    assert all('\n' not in str(x) for x in ids)
    return hashlib.sha256(('\n'.join(map(str, ids)) + '\n').encode()).hexdigest()


def unique_gene_names(symbols, ids):
    symbols = [str(s).strip() for s in symbols]
    ids = list(map(str, ids))
    assert len(set(ids)) == len(ids)
    counts = Counter(s.upper() for s in symbols if s)
    names = [s if s and counts[s.upper()] == 1 else (f'{s} [{g}]' if s else g)
             for s, g in zip(symbols, ids)]
    assert len(set(n.upper() for n in names)) == len(names), 'Ambiguous gene display identifiers'
    return names, {'duplicate_symbol_groups_case_insensitive': sum(n > 1 for n in counts.values()),
                   'features_with_disambiguated_symbols': sum(bool(s) and counts[s.upper()] > 1 for s in symbols),
                   'features_without_symbols': sum(not s for s in symbols)}


def broad_celltype(class_name, subclass_name):
    """Display categories derived from the fixed CCN20230722 taxonomy labels."""
    class_number = int(class_name.split(' ', 1)[0])
    subclass_number = int(subclass_name.split(' ', 1)[0])
    if 1 <= class_number <= 29:
        assert not subclass_name.endswith(' NN')
        return 'Neurons'
    assert 30 <= class_number <= 34 and subclass_name.endswith(' NN')
    if 316 <= subclass_number <= 320:
        return 'Astrocytes'
    if 321 <= subclass_number <= 325:
        return 'Ependymal / choroid plexus cells'
    if subclass_number == 326:
        return 'Oligodendrocyte precursor cells'
    if subclass_number == 327:
        return 'Oligodendrocytes'
    if subclass_number == 328:
        return 'Olfactory ensheathing cells'
    if 329 <= subclass_number <= 332:
        return 'Other vascular cells'
    if subclass_number == 333:
        return 'Endothelial cells'
    if 334 <= subclass_number <= 338:
        return 'Microglia / immune'
    raise ValueError(f'Unexpected nonneuronal subclass: {subclass_name}')


def validate_mapping(csv_path, json_path, cell_ids):
    frame = pd.read_csv(csv_path, comment='#', index_col=0)
    assert frame.index.is_unique and len(frame) == len(cell_ids)
    assert set(frame.index) == set(cell_ids), 'CSV barcodes differ from source candidates'
    frame = frame.loc[cell_ids].copy()
    blob = json.loads(Path(json_path).read_text())
    config = blob['config']
    assert blob['metadata']['version'] == '1.5.5'
    assert config['drop_level'] == 'CCN20230722_SUPT' and config['flatten'] is False
    assignment_config = config['type_assignment']
    assert assignment_config['normalization'] == 'raw'
    assert assignment_config['bootstrap_iteration'] == 100
    assert assignment_config['chunk_size'] == 1000 and assignment_config['rng_seed'] == 11235813
    tree = blob['taxonomy_tree']
    hierarchy = tree['hierarchy']
    assert [tree['hierarchy_mapper'][x] for x in hierarchy] == list(LEVELS)
    result_ids = [r['cell_id'] for r in blob['results']]
    assert len(set(result_ids)) == len(result_ids) == len(cell_ids)
    assert set(result_ids) == set(cell_ids), 'JSON barcodes differ from source candidates'
    results = {r['cell_id']: r for r in blob['results']}
    exact_probabilities = {level: [] for level in LEVELS}
    for cell_id in cell_ids:
        row = results[cell_id]
        for i, (level, readable) in enumerate(zip(hierarchy, LEVELS)):
            assignment = row[level]['assignment']
            assert assignment in tree[level], (cell_id, level, assignment)
            if i + 1 < len(hierarchy):
                assert row[hierarchy[i + 1]]['assignment'] in tree[level][assignment]
            assert frame.at[cell_id, readable + '_label'] == assignment
            assert frame.at[cell_id, readable + '_name'] == tree['name_mapper'][level][assignment]['name']
            probability = float(row[level]['bootstrapping_probability'])
            assert np.isfinite(probability) and 0 <= probability <= 1
            assert abs(probability - frame.at[cell_id, readable + '_bootstrapping_probability']) <= 0.000051
            assert bool(row[level]['directly_assigned']) == (readable != 'supertype')
            exact_probabilities[readable].append(probability)
    # Use exact JSON values; CSV has rounded them to four decimal places.
    for level in LEVELS:
        frame[level + '_bootstrapping_probability'] = exact_probabilities[level]
    summary = {'barcodes': len(cell_ids), 'csv_json_source_barcode_match': True,
               'hierarchy_consistency_verified': True,
               'directly_assigned_levels': ['class', 'subclass', 'cluster'],
               'backfilled_levels': ['supertype'],
               'barcode_order_sha256': order_hash(cell_ids),
               'assignment_config': assignment_config,
               'probability_interpretation': 'Bootstrap voting fraction; not calibrated posterior probability',
               'levels': {}}
    for level in LEVELS:
        values = np.asarray(exact_probabilities[level])
        summary['levels'][level] = {
            'groups': int(frame[level + '_name'].nunique()),
            'counts': {str(k): int(v) for k, v in frame[level + '_name'].value_counts().items()},
            'bootstrap_probability_quantiles': dict(zip(['min', 'p25', 'median', 'p75', 'max'],
                                                       np.quantile(values, [0, .25, .5, .75, 1]).tolist())),
            'bootstrap_probability_below_0_5': int((values < .5).sum())}
    return frame, summary


def embedding(x, totals, gene_ids):
    from sklearn.decomposition import PCA
    from umap import UMAP
    norm = x.astype(np.float64).tocsr(copy=True)
    norm = norm.multiply((10000.0 / totals)[:, None]).tocsr()
    norm.data = np.log1p(norm.data)
    means = np.asarray(norm.mean(axis=0)).ravel()
    variance = np.maximum(0, np.asarray(norm.power(2).mean(axis=0)).ravel() - means ** 2)
    features = np.argsort(-variance, kind='stable')[:2000]
    pcs = PCA(n_components=30, svd_solver='arpack', random_state=42).fit_transform(norm[:, features])
    del norm
    coords = UMAP(n_neighbors=30, min_dist=.3, n_components=2, metric='euclidean',
                  random_state=42, n_jobs=1, low_memory=True).fit_transform(pcs)
    assert coords.shape == (x.shape[0], 2) and np.isfinite(coords).all()
    return coords, {'status': 'Independently recomputed; not published coordinates or a joint embedding',
                    'normalization': 'log1p(counts per 10000), all deposited genes in denominator',
                    'feature_selection': 'Top 2000 genes by population variance after normalization',
                    'features': [str(gene_ids[i]) for i in features],
                    'pca': '30 centered PCs, ARPACK, no variance scaling',
                    'umap': {'n_neighbors': 30, 'min_dist': .3, 'metric': 'euclidean', 'random_state': 42}}


def encode_counts(x, out, totals):
    assert x.shape[0] <= 65536 and x.data.max(initial=0) <= 65535
    genes_dir = out / 'genes'
    genes_dir.mkdir(parents=True)
    matrix = x.tocsc()
    observed = np.zeros(x.shape[0], dtype=np.int64)
    n_entries = 0
    for j in range(matrix.shape[1]):
        first, last = matrix.indptr[j:j + 2]
        idx, counts = matrix.indices[first:last], matrix.data[first:last]
        assert np.all(idx[1:] > idx[:-1]) and np.all(counts > 0)
        raw = np.concatenate([idx, counts]).astype('<u2').tobytes()
        path = genes_dir / f'{j}.bin.gz'
        path.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
        decoded = gzip.decompress(path.read_bytes())
        assert len(decoded) == 4 * len(idx)
        actual_idx, actual_counts = np.split(np.frombuffer(decoded, dtype='<u2'), 2)
        assert np.array_equal(actual_idx, idx) and np.array_equal(actual_counts, counts), j
        observed[actual_idx] += actual_counts
        n_entries += len(actual_idx)
        if j % 2500 == 0:
            print('Round-trip verified genes:', j, flush=True)
    assert n_entries == x.nnz
    assert np.array_equal(observed, totals), 'Decoded library totals disagree with source'
    return {'genes_roundtrip_verified': x.shape[1], 'nonzero_entries': n_entries,
            'total_umi': int(observed.sum()), 'every_cell_total_verified': True}


def audit_author_examples(path, a, assignments):
    examples = json.loads(Path(path).read_text())
    rows = []
    for original in examples['mouse']:
        cell_id = original['cell_id']
        assert cell_id in a.obs_names, ('Published example absent from source candidates', cell_id)
        meta, labels = a.obs.loc[cell_id], assignments.loc[cell_id]
        assert str(meta['sample']) == original['Sample']
        source_total = int(meta['library_umis'])
        author_total = int(float(original['total_counts']))
        rows.append({'cell_id': cell_id, 'source_full_feature_total': source_total,
                     'author_displayed_total': author_total, 'count_difference': source_total - author_total,
                     'source_counts_match': source_total == author_total,
                     'levels': {level: {'author': original[level],
                                        'regenerated': str(labels[level + '_name']),
                                        'equal': original[level] == labels[level + '_name']}
                                for level in LEVELS}})
    return {'scope': 'Only 10 displayed author notebook rows; not a representative validation set or full author annotations',
            'provenance': examples['provenance'], 'barcodes_and_samples_match': len(rows),
            'counts_match': sum(r['source_counts_match'] for r in rows),
            'count_scope_caveat': 'Full deposited features are retained here; author displayed totals can use a gene-filtered feature set. Differences are reported without changing the source normalization denominator.',
            'label_matches': {level: sum(r['levels'][level]['equal'] for r in rows) for level in LEVELS},
            'rows': rows}


def main():
    import anndata as ad
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--mapping', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('bundle/data/ottenheimer_mouse'))
    parser.add_argument('--mapping-run', required=True)
    parser.add_argument('--author-examples', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), 'Refusing to replace an existing bundle'
    source_paths = list(args.source.rglob('mouse-cell-called-raw.h5ad'))
    assert len(source_paths) == 1
    source_path = source_paths[0]
    source = ad.read_h5ad(source_path)
    assert source.shape == (43575, 32285)
    assert source.obs_names.is_unique and source.var_names.is_unique
    assert set(source.obs['sample']) == {'HS', 'CS', 'HL', 'CL'}
    assert source.obs['study'].eq(STUDY).all() and source.obs['species'].eq('mouse').all()
    assert source.obs['region'].eq('VP').all() and source.obs['pool_id'].nunique() == 4
    candidate = source.obs['candidate_count_mt_qc'].to_numpy(dtype=bool)
    calculated = ((source.obs['library_umis'] >= 1000) & (source.obs['library_umis'] <= 20000)
                  & (source.obs['mitochondrial_pct'] < 10)).to_numpy()
    assert np.array_equal(candidate, calculated) and int(candidate.sum()) == 38971
    a = source[candidate].copy()
    del source
    x = a.X.tocsr()
    assert np.issubdtype(x.dtype, np.integer) and np.all(x.data > 0)
    assert x.has_sorted_indices and x.has_canonical_format
    totals = np.asarray(x.sum(axis=1, dtype=np.int64)).ravel()
    assert np.array_equal(totals, a.obs['library_umis'])
    assignments, mapping_summary = validate_mapping(args.mapping / 'full.csv', args.mapping / 'full.json', a.obs_names)
    author_audit = audit_author_examples(args.author_examples, a, assignments)
    names, gene_qc = unique_gene_names(a.var['gene_symbol'], a.var_names)
    print('Mapping validation passed:', len(assignments), 'barcodes; all four levels consistent', flush=True)
    print('Gene identifier audit:', gene_qc, flush=True)
    coords, embedding_provenance = embedding(x, totals, a.var_names)
    print('Recomputed UMAP completed:', coords.shape, flush=True)
    args.output.mkdir(parents=True)
    count_qc = encode_counts(x, args.output, totals)
    records = []
    broad_counts = Counter()
    for i, cell_id in enumerate(a.obs_names):
        meta, labels = a.obs.iloc[i], assignments.loc[cell_id]
        celltype = broad_celltype(labels['class_name'], labels['subclass_name'])
        broad_counts[celltype] += 1
        record = {'id': str(cell_id), 'barcode': str(meta['barcode']), 'dataset_id': DATASET, 'study': STUDY,
                  'species': 'mouse', 'region': 'VP', 'cluster': labels['subclass_name'],
                  'celltype': celltype, 'neuronal_celltype': labels['subclass_name'],
                  'x': round(float(coords[i, 0]), 5), 'y': round(float(coords[i, 1]), 5),
                  'sex': str(meta['sex']), 'sample': str(meta['sample']) + ' (six-mouse pool)',
                  'library': str(meta['sample']), 'pool_id': str(meta['pool_id']),
                  'geo_sample': str(meta['geo_sample']), 'diet': str(meta['diet']),
                  'diet_weeks': int(meta['diet_weeks']), 'library_umis': int(totals[i]),
                  'mitochondrial_pct': float(meta['mitochondrial_pct']),
                  'qc_status': 'count_mt_candidate', 'annotation_status': 'regenerated_mapmycells',
                  'is_neuronal': celltype == 'Neurons'}
        for level in LEVELS:
            record[level + '_name'] = str(labels[level + '_name'])
            record[level + '_label'] = str(labels[level + '_label'])
            record[level + '_bootstrapping_probability'] = float(labels[level + '_bootstrapping_probability'])
        records.append(record)
    provenance = {'source': 'GSE262729', 'study': STUDY, 'dataset_id': DATASET,
                  'doi': '10.1126/sciadv.adp3059', 'source_run': 48922537048,
                  'mapping_run': int(args.mapping_run), 'pipeline_commit': os.getenv('GITHUB_SHA', 'local'),
                  'source_h5ad_sha256': file_hash(source_path), 'mapping_csv_sha256': file_hash(args.mapping / 'full.csv'),
                  'mapping_json_sha256': file_hash(args.mapping / 'full.json'),
                  'annotation_status': ANNOTATIONS, 'qc_scope': QC_SCOPE,
                  'count_mt_qc': {'minimum_umi': 1000, 'maximum_umi': 20000, 'mitochondrial_pct_strictly_below': 10},
                  'original_cell_called_nuclei': 43575, 'retained_candidates': a.n_obs,
                  'sample_units': 'Four independent six-mouse pools; individual animal and sex unknown per nucleus',
                  'comparisons': 'Descriptive only; nuclei are not independent animals; no cross-study normalization',
                  'display_groups': 'Allen subclass (regenerated); all four native taxonomy levels retained per nucleus',
                  'gene_disambiguation': 'Every duplicate symbol, including case-insensitive duplicates, is suffixed with its Ensembl ID; no feature aggregation',
                  'broad_categories': 'Display categories derived from fixed CCN20230722 class/subclass labels; native labels preserved',
                  'embedding': embedding_provenance}
    qc = {'nuclei': a.n_obs, 'genes': a.n_vars, 'neuronal_nuclei': broad_counts['Neurons'],
          'annotation_status': ANNOTATIONS, 'qc_scope': QC_SCOPE,
          'broad_celltypes': dict(broad_counts), 'subclass_groups': int(assignments['subclass_name'].nunique()),
          'sample_counts': {str(k): int(v) for k, v in a.obs['sample'].value_counts().items()},
          'barcode_order_sha256': order_hash(a.obs_names), 'gene_id_order_sha256': order_hash(a.var_names),
          **gene_qc, **count_qc}
    manifest = {'species': 'mouse', 'dataset_id': DATASET, 'study': STUDY,
                'source': 'GSE262729', 'encoding': 'u16-gzip',
                'units': 'log1p(counts per 10000); all deposited genes in denominator; positive means detected raw count',
                'embedding': 'Recomputed per-study UMAP: log1p(CP10K), 2000 variable genes, 30 centered PCs, 30 neighbors, min_dist 0.3, seed 42',
                'annotation_status': ANNOTATIONS, 'qc_scope': QC_SCOPE,
                'genes': names, 'gene_ids': a.var_names.tolist(), 'gene_symbols': a.var['gene_symbol'].astype(str).tolist(),
                'totals': totals.tolist(), 'cells': records}
    write_json(args.output / 'index.json', manifest)
    write_json(args.output / 'qc.json', qc)
    write_json(args.output / 'provenance.json', provenance)
    write_json(args.output / 'mapping-validation.json', mapping_summary)
    write_json(args.output / 'author-example-audit.json', author_audit)
    # Preserve source audit and mapper reference hashes alongside the conversion.
    audit_paths = list(args.source.rglob('audit.json'))
    assert len(audit_paths) == 1
    shutil.copy2(audit_paths[0], args.output / 'source-audit.json')
    for name in ('provenance.json', 'reference.sha256', 'dependencies.txt'):
        shutil.copy2(args.mapping / name, args.output / ('mapper-' + name))
    check = json.loads((args.output / 'index.json').read_text())
    assert [r['id'] for r in check['cells']] == a.obs_names.tolist()
    assert check['gene_ids'] == a.var_names.tolist() and check['totals'] == totals.tolist()
    assert len(check['genes']) == len(set(check['genes'])) == a.n_vars
    print(json.dumps(qc, indent=2), flush=True)


if __name__ == '__main__':
    main()
