"""Regenerate rat annotations while preserving the deposited rat count matrix.

The mapper query uses unambiguous, exact, case-sensitive gene-symbol matches
to mouse Ensembl IDs from the staged mouse features. This is not a verified
orthology map or the authors' original BioMart snapshot/annotation output.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil

import anndata as ad
import h5py
import numpy as np
import pandas as pd

LEVELS = ('class', 'subclass', 'supertype', 'cluster')
STATUS = 'Independently regenerated Allen MapMyCells annotations; not author annotations'
QC_SCOPE = 'Count and mitochondrial candidates only; author ribosomal, SOLO and neuronal selection not reproduced'
SOURCE_RUN = 48922537048
SOURCE_ARTIFACT = 16594715939
EXPECTED_SAMPLES = {'V1': 11973, 'V2': 13209}
REFERENCE_BASE = 'https://allen-brain-cell-atlas.s3-us-west-2.amazonaws.com/mapmycells/WMB-10X/20240831'
AUTHOR_EXAMPLES = {
    'V2:TTTGGTTAGATTACCC-1': ['063 STR D1 Sema5a Gaba', '1000 STR D1 Sema5a Gaba_4'],
    'V2:TTTGGTTAGTGGTCAG-1': ['057 NDB-SI-MA-STRv Lhx8 Gaba', '0908 NDB-SI-MA-STRv Lhx8 Gaba_8'],
    'V2:TTTGTTGCAATGTTGC-1': ['086 MPO-ADP Lhx8 Gaba', '1466 MPO-ADP Lhx8 Gaba_3'],
    'V2:TTTGTTGCACACCTGG-1': ['086 MPO-ADP Lhx8 Gaba', '1462 MPO-ADP Lhx8 Gaba_2'],
    'V2:TTTGTTGTCATTGTTC-1': ['086 MPO-ADP Lhx8 Gaba', '1482 MPO-ADP Lhx8 Gaba_5'],
}


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False))


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def order_hash(values):
    values = list(map(str, values))
    assert all('\n' not in v for v in values)
    return hashlib.sha256(('\n'.join(values) + '\n').encode()).hexdigest()


def matrix_hash(x):
    """Digest dimensions and canonical sparse coordinates/counts independently of dtype."""
    x = x.tocsr(copy=False)
    assert x.has_canonical_format and x.has_sorted_indices
    digest = hashlib.sha256()
    for values in (np.asarray(x.shape), x.indptr, x.indices, x.data):
        digest.update(np.asarray(values, dtype='<i8').tobytes())
    return digest.hexdigest()


def only_file(root, name):
    matches = list(Path(root).rglob(name))
    assert len(matches) == 1, (name, matches)
    return matches[0]


def quantiles(values):
    return dict(zip(('min', 'p25', 'median', 'p75', 'max'),
                    np.quantile(values, [0, .25, .5, .75, 1]).tolist()))


def symbol_map(rat_ids, rat_symbols, mouse_ids, mouse_symbols, reference_genes):
    """Exclude ambiguous symbols, without aggregation or arbitrary duplicate choice."""
    rat_ids, mouse_ids = list(map(str, rat_ids)), list(map(str, mouse_ids))
    assert len(set(rat_ids)) == len(rat_ids), 'Duplicate native rat gene IDs'
    assert len(set(mouse_ids)) == len(mouse_ids), 'Duplicate native mouse gene IDs'
    rat_symbols = [str(s) if pd.notna(s) else '' for s in rat_symbols]
    mouse_symbols = [str(s) if pd.notna(s) else '' for s in mouse_symbols]
    rc, mc = Counter(rat_symbols), Counter(mouse_symbols)
    mouse = {s: g for s, g in zip(mouse_symbols, mouse_ids)
             if s and s == s.strip() and mc[s] == 1}
    rows = []
    for gene_id, symbol in zip(rat_ids, rat_symbols):
        mapped_id = ''
        if not symbol or symbol != symbol.strip():
            reason = 'invalid_symbol'
        elif rc[symbol] != 1:
            reason = 'ambiguous_rat_symbol'
        elif mc[symbol] > 1:
            reason = 'ambiguous_mouse_symbol'
        elif symbol not in mouse:
            reason = 'no_exact_mouse_symbol'
        elif mouse[symbol] not in reference_genes:
            reason = 'mouse_id_absent_from_reference'
        else:
            reason = 'matched_unambiguous_exact_symbol'
            mapped_id = mouse[symbol]
        rows.append({'rat_gene_id': gene_id, 'gene_symbol': symbol,
                     'mouse_query_gene_id': mapped_id, 'status': reason})
    frame = pd.DataFrame(rows)
    mask = frame['status'].eq('matched_unambiguous_exact_symbol').to_numpy()
    assert frame.loc[mask, 'mouse_query_gene_id'].is_unique
    summary = {'method': 'Unambiguous exact case-sensitive symbol match to staged mouse feature IDs',
               'verified_orthology': False, 'author_biomart_snapshot_reproduced': False,
               'no_count_aggregation': True, 'native_rat_genes_modified': False,
               'rat_genes': len(rat_ids), 'mouse_genes': len(mouse_ids),
               'matched_query_genes': int(mask.sum()),
               'rat_duplicate_symbol_groups': sum(n > 1 for n in rc.values()),
               'mouse_duplicate_symbol_groups': sum(n > 1 for n in mc.values()),
               'excluded_feature_counts': {str(k): int(v) for k, v in frame.loc[~mask, 'status'].value_counts().items()},
               'rat_gene_id_order_sha256': order_hash(rat_ids),
               'mouse_gene_id_order_sha256': order_hash(mouse_ids)}
    return frame, mask, summary


def marker_coverage(marker_path, query_genes, reference_genes):
    markers = json.loads(Path(marker_path).read_text())
    assert markers['metadata']['drop_level'] == 'CCN20230722_SUPT'
    nodes, union = {}, set()
    for key, values in markers.items():
        if key == 'metadata':
            continue
        assert isinstance(values, list) and values and len(set(values)) == len(values)
        chosen = set(values)
        assert chosen.issubset(reference_genes), key
        union.update(chosen)
        matched = len(chosen.intersection(query_genes))
        nodes[key] = {'reference_markers': len(chosen), 'matched_markers': matched,
                      'fraction': matched / len(chosen)}
    assert 'None' in nodes
    fraction = len(union.intersection(query_genes)) / len(union)
    audit = {'reference_marker_union': len(union),
             'matched_marker_union': len(union.intersection(query_genes)),
             'marker_union_fraction': fraction, 'decision_nodes': len(nodes),
             'minimum_node_fraction': min(n['fraction'] for n in nodes.values()),
             'minimum_markers_per_node': min(n['matched_markers'] for n in nodes.values()),
             'thresholds': {'minimum_query_genes': 10000, 'minimum_global_fraction': .8,
                            'minimum_each_node_fraction': .8, 'minimum_each_node_markers': 100},
             'interpretation': 'Operational completeness gates, not a biological accuracy estimate',
             'nodes': nodes}
    assert len(query_genes) >= 10000, audit
    assert fraction >= .8, 'Insufficient global reference marker coverage'
    assert all(n['fraction'] >= .8 and n['matched_markers'] >= 100 for n in nodes.values()), 'Insufficient decision-node markers'
    return audit


def prepare(args):
    results, query_dir = Path(args.output), Path(args.query_dir)
    results.mkdir(parents=True, exist_ok=True)
    query_dir.mkdir(parents=True, exist_ok=True)
    rat_path = only_file(args.source, 'rat-cell-called-raw.h5ad')
    mouse_path = only_file(args.source, 'mouse-cell-called-raw.h5ad')
    source_hash = file_hash(rat_path)
    rat = ad.read_h5ad(rat_path)
    mouse = ad.read_h5ad(mouse_path, backed='r')
    assert rat.shape == (25746, 25627) and mouse.shape == (43575, 32285)
    assert rat.obs_names.is_unique and rat.var_names.is_unique and mouse.var_names.is_unique
    assert rat.obs['species'].eq('rat').all() and rat.obs['study'].eq('Ottenheimer 2025').all()
    assert rat.obs['region'].eq('VP').all() and rat.obs['diet'].eq('Standard chow').all()
    assert rat.obs['pool_id'].eq('rat-VP-pooled').all()
    assert rat.obs['sex'].eq('mixed pooled; individual sex unknown').all()
    assert set(rat.obs['sample']) == {'V1', 'V2'}
    assert set(rat.obs['geo_sample']) == {'GSM8174624', 'GSM8174625'}
    assert np.issubdtype(rat.X.dtype, np.integer) and np.all(rat.X.data > 0)
    assert rat.X.has_canonical_format and rat.X.has_sorted_indices
    totals = np.asarray(rat.X.sum(axis=1, dtype=np.int64)).ravel()
    assert np.array_equal(totals, rat.obs['library_umis'])
    mt = rat.var['gene_symbol'].str.lower().str.startswith('mt-').to_numpy()
    mt_pct = 100 * np.asarray(rat.X[:, mt].sum(axis=1, dtype=np.int64)).ravel() / np.maximum(totals, 1)
    assert np.allclose(mt_pct, rat.obs['mitochondrial_pct'], rtol=0, atol=1e-10)
    candidate = (totals >= 1000) & (totals <= 40000) & (mt_pct < 10)
    assert np.array_equal(candidate, rat.obs['candidate_count_mt_qc'])
    assert int(candidate.sum()) == 25182
    native = rat[candidate].copy()
    del rat
    assert native.obs['sample'].value_counts().to_dict() == EXPECTED_SAMPLES
    native_hash = matrix_hash(native.X)
    native_path = query_dir / 'rat-native-candidates.h5ad'
    native.write_h5ad(native_path, compression='gzip')
    with h5py.File(Path(args.reference) / 'precomputed_stats_ABC_revision_230821.h5') as handle:
        reference_genes = set(json.loads(handle['col_names'][()].decode()))
    mapping, include, gene_audit = symbol_map(native.var_names, native.var['gene_symbol'],
                                             mouse.var_names, mouse.var['gene_symbol'], reference_genes)
    mouse.file.close()
    mapping.to_csv(results / 'query-gene-map.csv', index=False)
    query_genes = mapping.loc[include, 'mouse_query_gene_id'].tolist()
    coverage = marker_coverage(Path(args.reference) / 'mouse_markers_230821.json', set(query_genes), reference_genes)
    save_json(results / 'marker-coverage.json', coverage)
    query = ad.AnnData(X=native.X[:, include].copy(), obs=native.obs.copy(),
                      var=pd.DataFrame({'rat_gene_id': native.var_names[include].tolist(),
                                        'gene_symbol': native.var['gene_symbol'].to_numpy()[include]},
                                       index=pd.Index(query_genes, name='mouse_query_gene_id')))
    assert query.obs_names.equals(native.obs_names) and query.var_names.is_unique
    assert (query.X != native.X[:, include]).nnz == 0
    query_totals = np.asarray(query.X.sum(axis=1, dtype=np.int64)).ravel()
    assert (query_totals > 0).all()
    native_totals = native.obs['library_umis'].to_numpy()
    gene_audit['retained_query_umi_fraction_quantiles'] = quantiles(query_totals / native_totals)
    query.obs['native_library_umis'] = native_totals
    query.obs['query_library_umis'] = query_totals
    query.uns['gene_mapping_status'] = 'Exact gene-symbol match; not verified orthology'
    query.write_h5ad(query_dir / 'full.h5ad', compression='gzip')
    rng = np.random.default_rng(2025)
    ix = np.concatenate([rng.choice(np.flatnonzero(query.obs['sample'].to_numpy() == sample),
                                    256, replace=False) for sample in ('V1', 'V2')])
    query[np.sort(ix)].write_h5ad(query_dir / 'pilot.h5ad', compression='gzip')
    check = ad.read_h5ad(native_path)
    assert matrix_hash(check.X) == native_hash and check.var_names.equals(native.var_names)
    assert check.obs_names.equals(native.obs_names)
    assert file_hash(rat_path) == source_hash, 'Native source changed'
    provenance = {'status': STATUS, 'qc_scope': QC_SCOPE, 'source': 'GSE262729',
                  'doi': '10.1126/sciadv.adp3059', 'source_run': SOURCE_RUN,
                  'source_artifact_id': SOURCE_ARTIFACT,
                  'pipeline_commit': os.getenv('GITHUB_SHA', 'local'),
                  'mapping_run': os.getenv('GITHUB_RUN_ID', 'local'),
                  'reference': 'CCN20230722 / WMB-10X 20240831',
                  'reference_url': REFERENCE_BASE, 'mapper': 'v1.5.5',
                  'method': 'Hierarchical raw counts; 100 bootstraps; supertype backfilled from cluster',
                  'chunk_size': 1000, 'rng_seed': 11235813, 'n_processors': 4,
                  'python': '3.11', 'original_cell_called_nuclei': 25746,
                  'n_candidates': native.n_obs, 'native_rat_genes': native.n_vars,
                  'native_rat_source_sha256': source_hash,
                  'mouse_symbol_dictionary_source_sha256': file_hash(mouse_path),
                  'native_candidate_matrix_sha256': native_hash,
                  'barcode_order_sha256': order_hash(native.obs_names),
                  'sample_counts': EXPECTED_SAMPLES,
                  'sample_units': 'V1 and V2 are technical libraries from one shared four-rat pool (2M, 2F)',
                  'individual_animal_or_sex_assignments': False,
                  'count_mt_qc': {'minimum_umi': 1000, 'maximum_umi': 40000,
                                  'mitochondrial_pct_strictly_below': 10},
                  'gene_mapping': gene_audit,
                  'native_counts_preserved': True,
                  'probability_interpretation': 'Bootstrap voting fractions; not calibrated posterior probabilities',
                  'species_limit': 'Mouse reference assignment after gene-symbol matching; cross-species validity not established by this run'}
    save_json(results / 'provenance.json', provenance)
    shutil.copy2(only_file(args.source, 'audit.json'), results / 'source-audit.json')
    native.obs.assign(query_library_umis=query_totals,
                      query_umi_fraction=query_totals / native_totals).to_csv(results / 'candidate-metadata.csv.gz')
    print(json.dumps({'n_candidates': native.n_obs, 'native_genes': native.n_vars,
                      'gene_mapping': gene_audit, 'marker_union_fraction': coverage['marker_union_fraction'],
                      'minimum_node_fraction': coverage['minimum_node_fraction'],
                      'minimum_markers_per_node': coverage['minimum_markers_per_node']}, indent=2), flush=True)


def validate(args):
    results, query_dir, subset = Path(args.output), Path(args.query_dir), args.subset
    query = ad.read_h5ad(query_dir / (subset + '.h5ad'), backed='r')
    ids = query.obs_names.tolist()
    frame = pd.read_csv(results / (subset + '.csv'), comment='#', index_col=0)
    blob = json.loads((results / (subset + '.json')).read_text())
    assert frame.index.is_unique and len(frame) == len(ids) and set(frame.index) == set(ids)
    frame = frame.loc[ids].copy()
    config = blob['config']
    assert blob['metadata']['version'] == '1.5.5'
    assert config['drop_level'] == 'CCN20230722_SUPT' and config['flatten'] is False
    assignment_config = config['type_assignment']
    for key, value in {'normalization': 'raw', 'bootstrap_iteration': 100,
                       'chunk_size': 1000, 'rng_seed': 11235813, 'n_processors': 4}.items():
        assert assignment_config[key] == value, (key, assignment_config[key])
    tree, rows = blob['taxonomy_tree'], blob['results']
    hierarchy = tree['hierarchy']
    assert [tree['hierarchy_mapper'][level] for level in hierarchy] == list(LEVELS)
    assert len(rows) == len(ids) and len({r['cell_id'] for r in rows}) == len(ids)
    assert {r['cell_id'] for r in rows} == set(ids)
    rows = {r['cell_id']: r for r in rows}
    for cell_id in ids:
        row = rows[cell_id]
        for i, (level, readable) in enumerate(zip(hierarchy, LEVELS)):
            entry = row[level]
            assignment = entry['assignment']
            assert assignment in tree[level]
            if i + 1 < len(hierarchy):
                assert row[hierarchy[i + 1]]['assignment'] in tree[level][assignment]
            assert frame.at[cell_id, readable + '_label'] == assignment
            assert frame.at[cell_id, readable + '_name'] == tree['name_mapper'][level][assignment]['name']
            probability = float(entry['bootstrapping_probability'])
            assert np.isfinite(probability) and 0 <= probability <= 1
            assert abs(probability - frame.at[cell_id, readable + '_bootstrapping_probability']) <= .000051
            assert bool(entry['directly_assigned']) == (readable != 'supertype')
            frame.at[cell_id, readable + '_bootstrapping_probability'] = probability
    assert frame[[level + '_name' for level in LEVELS]].notna().all().all()
    summary = {'n': len(ids), 'barcodes_csv_json_query_match': True,
               'taxonomy_hierarchy_verified': True, 'status': STATUS,
               'barcode_order_sha256': order_hash(ids), 'assignment_config': assignment_config,
               'directly_assigned_levels': ['class', 'subclass', 'cluster'],
               'backfilled_levels': ['supertype'],
               'probability_interpretation': 'Bootstrap voting fractions; not calibrated posterior probabilities',
               'sample_counts': {str(k): int(v) for k, v in query.obs['sample'].value_counts().items()},
               'levels': {}}
    for level in LEVELS:
        probabilities = frame[level + '_bootstrapping_probability'].to_numpy()
        summary['levels'][level] = {
            'groups': int(frame[level + '_name'].nunique()),
            'counts': {str(k): int(v) for k, v in frame[level + '_name'].value_counts().items()},
            'bootstrap_probability_quantiles': quantiles(probabilities),
            'bootstrap_probability_below_0_5': int((probabilities < .5).sum())}
    frame.to_csv(results / (subset + '-aligned.csv'))
    query.file.close()
    if subset == 'full':
        provenance = json.loads((results / 'provenance.json').read_text())
        native = ad.read_h5ad(query_dir / 'rat-native-candidates.h5ad')
        assert native.obs_names.tolist() == ids and native.shape == (25182, 25627)
        assert matrix_hash(native.X) == provenance['native_candidate_matrix_sha256']
        for column in frame.columns:
            native.obs[column] = frame[column]
        native.obs['annotation_status'] = 'regenerated_mapmycells_exact_symbol_mouse_reference'
        native.uns['annotation_status'] = STATUS
        native.uns['mapping_provenance_json'] = json.dumps(provenance, sort_keys=True)
        out = results / 'rat-annotated-native-counts.h5ad'
        native.write_h5ad(out, compression='gzip')
        check = ad.read_h5ad(out)
        assert matrix_hash(check.X) == provenance['native_candidate_matrix_sha256']
        assert check.obs_names.equals(native.obs_names) and check.var_names.equals(native.var_names)
        assert np.array_equal(check.var['gene_symbol'], native.var['gene_symbol'])
        assert np.array_equal(np.asarray(check.X.sum(axis=1, dtype=np.int64)).ravel(), check.obs['library_umis'])
        assert check.obs['pool_id'].eq('rat-VP-pooled').all()
        summary['native_rat_counts_roundtrip_verified'] = True
        summary['native_rat_genes'] = check.n_vars
        summary['annotated_native_h5ad_sha256'] = file_hash(out)
        comparisons = []
        for cell_id, (subclass, cluster) in AUTHOR_EXAMPLES.items():
            assert cell_id in frame.index
            comparisons.append({'cell_id': cell_id, 'author_subclass': subclass, 'author_cluster': cluster,
                                'regenerated_subclass': frame.at[cell_id, 'subclass_name'],
                                'regenerated_cluster': frame.at[cell_id, 'cluster_name'],
                                'subclass_matches': frame.at[cell_id, 'subclass_name'] == subclass,
                                'cluster_matches': frame.at[cell_id, 'cluster_name'] == cluster})
        save_json(results / 'author-example-comparison.json', {
            'scope': 'Only five VP rows visible in an author notebook; a limited sanity check, not validation of all labels',
            'source': 'https://github.com/djottenheimer/VP-RNA/blob/a565f4a44012db9f6a7dfa8a8794eb49bb6b4633/pre-processing/ppVPNACrat.ipynb',
            'notebook_cell_index': 53, 'examples': comparisons})
    save_json(results / (subset + '-summary.json'), summary)
    print(subset, 'validated barcodes and native hierarchy:', len(ids), flush=True)
    print(frame['subclass_name'].value_counts().head(25).to_string(), flush=True)
    print('Subclass bootstrap voting quantiles:', summary['levels']['subclass']['bootstrap_probability_quantiles'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    for command in ('prepare', 'validate'):
        sub = subparsers.add_parser(command)
        sub.add_argument('--output', default='results')
        sub.add_argument('--query-dir', default='queries')
        if command == 'prepare':
            sub.add_argument('--source', default='source')
            sub.add_argument('--reference', default='reference')
        else:
            sub.add_argument('--subset', required=True, choices=('pilot', 'full'))
    args = parser.parse_args()
    (prepare if args.command == 'prepare' else validate)(args)


if __name__ == '__main__':
    main()
