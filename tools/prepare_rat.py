"""Build a verified VPViz bundle with native rat counts and regenerated labels.

The expression denominator includes every deposited rat gene. The separately
audited mouse-ID query was used only for assigning the Allen taxonomy.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil

import anndata as ad
import numpy as np
import pandas as pd

from map_rat import EXPECTED_SAMPLES, matrix_hash, only_file, symbol_map
from prepare_mouse import (LEVELS, broad_celltype, embedding, encode_counts,
                           file_hash, order_hash, unique_gene_names,
                           validate_mapping, write_json)

STUDY = 'Ottenheimer 2025'
DATASET = 'ottenheimer_rat'
ANNOTATIONS = 'Independently regenerated Allen MapMyCells assignments after exact symbol matching to a mouse reference; not author annotations'
QC_SCOPE = 'Count/mitochondrial QC candidates; author ribosomal, SOLO and neuronal selection not reproduced'
AUTHOR_EXAMPLE_TOTALS = {
    'V2:TTTGGTTAGATTACCC-1': 11612,
    'V2:TTTGGTTAGTGGTCAG-1': 11564,
    'V2:TTTGTTGCAATGTTGC-1': 11547,
    'V2:TTTGTTGCACACCTGG-1': 12514,
    'V2:TTTGTTGTCATTGTTC-1': 11313,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--mapping', type=Path, required=True)
    parser.add_argument('--mapping-run', required=True)
    parser.add_argument('--output', type=Path, default=Path('bundle/data/ottenheimer_rat'))
    args = parser.parse_args()
    assert not args.output.exists(), 'Refusing to replace an existing bundle'
    source_path = only_file(args.source, 'rat-cell-called-raw.h5ad')
    mouse_path = only_file(args.source, 'mouse-cell-called-raw.h5ad')
    provenance_map = json.loads((args.mapping / 'provenance.json').read_text())
    mapping_run_summary = json.loads((args.mapping / 'full-summary.json').read_text())
    marker_coverage = json.loads((args.mapping / 'marker-coverage.json').read_text())
    assert provenance_map['source_run'] == 48922537048
    assert str(provenance_map['mapping_run']) == str(args.mapping_run)
    assert provenance_map['gene_mapping']['verified_orthology'] is False
    assert provenance_map['gene_mapping']['native_rat_genes_modified'] is False
    assert marker_coverage['marker_union_fraction'] >= .8
    assert all(v['fraction'] >= .8 and v['matched_markers'] >= 100
               for v in marker_coverage['nodes'].values())
    assert mapping_run_summary['native_rat_counts_roundtrip_verified'] is True
    assert file_hash(source_path) == provenance_map['native_rat_source_sha256']
    assert file_hash(mouse_path) == provenance_map['mouse_symbol_dictionary_source_sha256']
    source = ad.read_h5ad(source_path)
    assert source.shape == (25746, 25627)
    assert source.obs_names.is_unique and source.var_names.is_unique
    assert source.obs['species'].eq('rat').all() and source.obs['study'].eq(STUDY).all()
    assert source.obs['region'].eq('VP').all() and source.obs['pool_id'].eq('rat-VP-pooled').all()
    candidate = source.obs['candidate_count_mt_qc'].to_numpy(dtype=bool)
    calculated = ((source.obs['library_umis'] >= 1000) & (source.obs['library_umis'] <= 40000)
                  & (source.obs['mitochondrial_pct'] < 10)).to_numpy()
    assert np.array_equal(candidate, calculated) and int(candidate.sum()) == 25182
    a = source[candidate].copy()
    del source
    assert a.obs['sample'].value_counts().to_dict() == EXPECTED_SAMPLES
    x = a.X.tocsr()
    assert np.issubdtype(x.dtype, np.integer) and np.all(x.data > 0)
    assert x.has_sorted_indices and x.has_canonical_format
    totals = np.asarray(x.sum(axis=1, dtype=np.int64)).ravel()
    assert np.array_equal(totals, a.obs['library_umis'])
    assert matrix_hash(x) == provenance_map['native_candidate_matrix_sha256']
    annotated_path = args.mapping / 'rat-annotated-native-counts.h5ad'
    assert file_hash(annotated_path) == mapping_run_summary['annotated_native_h5ad_sha256']
    annotated = ad.read_h5ad(annotated_path)
    assert annotated.obs_names.equals(a.obs_names) and annotated.var_names.equals(a.var_names)
    assert (annotated.X != x).nnz == 0
    assert np.array_equal(annotated.var['gene_symbol'], a.var['gene_symbol'])
    assignments, mapping_summary = validate_mapping(args.mapping / 'full.csv', args.mapping / 'full.json', a.obs_names)
    for level in LEVELS:
        assert np.array_equal(assignments[level + '_name'], annotated.obs[level + '_name'])
        assert np.array_equal(assignments[level + '_bootstrapping_probability'],
                              annotated.obs[level + '_bootstrapping_probability'])
    del annotated
    # Rebuild the deterministic symbol lookup and independently audit its count denominator.
    gene_map = pd.read_csv(args.mapping / 'query-gene-map.csv', keep_default_na=False)
    assert gene_map['rat_gene_id'].tolist() == a.var_names.tolist()
    mouse = ad.read_h5ad(mouse_path, backed='r')
    expected_map, included, _ = symbol_map(a.var_names, a.var['gene_symbol'], mouse.var_names,
                                          mouse.var['gene_symbol'], set(mouse.var_names))
    mouse.file.close()
    pd.testing.assert_frame_equal(gene_map, expected_map, check_dtype=False)
    assert int(included.sum()) == provenance_map['gene_mapping']['matched_query_genes'] == 15392
    query_totals = np.asarray(x[:, included].sum(axis=1, dtype=np.int64)).ravel()
    candidate_metadata = pd.read_csv(args.mapping / 'candidate-metadata.csv.gz', index_col=0)
    assert candidate_metadata.index.is_unique and set(candidate_metadata.index) == set(a.obs_names)
    candidate_metadata = candidate_metadata.loc[a.obs_names]
    assert np.array_equal(query_totals, candidate_metadata['query_library_umis'])
    assert np.array_equal(totals, candidate_metadata['library_umis'])
    assert np.allclose(query_totals / totals, candidate_metadata['query_umi_fraction'], rtol=0, atol=1e-12)
    names, gene_qc = unique_gene_names(a.var['gene_symbol'], a.var_names)
    print('Native rat matrix, symbol mapping, barcode alignment and taxonomy validated:', a.shape, flush=True)
    coords, embedding_provenance = embedding(x, totals, a.var_names)
    print('Recomputed native rat UMAP completed:', coords.shape, flush=True)
    args.output.mkdir(parents=True)
    count_qc = encode_counts(x, args.output, totals)
    records, broad_counts = [], Counter()
    for i, cell_id in enumerate(a.obs_names):
        meta, labels = a.obs.iloc[i], assignments.loc[cell_id]
        celltype = broad_celltype(labels['class_name'], labels['subclass_name'])
        broad_counts[celltype] += 1
        record = {'id': str(cell_id), 'barcode': str(meta['barcode']), 'dataset_id': DATASET,
                  'study': STUDY, 'species': 'rat', 'region': 'VP',
                  'cluster': labels['subclass_name'], 'celltype': celltype,
                  'neuronal_celltype': labels['subclass_name'],
                  'x': round(float(coords[i, 0]), 5), 'y': round(float(coords[i, 1]), 5),
                  'sex': str(meta['sex']), 'sample': str(meta['sample']) + ' (shared four-rat pool)',
                  'library': str(meta['sample']), 'pool_id': str(meta['pool_id']),
                  'geo_sample': str(meta['geo_sample']), 'diet': str(meta['diet']), 'diet_weeks': None,
                  'library_umis': int(totals[i]), 'query_library_umis': int(query_totals[i]),
                  'mitochondrial_pct': float(meta['mitochondrial_pct']),
                  'qc_status': 'count_mt_candidate', 'annotation_status': 'regenerated_mapmycells',
                  'gene_mapping_status': 'exact_symbol_mouse_reference_not_verified_orthology',
                  'is_neuronal': celltype == 'Neurons'}
        for level in LEVELS:
            record[level + '_name'] = str(labels[level + '_name'])
            record[level + '_label'] = str(labels[level + '_label'])
            record[level + '_bootstrapping_probability'] = float(labels[level + '_bootstrapping_probability'])
        records.append(record)
    example_audit = json.loads((args.mapping / 'author-example-comparison.json').read_text())
    for example in example_audit['examples']:
        cell_id = example['cell_id']
        assert cell_id in a.obs_names and a.obs.loc[cell_id, 'sample'] == 'V2'
        example['source_full_feature_total'] = int(a.obs.loc[cell_id, 'library_umis'])
        example['author_displayed_total'] = AUTHOR_EXAMPLE_TOTALS[cell_id]
        example['count_difference'] = example['source_full_feature_total'] - example['author_displayed_total']
    example_audit['count_scope_caveat'] = 'Deposited native features are retained in all expression denominators; displayed author totals may use a filtered feature set. No count totals were changed.'
    example_audit['barcodes_and_samples_match'] = len(example_audit['examples'])
    provenance = {'source': 'GSE262729', 'study': STUDY, 'dataset_id': DATASET,
                  'doi': '10.1126/sciadv.adp3059', 'source_run': 48922537048,
                  'mapping_run': int(args.mapping_run), 'pipeline_commit': os.getenv('GITHUB_SHA', 'local'),
                  'source_h5ad_sha256': file_hash(source_path),
                  'mapping_csv_sha256': file_hash(args.mapping / 'full.csv'),
                  'mapping_json_sha256': file_hash(args.mapping / 'full.json'),
                  'annotated_native_h5ad_sha256': file_hash(annotated_path),
                  'annotation_status': ANNOTATIONS, 'qc_scope': QC_SCOPE,
                  'count_mt_qc': {'minimum_umi': 1000, 'maximum_umi': 40000,
                                  'mitochondrial_pct_strictly_below': 10},
                  'original_cell_called_nuclei': 25746, 'retained_candidates': a.n_obs,
                  'sample_units': 'One shared four-rat VP tissue pool (2M, 2F), split across technical libraries V1 and V2; individual animal and sex unknown per nucleus',
                  'comparisons': 'Descriptive only; libraries and nuclei are not independent animals; no cross-study normalization',
                  'display_groups': 'Allen subclass (regenerated); all four native taxonomy levels retained per nucleus',
                  'gene_mapping': provenance_map['gene_mapping'],
                  'expression_denominator': 'Every native deposited rat gene, including unmapped and ambiguous symbols',
                  'mapper_denominator': 'Only the 15392 unambiguously symbol-matched query genes; used only for taxonomy assignment',
                  'gene_disambiguation': 'Duplicate symbols, including case-insensitive duplicates, are suffixed with native rat Ensembl IDs; no feature aggregation',
                  'embedding': embedding_provenance}
    qc = {'nuclei': a.n_obs, 'genes': a.n_vars, 'neuronal_nuclei': broad_counts['Neurons'],
          'annotation_status': ANNOTATIONS, 'qc_scope': QC_SCOPE,
          'broad_celltypes': dict(broad_counts), 'subclass_groups': int(assignments['subclass_name'].nunique()),
          'sample_counts': EXPECTED_SAMPLES, 'pooled_units': 1, 'technical_libraries': 2,
          'barcode_order_sha256': order_hash(a.obs_names), 'gene_id_order_sha256': order_hash(a.var_names),
          'query_genes': int(included.sum()), 'query_total_umi': int(query_totals.sum()),
          'native_and_query_totals_independently_verified': True,
          'marker_union_fraction': marker_coverage['marker_union_fraction'],
          'minimum_marker_node_fraction': marker_coverage['minimum_node_fraction'],
          **gene_qc, **count_qc}
    manifest = {'species': 'rat', 'dataset_id': DATASET, 'study': STUDY, 'source': 'GSE262729',
                'encoding': 'u16-gzip',
                'units': 'log1p(counts per 10000); all native deposited rat genes in denominator; positive means detected raw count',
                'embedding': 'Recomputed per-study UMAP from native rat counts: log1p(CP10K), 2000 variable genes, 30 centered PCs, 30 neighbors, min_dist 0.3, seed 42',
                'annotation_status': ANNOTATIONS, 'qc_scope': QC_SCOPE,
                'gene_mapping': 'Exact symbol matching for taxonomy assignment only; not verified orthology; displayed counts retain every native rat gene',
                'genes': names, 'gene_ids': a.var_names.tolist(),
                'gene_symbols': a.var['gene_symbol'].astype(str).tolist(),
                'totals': totals.tolist(), 'cells': records}
    write_json(args.output / 'index.json', manifest)
    write_json(args.output / 'qc.json', qc)
    write_json(args.output / 'provenance.json', provenance)
    write_json(args.output / 'mapping-validation.json', mapping_summary)
    write_json(args.output / 'author-example-audit.json', example_audit)
    shutil.copy2(only_file(args.source, 'audit.json'), args.output / 'source-audit.json')
    for name in ('provenance.json', 'reference.sha256', 'dependencies.txt',
                 'marker-coverage.json', 'query-gene-map.csv', 'full-summary.json'):
        shutil.copy2(args.mapping / name, args.output / ('mapper-' + name))
    check = json.loads((args.output / 'index.json').read_text())
    assert [r['id'] for r in check['cells']] == a.obs_names.tolist()
    assert check['gene_ids'] == a.var_names.tolist() and check['totals'] == totals.tolist()
    assert len(check['genes']) == len(set(n.upper() for n in check['genes'])) == a.n_vars
    print(json.dumps(qc, indent=2), flush=True)


if __name__ == '__main__':
    main()
