import pandas as pd

base = 'data/processed/retrieval_evaluation/paired_bm25_dense/'

claims = pd.read_csv(base + 'audit_30_claims.csv')
gold = pd.read_csv(base + 'audit_30_gold_evidence.csv')
results = pd.read_csv(base + 'audit_30_retrieval_comparison.csv')

claims['claim_id'] = claims['claim_id'].astype(str)
gold['claim_id'] = gold['claim_id'].astype(str)
results['claim_id'] = results['claim_id'].astype(str)

ids = claims['claim_id'].tolist()
gold = gold[gold['claim_id'].isin(ids)]
results = results[results['claim_id'].isin(ids)].copy()

results['evidence_text'] = results['evidence_text'].fillna('')
results = results.sort_values(['claim_id', 'method', 'rank'])

summary = gold.groupby('claim_id').agg(
    claim_text=('claim_text', 'first'),
    label=('label', 'first'),
    gold_urls=('normalized_url',
               lambda x: ' || '.join(x.dropna().astype(str).unique())),
    annotation_count=('question', 'count')
).reset_index()

counts = results.groupby(['claim_id', 'method']).size().unstack(fill_value=0)
summary = summary.merge(counts, on='claim_id', how='left')
summary = summary.merge(
    claims[['claim_id', 'paired_category']],
    on='claim_id',
    how='left'
)

readme = pd.DataFrame({
    'Instructions': [
        'Manual retrieval audit of 30 sampled claims.',
        'Claim Summary: claim-level overview.',
        'Gold Annotations: original questions and expected answers.',
        'Retrieval Results: top 10 BM25 and Dense results with evidence text.',
        'Judge evidence relevance and sufficiency, not URL matching alone.'
    ]
})

path = base + 'complete_30_claim_retrieval_audit.xlsx'

with pd.ExcelWriter(path, engine='openpyxl') as writer:
    readme.to_excel(writer, sheet_name='Read Me', index=False)
    summary.to_excel(writer, sheet_name='Claim Summary', index=False)
    gold.sort_values(['claim_id', 'question_idx']).to_excel(
        writer, sheet_name='Gold Annotations', index=False)
    results.to_excel(writer, sheet_name='Retrieval Results', index=False)

print('REPORT CREATED:', path)
print('Claims:', summary['claim_id'].nunique())
print('Gold annotation rows:', len(gold))
print('BM25 results:', (results['method'] == 'BM25').sum())
print('Dense results:', (results['method'] == 'Dense').sum())
print('Total retrieval results:', len(results))
