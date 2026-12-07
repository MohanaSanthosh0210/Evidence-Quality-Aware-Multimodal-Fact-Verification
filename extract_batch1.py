import pandas as pd

base = 'data/processed/retrieval_evaluation/paired_bm25_dense/'

claims = pd.read_csv(base + 'audit_30_claims.csv')
gold = pd.read_csv(base + 'audit_30_gold_evidence.csv')
results = pd.read_csv(base + 'audit_30_retrieval_comparison.csv')

claims['claim_id'] = claims['claim_id'].astype(str)
gold['claim_id'] = gold['claim_id'].astype(str)
results['claim_id'] = results['claim_id'].astype(str)

batch = claims.head(10)
ids = batch['claim_id'].tolist()

gold = gold[gold['claim_id'].isin(ids)]
results = results[results['claim_id'].isin(ids)]

for _, claim in batch.iterrows():
    cid = str(claim['claim_id'])

    print('\n' + '=' * 90)
    print('CLAIM ID:', cid)
    print('CLAIM:', claim.get('claim_text', ''))
    print('GOLD LABEL:', claim.get('label', ''))
    print('PAIRED CATEGORY:', claim.get('paired_category', ''))
    print('\n--- GOLD ANNOTATIONS ---')

    g = gold[gold['claim_id'] == cid]
    for _, row in g.iterrows():
        print('Gold URL:', row.get('normalized_url', ''))
        print('Question:', row.get('question', ''))
        print('Expected answer:', row.get('answer_text', ''))
        print()

    for method in ['BM25', 'Dense']:
        print(f'\n--- {method}: TOP 3 RESULTS ---')
        r = results[
            (results['claim_id'] == cid) &
            (results['method'] == method)
        ].sort_values('rank').head(3)

        for _, row in r.iterrows():
            print('Rank:', row.get('rank', ''))
            print('Score:', row.get('score', ''))
            print('URL:', row.get('url', ''))
            snippet = str(row.get('evidence_text', ''))
            print('Evidence:', snippet[:700])
            print('-' * 60)

print('\nBATCH 1 COMPLETE: First 10 claims')
