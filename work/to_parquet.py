"""Step 0: convert the course CSVs to parquet (train.pq, test.pq) in this folder."""
import pandas as pd, sys
D=sys.argv[1] if len(sys.argv)>1 else '../DS Bootcamp Classic ML + LLM 27w1/'
OUT=sys.argv[2] if len(sys.argv)>2 else '.'
for n in ['train','test']:
    pd.read_csv(D+f'{n}.csv.gz',dtype={'search_id':str,'item_id':str}).to_parquet(f'{OUT}/{n}.pq')
