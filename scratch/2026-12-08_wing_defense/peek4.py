import pandas as pd
s = pd.read_parquet("data/stints/2024_RS.parquet")
print(s.shape, list(s.columns)); print(s.head(4).T)
import glob
print(sorted(glob.glob("data/event_counts/*2024*"))[:10])
