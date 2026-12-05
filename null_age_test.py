import pandas as pd
df = pd.read_csv('dataset_zohreh.csv')
print(df.columns.tolist())   # اسم دقیق ستون‌ها رو ببین
print(df.isna().sum())       # تعداد مقدار گمشده در هر ستون
print(df[df.isna().any(axis=1)])  # ردیف‌هایی که چیزی کم دارن