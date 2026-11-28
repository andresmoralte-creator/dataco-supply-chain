import pandas as pd, numpy as np
d="data/raw/"
df=pd.read_csv(d+"DataCoSupplyChainDataset.csv",encoding="latin-1")
df["od"]=pd.to_datetime(df["order date (DateOrders)"]); df["sd"]=pd.to_datetime(df["shipping date (DateOrders)"])
drop=["Product Description","Order Zipcode","Product Status","Customer Email","Customer Password","Customer Fname","Customer Lname","Customer Street",
"Benefit per order","Sales per customer","Order Customer Id","Order Item Cardprod Id","Product Category Id","Order Item Product Price","Product Image"]
df=df.drop(columns=drop)
df["Order Region"]=df["Order Region"].str.replace(r"\s+"," ",regex=True)
df.to_parquet("data/processed/clean.parquet")
lg=pd.read_csv(d+"tokenized_access_logs.csv"); lg["dt"]=pd.to_datetime(lg.Date,format="%m/%d/%Y %H:%M"); lg.to_parquet("data/processed/logs.parquet")
print(df.shape, lg.shape)
