
import pandas as pd

df = pd.read_csv("outputs/dataset_inventory.csv")

print("\n========== DATASET SUMMARY ==========")
print("\nImages per split and class:")
print(pd.crosstab(df["split"], df["class"]))

print("\n========== UNREADABLE IMAGES ==========")
bad = df[df["status"].str.startswith("unreadable", na=False)]
print(bad[["split", "class", "filename", "status"]].to_string(index=False))
print("Total unreadable:", len(bad))

print("\n========== LOW RESOLUTION IMAGES ==========")
low_res = df[
    (df["width"] < 100) | (df["height"] < 100)
]
print(low_res[["class", "filename", "width", "height"]].to_string(index=False))
print("Total low resolution:", len(low_res))

print("\n========== SMALL FILES ==========")
small = df[df["size_kb"] < 10]
print(small[["class", "filename", "size_kb"]].to_string(index=False))
print("Total files below 10 KB:", len(small))
