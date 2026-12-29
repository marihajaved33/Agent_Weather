from src.training import registry
from src.training.data import feature_cols, labelled, load_dataset

df = labelled(load_dataset())
feats = feature_cols(df)
_, val_rmse = registry.load_reference()  # keep the usual validation errors
registry.save_reference(df.tail(24 * 90), feats, val_rmse)
print("saved reference from the last", min(len(df), 24 * 90), "hourly rows")
