import os
import zipfile
import requests

dataset_url = "http://files.grouplens.org/datasets/movielens/ml-100k.zip"
zip_path = "ml-100k.zip"
extract_dir = "."

if not os.path.exists("ml-100k"):
    print("Downloading MovieLens 100K dataset...")
    r = requests.get(dataset_url)
    with open(zip_path, 'wb') as f:
        f.write(r.content)
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(extract_dir)
    os.remove(zip_path)
    print("Download complete.")
else:
    print("Dataset already exists.")