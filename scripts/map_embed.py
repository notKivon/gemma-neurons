"""Embed every usable label -> map/work/emb.npz.   uv run --no-project --python 3.12 --with fastembed python scripts/map_embed.py"""
import csv,numpy as np
from pathlib import Path
from fastembed import TextEmbedding
P=Path(__file__).resolve().parent.parent
R=[r for r in csv.DictReader(open(P/'layer17_labels.csv')) if r['status'] not in('failed','unclear')]
X=np.array(list(TextEmbedding('BAAI/bge-small-en-v1.5').embed([r['label'] for r in R],batch_size=128)),'f4')
np.savez(P/'map/work/emb.npz',f=[int(r['feature']) for r in R],X=X/np.linalg.norm(X,axis=1,keepdims=True)); print(X.shape)
