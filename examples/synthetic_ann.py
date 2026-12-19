"""Small synthetic software demo; not clinical or research evidence."""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from emg_foundation.ann_workflow import train_ann
rng=np.random.default_rng(12)
X=rng.normal(size=(80,6)); y=np.array([0]*40+[1]*40); X[40:,0]+=1.0
result=train_ann(X,y,seed=12,epochs=2,batch_size=16,verbose=0)
print("synthetic split sizes",result["split_sizes"])
print("synthetic confusion matrix",result["confusion_matrix"].tolist())
