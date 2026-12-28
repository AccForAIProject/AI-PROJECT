from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from PIL import Image
names=['Vegetation','Water','Roads','Buildings','Bare soil']
def scores(c):
 t=c.sum(1); p=c.sum(0); d=c.diagonal()
 def div(x,y):return x/np.maximum(y,1)
 a=pd.DataFrame(dict(IoU=div(d,t+p-d),Precision=div(d,p),Recall=div(d,t),F1=div(2*d,t+p),Truth=t,Predicted=p),index=names)
 b=a.loc[(t+p)>0].iloc[:,:4].mean().rename({'IoU':'mIoU'}).to_dict()
 return a,dict(b,PixelAccuracy=d.sum()/c.sum())
def matrix(y,p):
 valid=y!=255
 return np.bincount(5*y[valid].astype(int)+p[valid],minlength=25).reshape(5,5)
def export(c,folder):
 folder.mkdir(exist_ok=True)
 a,b=scores(c)
 print(a,b,c,c.sum())
 a.to_csv(folder/'classes.csv')
 pd.DataFrame([b]).to_csv(folder/'metrics.csv',index=False)
 pd.DataFrame(c,index=names,columns=names).to_csv(folder/'counts.csv')
 r=c/np.maximum(1,c.sum(1,keepdims=True))
 fig,ax=plt.subplots(figsize=(8,5))
 ax.imshow(r,vmin=0,vmax=1,cmap='Blues')
 ax.set(xticks=range(5),yticks=range(5),xticklabels=names,yticklabels=names,xlabel='Predicted class',ylabel='Reference class',title=folder.name.replace('_',' '))
 for i,j in np.ndindex(5,5):
  ax.text(j,i,f'{r[i,j]:.1%}',ha='center',color='white' if r[i,j]>.55 else 'black')
 fig.tight_layout()
 fig.savefig(folder/'matrix.png',dpi=180)
 plt.show()
