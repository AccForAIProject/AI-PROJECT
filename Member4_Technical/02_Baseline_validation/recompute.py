from base import *
root=Path('member3_unet')
x=root/'corrected_masks/validation'
z=root/'predictions/validation/class_ids'
assert {p.name for p in x.glob('*.png')}=={p.name for p in z.glob('*.png')}
c=np.zeros((5,5),int)
for f in sorted(x.glob('*.png')):
 y,p=[np.array(Image.open(k)) for k in (f,z/f.name)]
 assert y.shape==p.shape==(256,256) and p.max()<5 and np.isin(y,[0,1,2,3,4,255]).all()
 c+=matrix(y,p)
export(c,Path('Member3_Validation'))
