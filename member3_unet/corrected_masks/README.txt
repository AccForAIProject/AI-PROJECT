Corrected class-ID masks, converted from the supplied raw masks.
IDs: 0 vegetation, 1 water, 2 roads, 3 buildings, 4 bare soil, 255 ignored background.
Only the category mapping changed; boundaries and omissions are inherited.
The U-Net loader expects the ORIGINAL raw-ID dataset and converts on the fly.
Do not replace its original masks with these already converted masks or apply the mapping twice.
{
  "train": 1392,
  "validation": 304,
  "test": 304
}