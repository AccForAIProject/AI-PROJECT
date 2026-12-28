"""Member 3: five-class U-Net baseline. See README before training."""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

CLASSES = ['Vegetation / Green space', 'Water bodies',
           'Roads / Impervious surfaces', 'Buildings', 'Bare soil']
COLORS = np.array([[34,139,34], [40,120,220], [130,130,130],
                   [220,60,60], [190,145,85]], dtype=np.uint8)
IGNORE = 255


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Padded, reduced-width U-Net: same input/output spatial dimensions."""
    def __init__(self, base=32):
        super().__init__()
        widths = [base * 2**i for i in range(5)]
        self.encoders = nn.ModuleList([DoubleConv(3, widths[0])] +
            [DoubleConv(widths[i-1], widths[i]) for i in range(1, 4)])
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(widths[3], widths[4])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(widths[i+1], widths[i], 2, 2)
                                  for i in range(3, -1, -1)])
        self.decoders = nn.ModuleList([DoubleConv(2*widths[i], widths[i])
                                       for i in range(3, -1, -1)])
        self.head = nn.Conv2d(base, 5, 1)

    def forward(self, x):
        if x.shape[-2] % 16 or x.shape[-1] % 16:
            raise ValueError('Image height and width must be divisible by 16.')
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x)  # logits; do not apply softmax before cross entropy


def load_mapping(path, require_confirmed=True):
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    if require_confirmed and not (cfg.get('confirmed_by_team', False) or cfg.get('reviewed_for_training', False)):
        raise ValueError('Review the raw-ID mapping and document its evidence before training.')
    mapping = {int(k): int(v) for k, v in cfg['raw_to_target'].items()}
    if set(mapping.values()) - set(range(5)) - {IGNORE}:
        raise ValueError('Targets must be 0..4 or 255 (ignored).')
    if not set(range(5)) <= set(mapping.values()):
        raise ValueError('Mapping must define all five target classes.')
    return cfg, mapping


def remap(raw, mapping):
    unexpected = set(np.unique(raw).tolist()) - set(mapping)
    if unexpected:
        raise ValueError(f'Unmapped mask IDs: {sorted(unexpected)}')
    result = np.full(raw.shape, IGNORE, dtype=np.int64)
    for original, target in mapping.items():
        result[raw == original] = target
    return result


class Patches(Dataset):
    def __init__(self, root, split, mapping):
        self.root, self.mapping = Path(root)/split, mapping
        self.files = sorted((self.root/'images').glob('*.png'))
        masks = {p.name for p in (self.root/'masks').glob('*.png')}
        if not self.files or {p.name for p in self.files} != masks:
            raise ValueError(f'{split}: empty data or unmatched image/mask filenames')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        p = self.files[i]
        with Image.open(p) as im:
            if im.mode != 'RGB' or im.size != (256, 256):
                raise ValueError(f'Expected uint8 RGB 256x256: {p}')
            image = np.asarray(im, dtype=np.float32) / 255.0
        with Image.open(self.root/'masks'/p.name) as im:
            mask = np.asarray(im)
        if mask.shape != (256, 256) or not np.issubdtype(mask.dtype, np.integer):
            raise ValueError(f'Expected integer 256x256 mask: {p.name}')
        return (torch.from_numpy(image.transpose(2,0,1).copy()),
                torch.from_numpy(remap(mask, self.mapping)), p.name)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def epoch_loss(model, loader, device, optimizer=None, phase=''):
    model.train(optimizer is not None)
    loss_sum, pixel_count = 0.0, 0
    for batch_index, (images, masks, _) in enumerate(loader, start=1):
        images, masks = images.to(device), masks.to(device)
        valid = int((masks != IGNORE).sum().item())
        if valid == 0:
            continue
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(images)
            total = nn.functional.cross_entropy(logits, masks,
                                                ignore_index=IGNORE, reduction='sum')
            loss = total / valid
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        loss_sum += float(total.detach().item())
        pixel_count += valid
        if phase and (batch_index % 25 == 0 or batch_index == len(loader)):
            print(f'  {phase}: batch {batch_index}/{len(loader)}, '
                  f'loss={loss_sum/pixel_count:.5f}', flush=True)
    if pixel_count == 0:
        raise ValueError('No labelled pixels in this split.')
    return loss_sum / pixel_count


def train(args):
    torch.set_num_threads(getattr(args, 'threads', 4))
    cfg, mapping = load_mapping(args.mapping)
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        raise ValueError('epochs, batch size and learning rate must be positive')
    seed_everything(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'best_model.pt').exists() or (out/'history.csv').exists():
        raise ValueError('Use a new output directory for each experiment.')
    trainset, valset = [Patches(args.data, s, mapping) for s in ['train','validation']]
    # Respect the existing split; the test set is never used for model selection.
    train_sources = {p.name.rsplit('_x',1)[0] for p in trainset.files}
    val_sources = {p.name.rsplit('_x',1)[0] for p in valset.files}
    if train_sources & val_sources:
        raise ValueError('Source image overlap between training and validation')
    gen = torch.Generator().manual_seed(args.seed)
    tl = DataLoader(trainset, batch_size=args.batch_size, shuffle=True,
                    num_workers=0, generator=gen)
    vl = DataLoader(valset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = UNet(args.base).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    run = vars(args).copy()
    run.update(device=str(device), torch_version=str(torch.__version__),
               cpu_threads=torch.get_num_threads(),
               train_pairs=len(trainset), validation_pairs=len(valset),
               parameters=sum(p.numel() for p in model.parameters()),
               normalization='uint8 RGB / 255', mapping=cfg,
               augmentation='none', pretrained=False)
    (out/'run_config.json').write_text(json.dumps(run, indent=2))
    best = float('inf')
    with (out/'history.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch','train_loss','validation_loss','seconds'])
        for epoch in range(1, args.epochs+1):
            start = time.perf_counter()
            tr = epoch_loss(model, tl, device, optimizer, f'epoch {epoch} train')
            va = epoch_loss(model, vl, device, phase=f'epoch {epoch} validation')
            duration = time.perf_counter() - start
            writer.writerow([epoch,tr,va,duration]); f.flush()
            print(f'Epoch {epoch}/{args.epochs}: train={tr:.5f}, val={va:.5f}', flush=True)
            if va < best:
                best = va
                torch.save({'model_state':model.state_dict(), 'base':args.base,
                            'classes':CLASSES, 'colors':COLORS.tolist(),
                            'mapping_config':cfg, 'epoch':epoch, 'val_loss':va,
                            'normalization':'uint8 RGB / 255'}, out/'best_model.pt')
    print(f'Best validation loss: {best:.5f}. Saved to {out}')


def predict(args):
    torch.set_num_threads(getattr(args, 'threads', 4))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = UNet(checkpoint['base']).to(device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    out = Path(args.out)
    for name in ['class_ids','color_maps','previews']:
        (out/name).mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.images).glob('*.png'))
    if not files:
        raise ValueError('No PNG images found')
    palette = np.asarray(checkpoint['colors'], dtype=np.uint8)
    for i, p in enumerate(files):
        with Image.open(p) as im:
            if im.mode != 'RGB' or im.size != (256,256):
                raise ValueError(f'Expected RGB 256x256: {p}')
            rgb = np.asarray(im).copy()
        x = torch.from_numpy(rgb.astype(np.float32).transpose(2,0,1)/255).unsqueeze(0)
        with torch.inference_mode():
            pred = model(x.to(device)).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        colored = palette[pred]
        Image.fromarray(pred).save(out/'class_ids'/p.name)
        Image.fromarray(colored).save(out/'color_maps'/p.name)
        if i < 8:
            canvas = Image.new('RGB',(768,280),'white')
            overlay = ((rgb.astype(np.float32)+colored)/2).astype(np.uint8)
            for col, arr in enumerate([rgb,colored,overlay]):
                canvas.paste(Image.fromarray(arr),(col*256,24))
            draw = ImageDraw.Draw(canvas)
            for col,label in enumerate(['Input','Prediction','Overlay']):
                draw.text((col*256+8,5),label,fill='black')
            canvas.save(out/'previews'/p.name)
    legend = {'classes':checkpoint['classes'], 'colors':checkpoint['colors'],
              'id_range':[0,4], 'checkpoint':str(args.checkpoint),
              'mapping_config':checkpoint['mapping_config'],
              'note':'These are predictions. Unknown/background is not an output class.'}
    (out/'legend.json').write_text(json.dumps(legend,indent=2))
    print(f'Exported {len(files)} predictions to {out}')


def smoke():
    """Synthetic functional check only; not a model performance experiment."""
    torch.set_num_threads(2)
    seed_everything(42)
    model = UNet(base=4)
    x = torch.rand(1,3,256,256)
    y = torch.randint(0,5,(1,256,256))
    y[:,:8,:8] = IGNORE
    optimizer = torch.optim.Adam(model.parameters(),lr=0.001)
    z = model(x)
    assert z.shape == (1,5,256,256)
    loss = nn.functional.cross_entropy(z,y,ignore_index=IGNORE)
    loss.backward(); optimizer.step()
    assert torch.isfinite(loss)
    assert set(z.argmax(1).unique().tolist()) <= set(range(5))
    raw = np.array([[1,2,3,4,5,6,7]],dtype=np.uint8)
    expected = np.array([[255,3,2,1,4,0,0]])
    assert np.array_equal(remap(raw,{1:255,2:3,3:2,4:1,5:4,6:0,7:0}),expected)
    print('PASS: output shape, masked loss, backward pass, optimizer step, remapping.')
    print('Synthetic smoke test only. No trained land-cover model produced.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('smoke')
    t = sub.add_parser('train')
    t.add_argument('--data', required=True)
    t.add_argument('--mapping', default='mapping.json')
    t.add_argument('--out', default='runs/baseline_01')
    t.add_argument('--epochs', type=int, default=3)
    t.add_argument('--batch-size', type=int, default=8)
    t.add_argument('--lr', type=float, default=0.001)
    t.add_argument('--base', type=int, default=8)
    t.add_argument('--seed', type=int, default=42)
    t.add_argument('--threads', type=int, default=4)
    q = sub.add_parser('predict')
    q.add_argument('--checkpoint', required=True)
    q.add_argument('--images', required=True)
    q.add_argument('--out', default='predictions')
    q.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    if args.command == 'smoke': smoke()
    elif args.command == 'train': train(args)
    else: predict(args)


if __name__ == '__main__':
    main()
