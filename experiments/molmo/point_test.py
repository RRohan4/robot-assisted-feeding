"""Ask Molmo2 for breadstick/block keypoints on saved wrist images; report points and latency."""
import json, re, sys, time
from pathlib import Path
import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = sys.argv[1] if len(sys.argv) > 1 else 'allenai/Molmo2-4B'
IMAGES = sorted(Path('imgs').glob('*.png'))
OUT = Path('out') / MODEL.split('/')[-1]
OUT.mkdir(parents=True, exist_ok=True)
PROMPT_SETS = {
    'leftright': {
        'end0': 'Point to the left end of the purple block.',
        'end1': 'Point to the right end of the purple block.',
        'center': 'Point to the center of the top face of the purple block.',
    },
    'ends': {
        'ends': 'Point to the middle of each of the two short ends of the purple block.',
        'center': 'Point to the center of the top face of the purple block.',
    },
}
PROMPT_SET = sys.argv[2] if len(sys.argv) > 2 else 'leftright'
PROMPTS = PROMPT_SETS[PROMPT_SET]
OUT = OUT / PROMPT_SET
OUT.mkdir(parents=True, exist_ok=True)
COLORS = {'end0': 'red', 'end1': 'blue', 'ends': 'red', 'center': 'lime'}


def parse(text, w, h):
    # Molmo2 emits coords="i x y ..." (scaled by 1000); fall back to Molmo1-style x="" y="" percentages.
    points = []
    for coords in re.findall(r'coords="([^"]+)"', text):
        nums = [float(n) for n in re.findall(r'[\d.]+', coords)][1:]  # leading frame id
        points += [(nums[i+1]/1000*w, nums[i+2]/1000*h) for i in range(0, len(nums)-2, 3)]
    for x, y in re.findall(r'x\d*="([\d.]+)"\s+y\d*="([\d.]+)"', text):
        points.append((float(x)/100*w, float(y)/100*h))
    return points


t0 = time.time()
processor = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True, dtype='auto', device_map='auto')
model = AutoModelForImageTextToText.from_pretrained(MODEL, trust_remote_code=True, dtype=torch.bfloat16, device_map='auto')
print(f'load {time.time()-t0:.1f}s  vram {torch.cuda.memory_allocated()/1e9:.1f} GB', flush=True)

results = {}
for path in IMAGES:
    image = Image.open(path).convert('RGB')
    w, h = image.size
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    results[path.name] = {}
    for name, prompt in PROMPTS.items():
        messages = [{'role': 'user', 'content': [dict(type='text', text=prompt), dict(type='image', image=image)]}]
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_tensors='pt', return_dict=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        torch.cuda.synchronize(); t = time.time()
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        torch.cuda.synchronize(); dt = time.time()-t
        text = processor.tokenizer.decode(out[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        points = parse(text, w, h)
        results[path.name][name] = dict(points=points, seconds=dt, raw=text)
        print(f'{path.name:24s} {name:6s} {dt:5.2f}s  {[(round(x), round(y)) for x, y in points]}  {text[:90]!r}', flush=True)
        for x, y in points:
            draw.ellipse([x-9, y-9, x+9, y+9], outline=COLORS[name], width=4)
    canvas.save(OUT / path.name)

(OUT / 'results.json').write_text(json.dumps(results, indent=1))
print(f'peak vram {torch.cuda.max_memory_allocated()/1e9:.1f} GB')
