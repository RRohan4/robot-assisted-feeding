"""point_one.py (experiments/molmo/) looped over many images with the model loaded once.
Usage: point_many.py OUT.json IMAGE... ; prompts are fixed below. Points are in pixels of each image."""
import json, re, sys, time
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
MODEL = 'allenai/Molmo2-4B'
PROMPTS = ['Point to the largest cluster of beans in the bowl.',
           'Point to where a spoon should scoop to pick up the most beans.',
           'Point to the spot in the bowl with the most beans.']
processor = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True, dtype='auto', device_map='auto')
model = AutoModelForImageTextToText.from_pretrained(MODEL, trust_remote_code=True, dtype=torch.bfloat16, device_map='auto')
res = {}
for path in sys.argv[2:]:
    image = Image.open(path).convert('RGB'); w, h = image.size
    out = {}
    for prompt in PROMPTS:
        messages = [{'role': 'user', 'content': [dict(type='text', text=prompt), dict(type='image', image=image)]}]
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors='pt', return_dict=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        t = time.time()
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        text = processor.tokenizer.decode(ids[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        pts = []
        for coords in re.findall(r'coords="([^"]+)"', text):
            nums = [float(n) for n in re.findall(r'[\d.]+', coords)][1:]
            pts += [(nums[i+1]/1000*w, nums[i+2]/1000*h) for i in range(0, len(nums)-2, 3)]
        out[prompt] = dict(points=pts, seconds=round(time.time()-t, 2), raw=text)
    res[path] = out
    print(path, {p[:20]: o['points'][:1] for p, o in out.items()}, flush=True)
json.dump(res, open(sys.argv[1], 'w'), indent=1)
