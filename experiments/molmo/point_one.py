"""Usage: point_one.py IMAGE PROMPT... ; prints Molmo2-4B points in pixels as JSON."""
import json, re, sys, time
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
MODEL = 'allenai/Molmo2-4B'
processor = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True, dtype='auto', device_map='auto')
model = AutoModelForImageTextToText.from_pretrained(MODEL, trust_remote_code=True, dtype=torch.bfloat16, device_map='auto')
image = Image.open(sys.argv[1]).convert('RGB'); w, h = image.size
out = {}
for prompt in sys.argv[2:]:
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
print('RESULT ' + json.dumps(out))
