"""Usage: segment_one.py IMAGE X Y OUT.npz ; SAM 2 masks for one point prompt (pixels).

Saves all three of SAM's candidate masks (whole object / part / sub-part) with their predicted IoU, best
first, as OUT.npz (masks: bool K x H x W, scores: K); prints a RESULT line with the scores.
"""
import json, sys, time
import numpy as np
import torch
from PIL import Image
from transformers import Sam2Model, Sam2Processor
MODEL = 'facebook/sam2.1-hiera-large'
processor = Sam2Processor.from_pretrained(MODEL)
model = Sam2Model.from_pretrained(MODEL).to('cuda')
image = Image.open(sys.argv[1]).convert('RGB')
x, y = float(sys.argv[2]), float(sys.argv[3])
t = time.time()
inputs = processor(images=image, input_points=[[[[x, y]]]], input_labels=[[[1]]], return_tensors='pt').to('cuda')
with torch.inference_mode():
    outputs = model(**inputs, multimask_output=True)
masks = processor.post_process_masks(outputs.pred_masks.cpu(), inputs['original_sizes'])[0][0].numpy() > 0
scores = outputs.iou_scores[0, 0].float().cpu().numpy()
order = np.argsort(-scores)
np.savez_compressed(sys.argv[4], masks=masks[order], scores=scores[order])
print('RESULT ' + json.dumps(dict(scores=scores[order].round(3).tolist(), areas=masks[order].sum((1, 2)).tolist(),
                                  seconds=round(time.time()-t, 2))))
