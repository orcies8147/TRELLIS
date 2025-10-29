import os
# os.environ['ATTN_BACKEND'] = 'xformers'
os.environ['SPCONV_ALGO'] = 'native'

import imageio
from trellis.pipelines import TrellisTextTo3DPipeline
from trellis.utils import render_utils, postprocessing_utils

# ─── (1) 환경 세팅 & 출력 디렉토리 ───
mp4_dir = "mp4out"
glb_dir = "glbout"
os.makedirs(mp4_dir, exist_ok=True)
os.makedirs(glb_dir, exist_ok=True)

# ─── (2) 파이프라인 로드 & GPU 할당 ───
print("1")
pipeline = TrellisTextTo3DPipeline.from_pretrained("./models/TRELLIS-text-xlarge")
print("2")
pipeline.to("cuda")
print("3")

# ─── (3) 객체 리스트와 시드 리스트 ───
objects = [
    "Purse", "Car", "Guitar", "Airplane", "Book",
    "Cup", "Phone", "Notebook", "Desk", "Bowl"
]
seeds = [1, 2, 3]

# ─── (4) 배치 추론 & 저장 ───
for obj in objects:
    prompt = obj
    for seed in seeds:
        outputs = pipeline.run(prompt, seed=seed)

        # (4.1) MP4 저장
        video = render_utils.render_video(outputs['gaussian'][0])['color']
        mp4_path = os.path.join(mp4_dir, f"{obj.lower()}{seed}.mp4")
        imageio.mimsave(mp4_path, video, fps=30)
        print(f"Saved video → {mp4_path}")

        # (4.2) GLB 저장
        glb = postprocessing_utils.to_glb(
            outputs['gaussian'][0],
            outputs['mesh'][0],
            simplify=0.95,
            texture_size=1024,
        )
        glb_path = os.path.join(glb_dir, f"{obj.lower()}{seed}.glb")
        glb.export(glb_path)
        print(f"Saved mesh → {glb_path}")