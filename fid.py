import os
import numpy as np
import trimesh
import pyrender
import cv2
from cleanfid import fid

os.environ['PYOPENGL_PLATFORM'] = 'egl'     

import random, numpy as np
random.seed(0)
np.random.seed(0)

# ===============================
# 설정
assets = ['desk', 'purse', 'car', 'guitar', 'airplane', 'book', 'cup', 'phone', 'notebook', 'bowl']
generated_dir = "results"
gt_dir = "../trel/glbout"
tmp_base = "/tmp/fid"
views = 4
img_size = 128

os.makedirs(tmp_base, exist_ok=True)

# ===============================
# 렌더링 함수
def render_glb_multiview(glb_path, save_dir, num_views=12, img_size=256):
    os.makedirs(save_dir, exist_ok=True)
    mesh_obj = trimesh.load(glb_path)

    # GLB가 Scene이면 -> Mesh 리스트로 변환
    if isinstance(mesh_obj, trimesh.Scene):
        mesh_list = mesh_obj.dump()
    else:
        mesh_list = [mesh_obj]

    scene = pyrender.Scene()
    for m in mesh_list:
        scene.add(pyrender.Mesh.from_trimesh(m))

    # 조명
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)
    scene.add(light, pose=np.eye(4))

    r = pyrender.OffscreenRenderer(img_size, img_size)

    for i in range(num_views):
        angle = (2 * np.pi / num_views) * i
        camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0)
        camera_pose = trimesh.transformations.rotation_matrix(angle, [0, 1, 0], point=[0, 0, 0])
        scene.add(camera, pose=camera_pose)

        color, _ = r.render(scene)
        cv2.imwrite(os.path.join(save_dir, f"view_{i:02d}.png"), cv2.cvtColor(color, cv2.COLOR_RGB2BGR))

        camera_nodes = scene.get_nodes(name=camera.name)
        if camera_nodes:
            scene.remove_node(next(iter(camera_nodes)))

    r.delete()



# ===============================
# 메인 루프
fid_scores = {}

for asset in assets:
    print(f"[INFO] Processing {asset}...")

    gen_glb = os.path.join(generated_dir, f"{asset}_text_w_kg.glb")
    gt_glb = os.path.join(gt_dir, f"{asset}1.glb")

    # 출력 폴더
    gen_out = os.path.join(tmp_base, "generated", asset)
    gt_out = os.path.join(tmp_base, "gt", asset)

    # 렌더링
    render_glb_multiview(gen_glb, gen_out, num_views=views, img_size=img_size)
    render_glb_multiview(gt_glb, gt_out, num_views=views, img_size=img_size)

    # FID 계산
    score = fid.compute_fid(gen_out, gt_out)
    fid_scores[asset] = score
    print(f"  -> FID: {score:.4f}")

# 평균 계산
mean_fid = np.mean(list(fid_scores.values()))
print("\n=== FID Results ===")
for k, v in fid_scores.items():
    print(f"{k}: {v:.4f}")
print(f"Mean FID: {mean_fid:.4f}")
