import os
# os.environ['ATTN_BACKEND'] = 'xformers'
os.environ['SPCONV_ALGO'] = 'native'
print('HERE1')
import imageio
from trellis.pipelines import TrellisTextTo3DPipeline
print('HERE2')
from trellis.utils import render_utils, postprocessing_utils
print('HERE3')

# 1. 파이프라인 로드
pipeline = TrellisTextTo3DPipeline.from_pretrained("microsoft/TRELLIS-text-xlarge")
print('HERE4')
pipeline.to("cuda")   # ← in-place, 재할당하지 않습니다

# =======================================================================
USE_KG = 'text_w_kg' #only_kg' # 'text', 'text_w_kg
assets =  ['desk', 'purse', 'car', 'guitar', 'airplane', 'book', 'cup', 'phone', 'notebook', 'bowl' ]
#assets =  ['guitar']
pr = {
    "desk" : "desk, table piece of furniture, storage device",
    "purse" : "purse, context of historical, context of us, handbag, non powered device, baggage, personal device",
    "car" : "car, instance of artifact",
    "guitar" : "guitar, electric guitar, acoustic guitar, musical instrument, stringed instrument, chordophone, lute",
    "airplane" : "airplane, context of artifact",
    "book" : "book, instance of scar, flounder, instance of reader, instance of on road, instance of postman",
    "cup" : "cup, context of mathematics, cup is a drinking vessel",
    "phone" : "phone, context of uk . phone is a electrical device . phone is a communication device . phone has an instance of cellular phone",
    "notebook" : "notebook, primarily paper product . notebook is a non agentive artifact",
    "bowl" : "bowl is a non powered device . bowl is a food vessel"
}
for name in assets :
    if USE_KG == 'only_kg': 
        from retrieve_subgraph import load_data, RetrieveSubgraph
        kg_path = 'conceptnet'
        num_hop = 1
        train, ent2id, rel2id, ent2txt, rel2txt = load_data(kg_path)
        retriever = RetrieveSubgraph(train, ent2id, rel2id, ent2txt, rel2txt, indexified=False)
        subgraph = retriever.retrieve(name, num_hop)
        kg_prompt = retriever.linearize(retriever, subgraph)
        prompt = kg_prompt
        prompt2 = ''
        print('-'*50)
        print('ASSET : ', name)
        print('KG_PROMPT : ', prompt)
        print('HERE5')
    elif USE_KG == 'text_w_kg': 
        from retrieve_subgraph import load_data, RetrieveSubgraph
        kg_path = 'conceptnet'
        num_hop = 1
        train, ent2id, rel2id, ent2txt, rel2txt = load_data(kg_path)
        retriever = RetrieveSubgraph(train, ent2id, rel2id, ent2txt, rel2txt, indexified=False)
        subgraph = retriever.retrieve(name, num_hop)
        kg_prompt = retriever.linearize(retriever, subgraph)
        prompt = kg_prompt
        prompt2 = pr[name]
        print('-'*50)
        print('ASSET : ', name)
        print('KG_PROMPT : ', prompt)
        print('HERE5')
        
    else:
        raise NotImplementedError('Not Implented')

    
    # =======================================================================
    print('PIPE LINE START')
    # 2. 렌더링
    outputs = pipeline.run(
        prompt,
        seed=1,
        name=name,
        mode=USE_KG,
        prompt2 = prompt2
        # sparse_structure_sampler_params={"steps": 12, "cfg_strength": 7.5},
        # slat_sampler_params={"steps": 12, "cfg_strength": 3},
    )

    # 3. Gaussian 렌더링
    video_gs = render_utils.render_video(outputs['gaussian'][0])['color']
    imageio.mimsave(f"results/{name}_{USE_KG}_gs.mp4", video_gs, fps=30)

    # 5. GLB 내보내기
    glb = postprocessing_utils.to_glb(
        outputs['gaussian'][0],
        outputs['mesh'][0],
        simplify=0.95,
        texture_size=1024,
    )
    glb.export(f"results/{name}_{USE_KG}.glb")

    # 6. PLY 저장
    #outputs['gaussian'][0].save_ply(f"results/{name}_{USE_KG}.ply")
    