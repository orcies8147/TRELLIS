import json
import os
import torch
import torch.nn as nn
import random
MODEL_PATHS = {
    "transmitter": "https://openaipublic.azureedge.net/main/shap-e/transmitter.pt",
    "text300M": "https://openaipublic.azureedge.net/main/shap-e/text_cond.pt",
}

CONFIG_PATHS = {
    "transmitter": "https://openaipublic.azureedge.net/main/shap-e/transmitter_config.yaml",
    "text300M": "https://openaipublic.azureedge.net/main/shap-e/text_cond_config.yaml",
}

URL_HASHES = {
    "https://openaipublic.azureedge.net/main/shap-e/transmitter.pt": "af02a0b85a8abdfb3919584b63c540ba175f6ad4790f574a7fef4617e5acdc3b",
    "https://openaipublic.azureedge.net/main/shap-e/vector_decoder.pt": "d7e7ebbfe3780499ae89b2da5e7c1354012dba5a6abfe295bed42f25c3be1b98",
    "https://openaipublic.azureedge.net/main/shap-e/text_cond.pt": "e6b4fa599a7b3c3b16c222d5f5fe56f9db9289ff0b6575fbe5c11bc97106aad4",
    "https://openaipublic.azureedge.net/main/shap-e/image_cond.pt": "cb8072c64bbbcf6910488814d212227de5db291780d4ea99c6152f9346cf12aa",
    "https://openaipublic.azureedge.net/main/shap-e/transmitter_config.yaml": "ffe1bcb405104a37d9408391182ab118a4ef313c391e07689684f1f62071605e",
    "https://openaipublic.azureedge.net/main/shap-e/vector_decoder_config.yaml": "e6d373649f8e24d85925f4674b9ac41c57aba5f60e42cde6d10f87381326365c",
    "https://openaipublic.azureedge.net/main/shap-e/text_cond_config.yaml": "f290beeea3d3e9ff15db01bde5382b6e549e463060c0744f89c049505be246c1",
    "https://openaipublic.azureedge.net/main/shap-e/image_cond_config.yaml": "4e0745605a533c543c72add803a78d233e2a6401e0abfa0cad58afb4d74ad0b0",
    "https://openaipublic.azureedge.net/main/shap-e/diffusion_config.yaml": "efcb2cd7ee545b2d27223979d41857802448143990572a42645cd09c2942ed57",
}

def load_data(data_path):
    with open(os.path.join(data_path, 'train.txt'), 'r') as f :
        train = f.readlines()
    with open(os.path.join(data_path, 'ent2id.json'), 'r') as f :
        ent2id = json.load(f)
    with open(os.path.join(data_path, 'rel2id.json'), 'r') as f :
        rel2id = json.load(f)
    with open(os.path.join(data_path, 'entity2text.json'), 'r') as f :
        entity2text = json.load(f)
    with open(os.path.join(data_path, 'relation2text.json'), 'r') as f :
        relation2text = json.load(f)
    return train, ent2id, rel2id, entity2text, relation2text 


class RetrieveSubgraph:
    def __init__(self, triple, ent2id, rel2id, ent2txt, rel2txt, indexified=True):
        """
        Initialize the RetrieveSubgraph class with a graph.

        :param graph: A dictionary representing the knowledge graph in the format:
                      {h1: {r1: {t1, t2, ...}, r2: {t3, t4, ...}, ...}, ...}
        """
        self.ent2id = ent2id
        self.rel2id = rel2id
        self.ent2txt = ent2txt
        self.rel2txt = rel2txt 

        self.id2ent = {pair[1] : pair[0] for pair in self.ent2id.items()}
        self.id2rel = {pair[1] : pair[0] for pair in self.rel2id.items()}
        self.txt2ent = {pair[1] : pair[0] for pair in self.ent2txt.items()}
        self.txt2rel = {pair[1] : pair[0] for pair in self.rel2txt.items()}

        self.graph = self.construct_graph(triple, indexified)

    def construct_graph(self, triple, indexified=True):
        h2r2t = {i : dict() for i in range(len(self.ent2id))}
        if not indexified:
            for line in triple :
                h, r, t = line.strip().split('\t')
                h = self.ent2id[h]
                r = self.rel2id[r]
                t = self.ent2id[t]

                if r not in h2r2t[h] : h2r2t[h][r] = set()
                h2r2t[h][r].add(t)
        else :
            for line in triple :
                h, r, t = list(map(int, line.strip().split('\t')))
                if r not in h2r2t[h] : h2r2t[h][r] = set()
                h2r2t[h][r].add(t)
        return h2r2t


    def retrieve(self, prompt, n_hop):
        """
        Retrieve the n-hop subgraph starting from a given entity.

        :param entity: The starting entity for the subgraph.
        :param n_hop: The number of hops to include in the subgraph.
        :return: A list of triples [h, r, t] representing the n-hop subgraph.
        """
        entity = self.ent2id[self.txt2ent[prompt]]

        triples = []
        visited = set()
        current_layer = {entity}

        for _ in range(n_hop):
            next_layer = set()
            for e in current_layer:
                if e not in visited and e in self.graph:
                    visited.add(e)
                    for rel, targets in self.graph[e].items():
                        for target in targets:
                            triples.append([e, rel, target])
                            next_layer.add(target)
            current_layer = next_layer

        return triples

    @staticmethod
    def linearize(model, triples):
        """
        Linearize a list of triples into a text sequence using entity2text and rel2text mappings.

        :param triples: A list of triples [h, r, t].
        :param entity2text: A dictionary mapping entities to their textual representations.
        :param rel2text: A dictionary mapping relations to their textual representations.
        :return: A text sequence representing the linearized graph.
        """
        sequence = []

        for h, r, t in triples:

            h, r, t = model.id2ent[h], model.id2rel[r], model.id2ent[t]
            h_text = model.ent2txt.get(h, h)  # Use entity2text if available, otherwise fallback to entity ID
            r_text = model.rel2txt.get(r, r)  # Use rel2text if available, otherwise fallback to relation ID
            t_text = model.ent2txt.get(t, t)  # Use entity2text if available, otherwise fallback to entity ID
            # ============================================
            if r_text == '/r/InstanceOf' : r_text = 'has an instance of'
            if r_text == 'Is A' : r_text = 'is a'
            if r_text == '/r/InstanceOf' : r_text = 'has an instance of'
            if r_text == '/r/InstanceOf' : r_text = 'has an instance of'
            if r_text == 'Has Context' : r_text = 'has a context of'
            


            # ============================================
            sequence.append(f"{h_text} {r_text} {t_text}")
        return " . ".join(sequence)

# Example usage


if __name__ == '__main__' :
    import pickle
    import json
    # with open('FB15k-237/train.txt', 'r') as f :
    #     triples = f.readlines()
    # with open('FB15k-237/ent2id.pkl', 'rb') as f :
    #     ent2id = pickle.load(f)
    # with open('FB15k-237/rel2id.pkl', 'rb') as f :
    #     rel2id = pickle.load(f)
    with open('conceptnet/train.txt', 'r') as f :
        triples = f.readlines()
    with open('conceptnet/ent2id.json', 'r') as f :
        ent2id = json.load(f)
    with open('conceptnet/rel2id.json', 'r') as f :
        rel2id = json.load(f)
    with open('conceptnet/entity2text.json', 'r') as f :
        entity2text = json.load(f)
    with open('conceptnet/relation2text.json', 'r') as f :
        relation2text = json.load(f)


    text2entity = {pair[1] : pair[0] for pair in entity2text.items()}
    retreival = RetrieveSubgraph(triples, ent2id, rel2id, entity2text, relation2text, indexified=False)

    ent = ent2id[text2entity['desk']]

    n_hop = 1
    subgraph = retreival.retrieve(ent, n_hop)


    id2ent = {pair[1] : pair[0] for pair in ent2id.items()}
    subgraph_prompt = retreival.linearize(retreival, subgraph)
    print(id2ent[ent])
    print(subgraph_prompt)
