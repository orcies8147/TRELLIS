import json

with open('entity2text.json', 'r') as f :
    ent2text = json.load(f)

text = list(ent2text.values())
text = [text[i] + '\n' for i in range(len(text))]
with open('text_of_entity.txt', 'w') as f :
    f.writelines(text)
exit()

with open('conceptnet_ent2id.json', 'r') as f :
    ent2id = json.load(f)
with open('conceptnet_rel2id.json', 'r') as f :
    rel2id = json.load(f)


entity2text = {}
for e in ent2id :
    text = e.split('/')
    if text[-1] == 'n' :
        text = text[-2]
    else :
        text = text[-1]    
    text = ' '.join(text.split('_'))
    entity2text[e] = text


with open('entity2text.json', 'w') as f :
    json.dump(entity2text, f)


{"/r/AtLocation": 0, "/r/IsA": 1, "/r/PartOf": 2, "/r/CapableOf": 3, "/r/HasContext": 4, "/r/HasProperty": 5, "/r/UsedFor": 6, "/r/HasA": 7, "/r/MadeOf": 8, "/r/LocatedNear": 9}
relation2text = {'/r/AtLocation' : 'At Location',
                 '/r/IsA' : 'Is A',
                 '/r/PartOf' : 'Part Of',
                 '/r/CapableOf' : 'Capable Of',
                 "/r/HasContext" : "Has Context",
                 "/r/HasProperty" : "Has Property",
                 "/r/UsedFor" : "Used For",
                 "/r/HasA" : "Has A",
                 "/r/MadeOf" : "Made Of",
                 "/r/LocatedNear" : "Located Near"}

with open('relation2text.json', 'w') as f :
    json.dump(relation2text, f)