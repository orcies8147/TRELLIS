import json
rel2id = {"/r/AtLocation": 0, 
          "/r/Contains" : 1,
          "/r/IsA": 2, 
          "/r/InstanceOf" : 3,
          "/r/PartOf": 4, 
          "/r/HasPart" : 5,
          "/r/CapableOf": 6, 
          "/r/IsPerformedBy" : 7,
          "/r/HasContext": 8, 
          "/r/IsContextualizedBy" : 9,
          "/r/HasProperty": 10, 
          "/r/IsPropertyOf" : 11,
          "/r/UsedFor" : 12,
          "/r/IsPurposeOf" : 13,
          "/r/HasA": 14, 
          "/r/BelongsTo" : 15,
          "/r/MadeOf": 16,
          "/r/Composes" : 17,
          "/r/LocatedNear": 18,
          "/r/Near" : 19}

id2rel = {pair[1] : pair[0] for pair in rel2id.items()}


with open('rel2id_rev.json', 'w') as f :
    json.dump(rel2id, f)

with open('train.txt', 'r') as f :
    lines = f.readlines()

doubled = []
for line in lines :
    h, r, t = line.strip().split('\t')
    rid = rel2id[r]
    rev_rid = rid + 1
    r_rev = id2rel[rev_rid]
    rev_triple = [t, r_rev, h]
    rev_line =  '\t'.join(rev_triple) + '\n'
    doubled.append(line)
    doubled.append(rev_line)
with open('train_double.txt', 'w') as f :
    f.writelines(doubled)